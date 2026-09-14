use crate::quantized::{ensure_quantized_embedding_shape, ensure_quantized_linear_shape};
use crate::tiny::CausalLanguageModel;
use crate::{
    ModelError, ModelResult, QuantizedEmbeddingWeight, QuantizedLinearWeight, WeightQuantization,
};
use ferrum_kernels_cpu::{softmax_f32, ThreadPoolConfig};
use ferrum_tensor::{Shape, Tensor};
use std::mem::{size_of, size_of_val};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq)]
pub struct LlamaConfig {
    pub name: String,
    pub context_length: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub rope_theta: f32,
    pub rms_norm_epsilon: f32,
}

#[derive(Debug, Clone)]
pub struct LlamaModelWeights {
    pub token_embedding: Tensor,
    pub layers: Vec<LlamaLayerWeights>,
    pub output_norm_weight: Tensor,
    pub lm_head: Tensor,
}

#[derive(Debug, Clone)]
pub struct LlamaLayerWeights {
    pub attention_norm_weight: Tensor,
    pub w_q: Tensor,
    pub w_k: Tensor,
    pub w_v: Tensor,
    pub w_o: Tensor,
    pub mlp_norm_weight: Tensor,
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
}

#[derive(Debug, Clone)]
pub struct LlamaModel {
    config: LlamaConfig,
    weights: LlamaModelWeights,
    head_dim: usize,
}

#[derive(Debug, Clone)]
pub struct QuantizedLlamaModelWeights {
    pub token_embedding: QuantizedEmbeddingWeight,
    pub layers: Vec<QuantizedLlamaLayerWeights>,
    pub output_norm_weight: Tensor,
    pub lm_head: QuantizedLinearWeight,
}

#[derive(Debug, Clone)]
pub struct QuantizedLlamaLayerWeights {
    pub attention_norm_weight: Tensor,
    pub w_q: QuantizedLinearWeight,
    pub w_k: QuantizedLinearWeight,
    pub w_v: QuantizedLinearWeight,
    pub w_o: QuantizedLinearWeight,
    pub mlp_norm_weight: Tensor,
    pub w_gate: QuantizedLinearWeight,
    pub w_up: QuantizedLinearWeight,
    pub w_down: QuantizedLinearWeight,
}

#[derive(Debug, Clone)]
pub struct QuantizedLlamaModel {
    config: LlamaConfig,
    weights: QuantizedLlamaModelWeights,
    head_dim: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuantizedLlamaProfile {
    pub token_count: usize,
    pub layer_calls: usize,
    pub embed: Duration,
    pub attention_norm: Duration,
    pub qkv_matmul: Duration,
    pub rope: Duration,
    pub kv_cache_write: Duration,
    pub attention_scores: Duration,
    pub attention_softmax: Duration,
    pub attention_values: Duration,
    pub attention_output: Duration,
    pub attention_residual: Duration,
    pub mlp_norm: Duration,
    pub mlp_gate_up: Duration,
    pub mlp_activation: Duration,
    pub mlp_down: Duration,
    pub mlp_residual: Duration,
    pub output_norm: Duration,
    pub lm_head: Duration,
}

impl QuantizedLlamaProfile {
    pub fn total_measured(&self) -> Duration {
        self.embed
            + self.attention_norm
            + self.qkv_matmul
            + self.rope
            + self.kv_cache_write
            + self.attention_scores
            + self.attention_softmax
            + self.attention_values
            + self.attention_output
            + self.attention_residual
            + self.mlp_norm
            + self.mlp_gate_up
            + self.mlp_activation
            + self.mlp_down
            + self.mlp_residual
            + self.output_norm
            + self.lm_head
    }

    fn record<T, F>(&mut self, bucket: ProfileBucket, f: F) -> ModelResult<T>
    where
        F: FnOnce() -> ModelResult<T>,
    {
        let start = Instant::now();
        let value = f()?;
        self.add(bucket, start.elapsed());
        Ok(value)
    }

    fn add(&mut self, bucket: ProfileBucket, elapsed: Duration) {
        match bucket {
            ProfileBucket::Embed => self.embed += elapsed,
            ProfileBucket::AttentionNorm => self.attention_norm += elapsed,
            ProfileBucket::QkvMatmul => self.qkv_matmul += elapsed,
            ProfileBucket::Rope => self.rope += elapsed,
            ProfileBucket::KvCacheWrite => self.kv_cache_write += elapsed,
            ProfileBucket::AttentionScores => self.attention_scores += elapsed,
            ProfileBucket::AttentionSoftmax => self.attention_softmax += elapsed,
            ProfileBucket::AttentionValues => self.attention_values += elapsed,
            ProfileBucket::AttentionOutput => self.attention_output += elapsed,
            ProfileBucket::AttentionResidual => self.attention_residual += elapsed,
            ProfileBucket::MlpNorm => self.mlp_norm += elapsed,
            ProfileBucket::MlpGateUp => self.mlp_gate_up += elapsed,
            ProfileBucket::MlpActivation => self.mlp_activation += elapsed,
            ProfileBucket::MlpDown => self.mlp_down += elapsed,
            ProfileBucket::MlpResidual => self.mlp_residual += elapsed,
            ProfileBucket::OutputNorm => self.output_norm += elapsed,
            ProfileBucket::LmHead => self.lm_head += elapsed,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ProfileBucket {
    Embed,
    AttentionNorm,
    QkvMatmul,
    Rope,
    KvCacheWrite,
    AttentionScores,
    AttentionSoftmax,
    AttentionValues,
    AttentionOutput,
    AttentionResidual,
    MlpNorm,
    MlpGateUp,
    MlpActivation,
    MlpDown,
    MlpResidual,
    OutputNorm,
    LmHead,
}

#[derive(Debug, Clone)]
pub struct LlamaKvCache {
    layers: Vec<LlamaLayerKvCache>,
    seq_len: usize,
    capacity_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

#[derive(Debug, Clone)]
pub struct LlamaLayerKvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LlamaPagedKvCache {
    layers: Vec<LlamaPagedLayerKvCache>,
    seq_len: usize,
    window_start: usize,
    capacity_tokens: usize,
    block_size_tokens: usize,
    sliding_window_tokens: Option<usize>,
    num_kv_heads: usize,
    head_dim: usize,
}

#[derive(Debug, Clone)]
pub struct LlamaPagedLayerKvCache {
    page_table: Vec<Option<usize>>,
    blocks: Vec<Option<KvCacheBlock>>,
    free_blocks: Vec<usize>,
    block_size_tokens: usize,
    kv_width: usize,
}

#[derive(Debug, Clone)]
struct KvCacheBlock {
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl LlamaModel {
    pub fn new(config: LlamaConfig, weights: LlamaModelWeights) -> ModelResult<Self> {
        validate_config(&config)?;
        weights.validate(&config)?;
        let head_dim = config.hidden_size / config.num_attention_heads;

        Ok(Self {
            config,
            weights,
            head_dim,
        })
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    pub fn weights(&self) -> &LlamaModelWeights {
        &self.weights
    }

    pub fn resident_bytes(&self) -> usize {
        self.weights.resident_bytes()
    }

    pub fn create_kv_cache(&self) -> LlamaKvCache {
        LlamaKvCache::new(&self.config, self.head_dim)
    }

    pub fn create_paged_kv_cache(
        &self,
        block_size_tokens: usize,
    ) -> ModelResult<LlamaPagedKvCache> {
        LlamaPagedKvCache::new(&self.config, self.head_dim, block_size_tokens, None)
    }

    pub fn create_sliding_paged_kv_cache(
        &self,
        block_size_tokens: usize,
        sliding_window_tokens: usize,
    ) -> ModelResult<LlamaPagedKvCache> {
        LlamaPagedKvCache::new(
            &self.config,
            self.head_dim,
            block_size_tokens,
            Some(sliding_window_tokens),
        )
    }

    pub fn prefill(&self, token_ids: &[usize], cache: &mut LlamaKvCache) -> ModelResult<Vec<f32>> {
        self.prefill_with_threads(token_ids, cache, 1)
    }

    pub fn prefill_with_threads(
        &self,
        token_ids: &[usize],
        cache: &mut LlamaKvCache,
        thread_count: usize,
    ) -> ModelResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "prefill requires at least one token".to_owned(),
            ));
        }

        if token_ids.len() > self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: token_ids.len(),
                max: self.config.context_length,
            });
        }

        self.ensure_compatible_cache(cache)?;
        cache.clear();

        let mut logits = Vec::new();
        for token_id in token_ids {
            logits = self.decode_with_threads(*token_id, cache, thread_count)?;
        }

        Ok(logits)
    }

    pub fn prefill_paged(
        &self,
        token_ids: &[usize],
        cache: &mut LlamaPagedKvCache,
    ) -> ModelResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "prefill requires at least one token".to_owned(),
            ));
        }

        if token_ids.len() > self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: token_ids.len(),
                max: self.config.context_length,
            });
        }

        self.ensure_compatible_paged_cache(cache)?;
        cache.clear();

        let mut logits = Vec::new();
        for token_id in token_ids {
            logits = self.decode_paged(*token_id, cache)?;
        }

        Ok(logits)
    }

    pub fn decode(&self, token_id: usize, cache: &mut LlamaKvCache) -> ModelResult<Vec<f32>> {
        self.decode_with_threads(token_id, cache, 1)
    }

    pub fn decode_with_threads(
        &self,
        token_id: usize,
        cache: &mut LlamaKvCache,
        thread_count: usize,
    ) -> ModelResult<Vec<f32>> {
        self.ensure_compatible_cache(cache)?;
        if cache.seq_len >= self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: cache.seq_len + 1,
                max: self.config.context_length,
            });
        }

        let position = cache.seq_len;
        let mut hidden = self.embed_tokens(&[token_id])?;
        let threads = ThreadPoolConfig::new(thread_count);

        for (layer_index, layer) in self.weights.layers.iter().enumerate() {
            hidden = self.forward_layer_incremental_with_threads(
                &hidden,
                layer,
                &mut cache.layers[layer_index],
                position,
                threads,
            )?;
        }

        cache.seq_len += 1;
        self.logits_from_single_hidden_with_threads(&hidden, threads)
    }

    pub fn decode_paged(
        &self,
        token_id: usize,
        cache: &mut LlamaPagedKvCache,
    ) -> ModelResult<Vec<f32>> {
        self.ensure_compatible_paged_cache(cache)?;
        if cache.seq_len >= self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: cache.seq_len + 1,
                max: self.config.context_length,
            });
        }

        let position = cache.seq_len;
        let attention_start = cache.attention_start_for_next_token();
        let mut hidden = self.embed_tokens(&[token_id])?;

        for (layer_index, layer) in self.weights.layers.iter().enumerate() {
            hidden = self.forward_layer_incremental_paged(
                &hidden,
                layer,
                &mut cache.layers[layer_index],
                position,
                attention_start,
            )?;
        }

        cache.finish_token()?;
        self.logits_from_single_hidden(&hidden)
    }

    fn ensure_compatible_cache(&self, cache: &LlamaKvCache) -> ModelResult<()> {
        if cache.layers.len() != self.config.num_layers
            || cache.capacity_tokens != self.config.context_length
            || cache.num_kv_heads != self.config.num_kv_heads
            || cache.head_dim != self.head_dim
        {
            return Err(ModelError::Format(
                "KV cache is not compatible with this Llama model".to_owned(),
            ));
        }

        Ok(())
    }

    fn ensure_compatible_paged_cache(&self, cache: &LlamaPagedKvCache) -> ModelResult<()> {
        if cache.layers.len() != self.config.num_layers
            || cache.capacity_tokens != self.config.context_length
            || cache.num_kv_heads != self.config.num_kv_heads
            || cache.head_dim != self.head_dim
        {
            return Err(ModelError::Format(
                "paged KV cache is not compatible with this Llama model".to_owned(),
            ));
        }

        Ok(())
    }

    fn embed_tokens(&self, token_ids: &[usize]) -> ModelResult<Tensor> {
        let seq_len = token_ids.len();
        let hidden_size = self.config.hidden_size;
        let mut data = Vec::with_capacity(seq_len * hidden_size);
        let embeddings = self.weights.token_embedding.as_slice();

        for token_id in token_ids {
            if *token_id >= self.config.vocab_size {
                return Err(ModelError::InvalidTokenId {
                    token_id: *token_id,
                    vocab_size: self.config.vocab_size,
                });
            }

            let start = token_id * hidden_size;
            data.extend_from_slice(&embeddings[start..start + hidden_size]);
        }

        Ok(Tensor::from_vec(Shape::new([seq_len, hidden_size])?, data)?)
    }
}

impl LlamaKvCache {
    fn new(config: &LlamaConfig, head_dim: usize) -> Self {
        let kv_width = config.num_kv_heads * head_dim;
        let values_per_layer = config.context_length * kv_width;
        let layers = (0..config.num_layers)
            .map(|_| LlamaLayerKvCache {
                keys: vec![0.0; values_per_layer],
                values: vec![0.0; values_per_layer],
            })
            .collect();

        Self {
            layers,
            seq_len: 0,
            capacity_tokens: config.context_length,
            num_kv_heads: config.num_kv_heads,
            head_dim,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        for layer in &mut self.layers {
            layer.keys.fill(0.0);
            layer.values.fill(0.0);
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.seq_len * self.layers.len() * self.num_kv_heads * self.head_dim * 2 * size_of::<f32>()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.capacity_tokens
            * self.layers.len()
            * self.num_kv_heads
            * self.head_dim
            * 2
            * size_of::<f32>()
    }
}

impl LlamaPagedKvCache {
    fn new(
        config: &LlamaConfig,
        head_dim: usize,
        block_size_tokens: usize,
        sliding_window_tokens: Option<usize>,
    ) -> ModelResult<Self> {
        if block_size_tokens == 0 {
            return Err(ModelError::Format(
                "paged KV cache block_size_tokens must be greater than zero".to_owned(),
            ));
        }

        if matches!(sliding_window_tokens, Some(0)) {
            return Err(ModelError::Format(
                "paged KV cache sliding_window_tokens must be greater than zero".to_owned(),
            ));
        }

        if let Some(sliding_window_tokens) = sliding_window_tokens {
            if sliding_window_tokens > config.context_length {
                return Err(ModelError::Format(format!(
                    "paged KV cache sliding_window_tokens {sliding_window_tokens} exceeds context length {}",
                    config.context_length
                )));
            }
        }

        let kv_width = config.num_kv_heads * head_dim;
        let max_logical_blocks = config.context_length.div_ceil(block_size_tokens);
        let layers = (0..config.num_layers)
            .map(|_| LlamaPagedLayerKvCache::new(max_logical_blocks, block_size_tokens, kv_width))
            .collect();

        Ok(Self {
            layers,
            seq_len: 0,
            window_start: 0,
            capacity_tokens: config.context_length,
            block_size_tokens,
            sliding_window_tokens,
            num_kv_heads: config.num_kv_heads,
            head_dim,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn window_start(&self) -> usize {
        self.window_start
    }

    pub fn retained_tokens(&self) -> usize {
        self.seq_len - self.window_start
    }

    pub fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    pub fn block_size_tokens(&self) -> usize {
        self.block_size_tokens
    }

    pub fn sliding_window_tokens(&self) -> Option<usize> {
        self.sliding_window_tokens
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.window_start = 0;
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    pub fn clone_prefix(&self, prefix_tokens: usize) -> ModelResult<Self> {
        if prefix_tokens > self.retained_tokens() {
            return Err(ModelError::Format(format!(
                "prefix length {prefix_tokens} exceeds retained KV tokens {}",
                self.retained_tokens()
            )));
        }

        let mut prefix = Self::new(
            &LlamaConfig {
                name: "paged-kv-prefix".to_owned(),
                context_length: self.capacity_tokens,
                vocab_size: 1,
                hidden_size: self.num_kv_heads * self.head_dim,
                intermediate_size: 1,
                num_layers: self.layers.len(),
                num_attention_heads: self.num_kv_heads,
                num_kv_heads: self.num_kv_heads,
                rope_theta: 1.0,
                rms_norm_epsilon: 0.0,
            },
            self.head_dim,
            self.block_size_tokens,
            self.sliding_window_tokens,
        )?;
        prefix.seq_len = self.window_start + prefix_tokens;
        prefix.window_start = self.window_start;

        for (source_layer, target_layer) in self.layers.iter().zip(prefix.layers.iter_mut()) {
            for position in self.window_start..prefix.seq_len {
                let (key, value) = source_layer.read_token(position, self.window_start)?;
                target_layer.write_token(position, &key, &value)?;
            }
        }

        Ok(prefix)
    }

    pub fn used_bytes(&self) -> usize {
        self.retained_tokens()
            * self.layers.len()
            * self.num_kv_heads
            * self.head_dim
            * 2
            * size_of::<f32>()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.active_blocks()
            * self.block_size_tokens
            * self.num_kv_heads
            * self.head_dim
            * 2
            * size_of::<f32>()
    }

    pub fn pool_bytes(&self) -> usize {
        self.resident_blocks()
            * self.block_size_tokens
            * self.num_kv_heads
            * self.head_dim
            * 2
            * size_of::<f32>()
    }

    pub fn active_blocks(&self) -> usize {
        self.layers
            .iter()
            .map(LlamaPagedLayerKvCache::active_blocks)
            .sum()
    }

    pub fn resident_blocks(&self) -> usize {
        self.layers
            .iter()
            .map(LlamaPagedLayerKvCache::resident_blocks)
            .sum()
    }

    pub fn free_blocks(&self) -> usize {
        self.layers
            .iter()
            .map(LlamaPagedLayerKvCache::free_blocks)
            .sum()
    }

    fn attention_start_for_next_token(&self) -> usize {
        let next_seq_len = self.seq_len + 1;
        self.sliding_window_tokens
            .map(|window| next_seq_len.saturating_sub(window))
            .unwrap_or(self.window_start)
    }

    fn finish_token(&mut self) -> ModelResult<()> {
        self.seq_len += 1;
        let new_window_start = self
            .sliding_window_tokens
            .map(|window| self.seq_len.saturating_sub(window))
            .unwrap_or(self.window_start);
        self.release_prefix(new_window_start)?;
        self.window_start = new_window_start;

        Ok(())
    }

    fn release_prefix(&mut self, new_window_start: usize) -> ModelResult<()> {
        if new_window_start < self.window_start || new_window_start > self.seq_len {
            return Err(ModelError::Format(format!(
                "invalid paged KV release prefix: start={}, new={new_window_start}, seq_len={}",
                self.window_start, self.seq_len
            )));
        }

        for layer in &mut self.layers {
            layer.release_prefix(new_window_start);
        }

        Ok(())
    }
}

impl LlamaLayerKvCache {
    pub fn key_storage(&self) -> &[f32] {
        &self.keys
    }

    pub fn value_storage(&self) -> &[f32] {
        &self.values
    }

    fn write_token(
        &mut self,
        position: usize,
        key: &[f32],
        value: &[f32],
        kv_width: usize,
    ) -> ModelResult<()> {
        if key.len() != kv_width {
            return Err(ModelError::Format(format!(
                "key length mismatch: expected {kv_width}, got {}",
                key.len()
            )));
        }

        if value.len() != kv_width {
            return Err(ModelError::Format(format!(
                "value length mismatch: expected {kv_width}, got {}",
                value.len()
            )));
        }

        let start = position
            .checked_mul(kv_width)
            .ok_or_else(|| ModelError::Format("KV cache offset overflow".to_owned()))?;
        let end = start + kv_width;
        if end > self.keys.len() || end > self.values.len() {
            return Err(ModelError::Format(
                "KV cache write exceeds allocated storage".to_owned(),
            ));
        }

        self.keys[start..end].copy_from_slice(key);
        self.values[start..end].copy_from_slice(value);

        Ok(())
    }

    fn key_value(
        &self,
        position: usize,
        head: usize,
        dim: usize,
        heads: usize,
        head_dim: usize,
    ) -> f32 {
        self.keys[(position * heads + head) * head_dim + dim]
    }

    fn value_value(
        &self,
        position: usize,
        head: usize,
        dim: usize,
        heads: usize,
        head_dim: usize,
    ) -> f32 {
        self.values[(position * heads + head) * head_dim + dim]
    }
}

impl LlamaPagedLayerKvCache {
    fn new(max_logical_blocks: usize, block_size_tokens: usize, kv_width: usize) -> Self {
        Self {
            page_table: vec![None; max_logical_blocks],
            blocks: Vec::new(),
            free_blocks: Vec::new(),
            block_size_tokens,
            kv_width,
        }
    }

    pub fn active_blocks(&self) -> usize {
        self.page_table
            .iter()
            .filter(|entry| entry.is_some())
            .count()
    }

    pub fn resident_blocks(&self) -> usize {
        self.blocks.iter().filter(|block| block.is_some()).count()
    }

    pub fn free_blocks(&self) -> usize {
        self.free_blocks.len()
    }

    fn clear(&mut self) {
        self.page_table.fill(None);
        self.blocks.clear();
        self.free_blocks.clear();
    }

    fn write_token(&mut self, position: usize, key: &[f32], value: &[f32]) -> ModelResult<()> {
        if key.len() != self.kv_width {
            return Err(ModelError::Format(format!(
                "paged key length mismatch: expected {}, got {}",
                self.kv_width,
                key.len()
            )));
        }

        if value.len() != self.kv_width {
            return Err(ModelError::Format(format!(
                "paged value length mismatch: expected {}, got {}",
                self.kv_width,
                value.len()
            )));
        }

        let logical_block = position / self.block_size_tokens;
        let token_offset = position % self.block_size_tokens;
        let start = token_offset * self.kv_width;
        let end = start + self.kv_width;
        let block_id = self.ensure_block(logical_block)?;
        let block = self.block_mut(block_id)?;

        block.keys[start..end].copy_from_slice(key);
        block.values[start..end].copy_from_slice(value);

        Ok(())
    }

    fn read_token(
        &self,
        position: usize,
        window_start: usize,
    ) -> ModelResult<(Vec<f32>, Vec<f32>)> {
        if position < window_start {
            return Err(ModelError::Format(format!(
                "paged KV position {position} is before window start {window_start}"
            )));
        }

        let logical_block = position / self.block_size_tokens;
        let token_offset = position % self.block_size_tokens;
        let block_id = self.block_id(logical_block)?;
        let block = self.block(block_id)?;
        let start = token_offset * self.kv_width;
        let end = start + self.kv_width;

        Ok((
            block.keys[start..end].to_vec(),
            block.values[start..end].to_vec(),
        ))
    }

    fn key_value(
        &self,
        position: usize,
        window_start: usize,
        head: usize,
        dim: usize,
        heads: usize,
        head_dim: usize,
    ) -> ModelResult<f32> {
        if position < window_start {
            return Err(ModelError::Format(format!(
                "paged KV key position {position} is before window start {window_start}"
            )));
        }

        let block = self.block_for_position(position)?;
        let token_offset = position % self.block_size_tokens;
        Ok(block.keys[(token_offset * heads + head) * head_dim + dim])
    }

    fn value_value(
        &self,
        position: usize,
        window_start: usize,
        head: usize,
        dim: usize,
        heads: usize,
        head_dim: usize,
    ) -> ModelResult<f32> {
        if position < window_start {
            return Err(ModelError::Format(format!(
                "paged KV value position {position} is before window start {window_start}"
            )));
        }

        let block = self.block_for_position(position)?;
        let token_offset = position % self.block_size_tokens;
        Ok(block.values[(token_offset * heads + head) * head_dim + dim])
    }

    fn release_prefix(&mut self, new_window_start: usize) {
        let first_retained_block = new_window_start / self.block_size_tokens;
        for logical_block in 0..first_retained_block.min(self.page_table.len()) {
            if let Some(block_id) = self.page_table[logical_block].take() {
                if let Some(block) = self.blocks.get_mut(block_id).and_then(Option::as_mut) {
                    block.keys.fill(0.0);
                    block.values.fill(0.0);
                }
                self.free_blocks.push(block_id);
            }
        }
    }

    fn ensure_block(&mut self, logical_block: usize) -> ModelResult<usize> {
        if logical_block >= self.page_table.len() {
            return Err(ModelError::Format(format!(
                "paged KV logical block {logical_block} exceeds page table length {}",
                self.page_table.len()
            )));
        }

        if let Some(block_id) = self.page_table[logical_block] {
            return Ok(block_id);
        }

        let block_id = if let Some(block_id) = self.free_blocks.pop() {
            block_id
        } else {
            let block_id = self.blocks.len();
            self.blocks.push(None);
            block_id
        };

        self.blocks[block_id] = Some(KvCacheBlock::new(self.block_size_tokens, self.kv_width));
        self.page_table[logical_block] = Some(block_id);

        Ok(block_id)
    }

    fn block_for_position(&self, position: usize) -> ModelResult<&KvCacheBlock> {
        let logical_block = position / self.block_size_tokens;
        let block_id = self.block_id(logical_block)?;
        self.block(block_id)
    }

    fn block_id(&self, logical_block: usize) -> ModelResult<usize> {
        self.page_table
            .get(logical_block)
            .copied()
            .flatten()
            .ok_or_else(|| ModelError::Format(format!("paged KV block {logical_block} is missing")))
    }

    fn block(&self, block_id: usize) -> ModelResult<&KvCacheBlock> {
        self.blocks
            .get(block_id)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                ModelError::Format(format!("paged KV physical block {block_id} is missing"))
            })
    }

    fn block_mut(&mut self, block_id: usize) -> ModelResult<&mut KvCacheBlock> {
        self.blocks
            .get_mut(block_id)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                ModelError::Format(format!("paged KV physical block {block_id} is missing"))
            })
    }
}

impl KvCacheBlock {
    fn new(block_size_tokens: usize, kv_width: usize) -> Self {
        let values_per_block = block_size_tokens * kv_width;
        Self {
            keys: vec![0.0; values_per_block],
            values: vec![0.0; values_per_block],
        }
    }
}

impl QuantizedLlamaModel {
    pub fn new(config: LlamaConfig, weights: QuantizedLlamaModelWeights) -> ModelResult<Self> {
        validate_config(&config)?;
        weights.validate(&config)?;
        let head_dim = config.hidden_size / config.num_attention_heads;

        Ok(Self {
            config,
            weights,
            head_dim,
        })
    }

    pub fn quantize(
        model: &LlamaModel,
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<Self> {
        let weights =
            QuantizedLlamaModelWeights::from_f32(model.weights(), quantization, block_size)?;
        Self::new(model.config().clone(), weights)
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    pub fn weights(&self) -> &QuantizedLlamaModelWeights {
        &self.weights
    }

    pub fn resident_bytes(&self) -> usize {
        self.weights.resident_bytes()
    }

    pub fn create_kv_cache(&self) -> LlamaKvCache {
        LlamaKvCache::new(&self.config, self.head_dim)
    }

    pub fn prefill(&self, token_ids: &[usize], cache: &mut LlamaKvCache) -> ModelResult<Vec<f32>> {
        self.prefill_with_threads(token_ids, cache, 1)
    }

    pub fn prefill_with_threads(
        &self,
        token_ids: &[usize],
        cache: &mut LlamaKvCache,
        thread_count: usize,
    ) -> ModelResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "prefill requires at least one token".to_owned(),
            ));
        }

        if token_ids.len() > self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: token_ids.len(),
                max: self.config.context_length,
            });
        }

        self.ensure_compatible_cache(cache)?;
        cache.clear();

        let mut logits = Vec::new();
        for token_id in token_ids {
            logits = self.decode_with_threads(*token_id, cache, thread_count)?;
        }

        Ok(logits)
    }

    pub fn prefill_profiled_with_threads(
        &self,
        token_ids: &[usize],
        cache: &mut LlamaKvCache,
        thread_count: usize,
        profile: &mut QuantizedLlamaProfile,
    ) -> ModelResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "prefill requires at least one token".to_owned(),
            ));
        }

        if token_ids.len() > self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: token_ids.len(),
                max: self.config.context_length,
            });
        }

        self.ensure_compatible_cache(cache)?;
        cache.clear();

        let mut logits = Vec::new();
        for token_id in token_ids {
            logits = self.decode_profiled_with_threads(*token_id, cache, thread_count, profile)?;
        }

        Ok(logits)
    }

    pub fn decode(&self, token_id: usize, cache: &mut LlamaKvCache) -> ModelResult<Vec<f32>> {
        self.decode_with_threads(token_id, cache, 1)
    }

    pub fn decode_with_threads(
        &self,
        token_id: usize,
        cache: &mut LlamaKvCache,
        thread_count: usize,
    ) -> ModelResult<Vec<f32>> {
        self.ensure_compatible_cache(cache)?;
        if cache.seq_len >= self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: cache.seq_len + 1,
                max: self.config.context_length,
            });
        }

        let position = cache.seq_len;
        let mut hidden = self.embed_tokens(&[token_id])?;
        let threads = ThreadPoolConfig::new(thread_count);

        for (layer_index, layer) in self.weights.layers.iter().enumerate() {
            hidden = self.forward_layer_incremental_with_threads(
                &hidden,
                layer,
                &mut cache.layers[layer_index],
                position,
                threads,
            )?;
        }

        cache.seq_len += 1;
        self.logits_from_single_hidden_with_threads(&hidden, threads)
    }

    pub fn decode_profiled_with_threads(
        &self,
        token_id: usize,
        cache: &mut LlamaKvCache,
        thread_count: usize,
        profile: &mut QuantizedLlamaProfile,
    ) -> ModelResult<Vec<f32>> {
        self.ensure_compatible_cache(cache)?;
        if cache.seq_len >= self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: cache.seq_len + 1,
                max: self.config.context_length,
            });
        }

        let position = cache.seq_len;
        let mut hidden = profile.record(ProfileBucket::Embed, || self.embed_tokens(&[token_id]))?;
        let threads = ThreadPoolConfig::new(thread_count);
        profile.token_count += 1;

        for (layer_index, layer) in self.weights.layers.iter().enumerate() {
            hidden = self.forward_layer_incremental_profiled_with_threads(
                &hidden,
                layer,
                &mut cache.layers[layer_index],
                position,
                threads,
                profile,
            )?;
        }

        cache.seq_len += 1;
        self.logits_from_single_hidden_profiled_with_threads(&hidden, threads, profile)
    }

    fn ensure_compatible_cache(&self, cache: &LlamaKvCache) -> ModelResult<()> {
        if cache.layers.len() != self.config.num_layers
            || cache.capacity_tokens != self.config.context_length
            || cache.num_kv_heads != self.config.num_kv_heads
            || cache.head_dim != self.head_dim
        {
            return Err(ModelError::Format(
                "KV cache is not compatible with this Llama model".to_owned(),
            ));
        }

        Ok(())
    }

    fn embed_tokens(&self, token_ids: &[usize]) -> ModelResult<Tensor> {
        for token_id in token_ids {
            if *token_id >= self.config.vocab_size {
                return Err(ModelError::InvalidTokenId {
                    token_id: *token_id,
                    vocab_size: self.config.vocab_size,
                });
            }
        }

        self.weights.token_embedding.embed_tokens(token_ids)
    }
}

impl CausalLanguageModel for LlamaModel {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn forward_logits(&self, token_ids: &[usize]) -> ModelResult<Vec<f32>> {
        self.forward_logits_with_threads(token_ids, 1)
    }
}

impl LlamaModel {
    pub fn forward_logits_with_threads(
        &self,
        token_ids: &[usize],
        thread_count: usize,
    ) -> ModelResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "forward requires at least one token".to_owned(),
            ));
        }

        if token_ids.len() > self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: token_ids.len(),
                max: self.config.context_length,
            });
        }

        let mut hidden = self.embed_tokens(token_ids)?;
        let threads = ThreadPoolConfig::new(thread_count);
        for layer in &self.weights.layers {
            hidden = self.forward_layer_with_threads(&hidden, layer, threads)?;
        }

        let normalized = hidden.rms_norm(
            &self.weights.output_norm_weight,
            self.config.rms_norm_epsilon,
        )?;
        let logits = normalized.matmul_with_threads(&self.weights.lm_head, threads)?;
        let last_start = (token_ids.len() - 1) * self.config.vocab_size;

        Ok(logits.as_slice()[last_start..last_start + self.config.vocab_size].to_vec())
    }
}

impl CausalLanguageModel for QuantizedLlamaModel {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn forward_logits(&self, token_ids: &[usize]) -> ModelResult<Vec<f32>> {
        self.forward_logits_with_threads(token_ids, 1)
    }
}

impl QuantizedLlamaModel {
    pub fn forward_logits_with_threads(
        &self,
        token_ids: &[usize],
        thread_count: usize,
    ) -> ModelResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "forward requires at least one token".to_owned(),
            ));
        }

        if token_ids.len() > self.config.context_length {
            return Err(ModelError::ContextTooLong {
                actual: token_ids.len(),
                max: self.config.context_length,
            });
        }

        let mut hidden = self.embed_tokens(token_ids)?;
        let threads = ThreadPoolConfig::new(thread_count);
        for layer in &self.weights.layers {
            hidden = self.forward_layer_with_threads(&hidden, layer, threads)?;
        }

        let normalized = hidden.rms_norm(
            &self.weights.output_norm_weight,
            self.config.rms_norm_epsilon,
        )?;
        let logits = self
            .weights
            .lm_head
            .matmul_f32_lhs_with_threads(&normalized, threads)?;
        let last_start = (token_ids.len() - 1) * self.config.vocab_size;

        Ok(logits.as_slice()[last_start..last_start + self.config.vocab_size].to_vec())
    }
}

impl LlamaModel {
    fn forward_layer_with_threads(
        &self,
        hidden: &Tensor,
        layer: &LlamaLayerWeights,
        threads: ThreadPoolConfig,
    ) -> ModelResult<Tensor> {
        let attention_input =
            hidden.rms_norm(&layer.attention_norm_weight, self.config.rms_norm_epsilon)?;
        let mut q = attention_input.matmul_with_threads(&layer.w_q, threads)?;
        let mut k = attention_input.matmul_with_threads(&layer.w_k, threads)?;
        let v = attention_input.matmul_with_threads(&layer.w_v, threads)?;
        let seq_len = q.shape().dims()[0];

        apply_rope(
            q.as_mut_slice(),
            seq_len,
            self.config.num_attention_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        apply_rope(
            k.as_mut_slice(),
            seq_len,
            self.config.num_kv_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;

        let context = grouped_query_attention(&q, &k, &v, &self.config, self.head_dim)?;
        let attention_out = context.matmul_with_threads(&layer.w_o, threads)?;
        let residual = hidden.add(&attention_out)?;

        let mlp_input = residual.rms_norm(&layer.mlp_norm_weight, self.config.rms_norm_epsilon)?;
        let gate = mlp_input.matmul_with_threads(&layer.w_gate, threads)?;
        let up = mlp_input.matmul_with_threads(&layer.w_up, threads)?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = activated.matmul_with_threads(&layer.w_down, threads)?;

        Ok(residual.add(&mlp_out)?)
    }

    fn forward_layer_incremental_with_threads(
        &self,
        hidden: &Tensor,
        layer: &LlamaLayerWeights,
        layer_cache: &mut LlamaLayerKvCache,
        position: usize,
        threads: ThreadPoolConfig,
    ) -> ModelResult<Tensor> {
        ensure_shape(hidden, &[1, self.config.hidden_size], "incremental_hidden")?;

        let attention_input =
            hidden.rms_norm(&layer.attention_norm_weight, self.config.rms_norm_epsilon)?;
        let mut q = attention_input.matmul_with_threads(&layer.w_q, threads)?;
        let mut k = attention_input.matmul_with_threads(&layer.w_k, threads)?;
        let v = attention_input.matmul_with_threads(&layer.w_v, threads)?;
        let kv_width = self.config.num_kv_heads * self.head_dim;

        apply_rope_at_position(
            q.as_mut_slice(),
            position,
            self.config.num_attention_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        apply_rope_at_position(
            k.as_mut_slice(),
            position,
            self.config.num_kv_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        layer_cache.write_token(position, k.as_slice(), v.as_slice(), kv_width)?;

        let context =
            grouped_query_attention_cached(&q, layer_cache, position, &self.config, self.head_dim)?;
        let attention_out = context.matmul_with_threads(&layer.w_o, threads)?;
        let residual = hidden.add(&attention_out)?;

        let mlp_input = residual.rms_norm(&layer.mlp_norm_weight, self.config.rms_norm_epsilon)?;
        let gate = mlp_input.matmul_with_threads(&layer.w_gate, threads)?;
        let up = mlp_input.matmul_with_threads(&layer.w_up, threads)?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = activated.matmul_with_threads(&layer.w_down, threads)?;

        Ok(residual.add(&mlp_out)?)
    }

    fn forward_layer_incremental_paged(
        &self,
        hidden: &Tensor,
        layer: &LlamaLayerWeights,
        layer_cache: &mut LlamaPagedLayerKvCache,
        position: usize,
        attention_start: usize,
    ) -> ModelResult<Tensor> {
        ensure_shape(hidden, &[1, self.config.hidden_size], "incremental_hidden")?;

        let attention_input =
            hidden.rms_norm(&layer.attention_norm_weight, self.config.rms_norm_epsilon)?;
        let mut q = attention_input.matmul(&layer.w_q)?;
        let mut k = attention_input.matmul(&layer.w_k)?;
        let v = attention_input.matmul(&layer.w_v)?;

        apply_rope_at_position(
            q.as_mut_slice(),
            position,
            self.config.num_attention_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        apply_rope_at_position(
            k.as_mut_slice(),
            position,
            self.config.num_kv_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        layer_cache.write_token(position, k.as_slice(), v.as_slice())?;

        let context = grouped_query_attention_paged(
            &q,
            layer_cache,
            attention_start,
            position,
            &self.config,
            self.head_dim,
        )?;
        let attention_out = context.matmul(&layer.w_o)?;
        let residual = hidden.add(&attention_out)?;

        let mlp_input = residual.rms_norm(&layer.mlp_norm_weight, self.config.rms_norm_epsilon)?;
        let gate = mlp_input.matmul(&layer.w_gate)?;
        let up = mlp_input.matmul(&layer.w_up)?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = activated.matmul(&layer.w_down)?;

        Ok(residual.add(&mlp_out)?)
    }

    fn logits_from_single_hidden(&self, hidden: &Tensor) -> ModelResult<Vec<f32>> {
        self.logits_from_single_hidden_with_threads(hidden, ThreadPoolConfig::new(1))
    }

    fn logits_from_single_hidden_with_threads(
        &self,
        hidden: &Tensor,
        threads: ThreadPoolConfig,
    ) -> ModelResult<Vec<f32>> {
        ensure_shape(hidden, &[1, self.config.hidden_size], "single_hidden")?;
        let normalized = hidden.rms_norm(
            &self.weights.output_norm_weight,
            self.config.rms_norm_epsilon,
        )?;
        let logits = normalized.matmul_with_threads(&self.weights.lm_head, threads)?;

        Ok(logits.as_slice().to_vec())
    }
}

impl QuantizedLlamaModel {
    fn forward_layer_with_threads(
        &self,
        hidden: &Tensor,
        layer: &QuantizedLlamaLayerWeights,
        threads: ThreadPoolConfig,
    ) -> ModelResult<Tensor> {
        let attention_input =
            hidden.rms_norm(&layer.attention_norm_weight, self.config.rms_norm_epsilon)?;
        let mut q = layer
            .w_q
            .matmul_f32_lhs_with_threads(&attention_input, threads)?;
        let mut k = layer
            .w_k
            .matmul_f32_lhs_with_threads(&attention_input, threads)?;
        let v = layer
            .w_v
            .matmul_f32_lhs_with_threads(&attention_input, threads)?;
        let seq_len = q.shape().dims()[0];

        apply_rope(
            q.as_mut_slice(),
            seq_len,
            self.config.num_attention_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        apply_rope(
            k.as_mut_slice(),
            seq_len,
            self.config.num_kv_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;

        let context = grouped_query_attention(&q, &k, &v, &self.config, self.head_dim)?;
        let attention_out = layer.w_o.matmul_f32_lhs_with_threads(&context, threads)?;
        let residual = hidden.add(&attention_out)?;

        let mlp_input = residual.rms_norm(&layer.mlp_norm_weight, self.config.rms_norm_epsilon)?;
        let gate = layer
            .w_gate
            .matmul_f32_lhs_with_threads(&mlp_input, threads)?;
        let up = layer
            .w_up
            .matmul_f32_lhs_with_threads(&mlp_input, threads)?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = layer
            .w_down
            .matmul_f32_lhs_with_threads(&activated, threads)?;

        Ok(residual.add(&mlp_out)?)
    }

    fn forward_layer_incremental_with_threads(
        &self,
        hidden: &Tensor,
        layer: &QuantizedLlamaLayerWeights,
        layer_cache: &mut LlamaLayerKvCache,
        position: usize,
        threads: ThreadPoolConfig,
    ) -> ModelResult<Tensor> {
        ensure_shape(hidden, &[1, self.config.hidden_size], "incremental_hidden")?;

        let attention_input =
            hidden.rms_norm(&layer.attention_norm_weight, self.config.rms_norm_epsilon)?;
        let mut q = layer
            .w_q
            .matmul_f32_lhs_with_threads(&attention_input, threads)?;
        let mut k = layer
            .w_k
            .matmul_f32_lhs_with_threads(&attention_input, threads)?;
        let v = layer
            .w_v
            .matmul_f32_lhs_with_threads(&attention_input, threads)?;
        let kv_width = self.config.num_kv_heads * self.head_dim;

        apply_rope_at_position(
            q.as_mut_slice(),
            position,
            self.config.num_attention_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        apply_rope_at_position(
            k.as_mut_slice(),
            position,
            self.config.num_kv_heads,
            self.head_dim,
            self.config.rope_theta,
        )?;
        layer_cache.write_token(position, k.as_slice(), v.as_slice(), kv_width)?;

        let context =
            grouped_query_attention_cached(&q, layer_cache, position, &self.config, self.head_dim)?;
        let attention_out = layer.w_o.matmul_f32_lhs_with_threads(&context, threads)?;
        let residual = hidden.add(&attention_out)?;

        let mlp_input = residual.rms_norm(&layer.mlp_norm_weight, self.config.rms_norm_epsilon)?;
        let gate = layer
            .w_gate
            .matmul_f32_lhs_with_threads(&mlp_input, threads)?;
        let up = layer
            .w_up
            .matmul_f32_lhs_with_threads(&mlp_input, threads)?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = layer
            .w_down
            .matmul_f32_lhs_with_threads(&activated, threads)?;

        Ok(residual.add(&mlp_out)?)
    }

    fn forward_layer_incremental_profiled_with_threads(
        &self,
        hidden: &Tensor,
        layer: &QuantizedLlamaLayerWeights,
        layer_cache: &mut LlamaLayerKvCache,
        position: usize,
        threads: ThreadPoolConfig,
        profile: &mut QuantizedLlamaProfile,
    ) -> ModelResult<Tensor> {
        ensure_shape(hidden, &[1, self.config.hidden_size], "incremental_hidden")?;
        profile.layer_calls += 1;

        let attention_input = profile.record(ProfileBucket::AttentionNorm, || {
            Ok(hidden.rms_norm(&layer.attention_norm_weight, self.config.rms_norm_epsilon)?)
        })?;
        let (mut q, mut k, v) = profile.record(ProfileBucket::QkvMatmul, || {
            Ok((
                layer
                    .w_q
                    .matmul_f32_lhs_with_threads(&attention_input, threads)?,
                layer
                    .w_k
                    .matmul_f32_lhs_with_threads(&attention_input, threads)?,
                layer
                    .w_v
                    .matmul_f32_lhs_with_threads(&attention_input, threads)?,
            ))
        })?;
        let kv_width = self.config.num_kv_heads * self.head_dim;

        profile.record(ProfileBucket::Rope, || {
            apply_rope_at_position(
                q.as_mut_slice(),
                position,
                self.config.num_attention_heads,
                self.head_dim,
                self.config.rope_theta,
            )?;
            apply_rope_at_position(
                k.as_mut_slice(),
                position,
                self.config.num_kv_heads,
                self.head_dim,
                self.config.rope_theta,
            )
        })?;
        profile.record(ProfileBucket::KvCacheWrite, || {
            layer_cache.write_token(position, k.as_slice(), v.as_slice(), kv_width)
        })?;

        let context = grouped_query_attention_cached_profiled(
            &q,
            layer_cache,
            position,
            &self.config,
            self.head_dim,
            profile,
        )?;
        let attention_out = profile.record(ProfileBucket::AttentionOutput, || {
            layer.w_o.matmul_f32_lhs_with_threads(&context, threads)
        })?;
        let residual = profile.record(ProfileBucket::AttentionResidual, || {
            Ok(hidden.add(&attention_out)?)
        })?;

        let mlp_input = profile.record(ProfileBucket::MlpNorm, || {
            Ok(residual.rms_norm(&layer.mlp_norm_weight, self.config.rms_norm_epsilon)?)
        })?;
        let (gate, up) = profile.record(ProfileBucket::MlpGateUp, || {
            Ok((
                layer
                    .w_gate
                    .matmul_f32_lhs_with_threads(&mlp_input, threads)?,
                layer
                    .w_up
                    .matmul_f32_lhs_with_threads(&mlp_input, threads)?,
            ))
        })?;
        let activated = profile.record(ProfileBucket::MlpActivation, || silu_mul(&gate, &up))?;
        let mlp_out = profile.record(ProfileBucket::MlpDown, || {
            layer
                .w_down
                .matmul_f32_lhs_with_threads(&activated, threads)
        })?;

        profile.record(ProfileBucket::MlpResidual, || Ok(residual.add(&mlp_out)?))
    }

    fn logits_from_single_hidden_with_threads(
        &self,
        hidden: &Tensor,
        threads: ThreadPoolConfig,
    ) -> ModelResult<Vec<f32>> {
        ensure_shape(hidden, &[1, self.config.hidden_size], "single_hidden")?;
        let normalized = hidden.rms_norm(
            &self.weights.output_norm_weight,
            self.config.rms_norm_epsilon,
        )?;
        let logits = self
            .weights
            .lm_head
            .matmul_f32_lhs_with_threads(&normalized, threads)?;

        Ok(logits.as_slice().to_vec())
    }

    fn logits_from_single_hidden_profiled_with_threads(
        &self,
        hidden: &Tensor,
        threads: ThreadPoolConfig,
        profile: &mut QuantizedLlamaProfile,
    ) -> ModelResult<Vec<f32>> {
        ensure_shape(hidden, &[1, self.config.hidden_size], "single_hidden")?;
        let normalized = profile.record(ProfileBucket::OutputNorm, || {
            Ok(hidden.rms_norm(
                &self.weights.output_norm_weight,
                self.config.rms_norm_epsilon,
            )?)
        })?;
        let logits = profile.record(ProfileBucket::LmHead, || {
            self.weights
                .lm_head
                .matmul_f32_lhs_with_threads(&normalized, threads)
        })?;

        Ok(logits.as_slice().to_vec())
    }
}

impl LlamaModelWeights {
    pub fn resident_bytes(&self) -> usize {
        tensor_resident_bytes(&self.token_embedding)
            + self
                .layers
                .iter()
                .map(LlamaLayerWeights::resident_bytes)
                .sum::<usize>()
            + tensor_resident_bytes(&self.output_norm_weight)
            + tensor_resident_bytes(&self.lm_head)
    }

    fn validate(&self, config: &LlamaConfig) -> ModelResult<()> {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let vocab = config.vocab_size;
        let head_dim = hidden / config.num_attention_heads;
        let kv_width = config.num_kv_heads * head_dim;

        ensure_shape(&self.token_embedding, &[vocab, hidden], "token_embedding")?;
        if self.layers.len() != config.num_layers {
            return Err(ModelError::Format(format!(
                "expected {} layers, got {}",
                config.num_layers,
                self.layers.len()
            )));
        }

        for (index, layer) in self.layers.iter().enumerate() {
            let prefix = format!("layers.{index}");
            ensure_shape(
                &layer.attention_norm_weight,
                &[hidden],
                &format!("{prefix}.attention_norm_weight"),
            )?;
            ensure_shape(&layer.w_q, &[hidden, hidden], &format!("{prefix}.w_q"))?;
            ensure_shape(&layer.w_k, &[hidden, kv_width], &format!("{prefix}.w_k"))?;
            ensure_shape(&layer.w_v, &[hidden, kv_width], &format!("{prefix}.w_v"))?;
            ensure_shape(&layer.w_o, &[hidden, hidden], &format!("{prefix}.w_o"))?;
            ensure_shape(
                &layer.mlp_norm_weight,
                &[hidden],
                &format!("{prefix}.mlp_norm_weight"),
            )?;
            ensure_shape(
                &layer.w_gate,
                &[hidden, intermediate],
                &format!("{prefix}.w_gate"),
            )?;
            ensure_shape(
                &layer.w_up,
                &[hidden, intermediate],
                &format!("{prefix}.w_up"),
            )?;
            ensure_shape(
                &layer.w_down,
                &[intermediate, hidden],
                &format!("{prefix}.w_down"),
            )?;
        }

        ensure_shape(&self.output_norm_weight, &[hidden], "output_norm_weight")?;
        ensure_shape(&self.lm_head, &[hidden, vocab], "lm_head")?;

        Ok(())
    }
}

impl LlamaLayerWeights {
    pub fn resident_bytes(&self) -> usize {
        tensor_resident_bytes(&self.attention_norm_weight)
            + tensor_resident_bytes(&self.w_q)
            + tensor_resident_bytes(&self.w_k)
            + tensor_resident_bytes(&self.w_v)
            + tensor_resident_bytes(&self.w_o)
            + tensor_resident_bytes(&self.mlp_norm_weight)
            + tensor_resident_bytes(&self.w_gate)
            + tensor_resident_bytes(&self.w_up)
            + tensor_resident_bytes(&self.w_down)
    }
}

impl QuantizedLlamaModelWeights {
    pub fn new(
        token_embedding: QuantizedEmbeddingWeight,
        layers: Vec<QuantizedLlamaLayerWeights>,
        output_norm_weight: Tensor,
        lm_head: QuantizedLinearWeight,
    ) -> Self {
        Self {
            token_embedding,
            layers,
            output_norm_weight,
            lm_head,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.token_embedding.resident_bytes()
            + self
                .layers
                .iter()
                .map(QuantizedLlamaLayerWeights::resident_bytes)
                .sum::<usize>()
            + tensor_resident_bytes(&self.output_norm_weight)
            + self.lm_head.resident_bytes()
    }

    fn from_f32(
        weights: &LlamaModelWeights,
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<Self> {
        Ok(Self {
            token_embedding: QuantizedEmbeddingWeight::from_f32(weights.token_embedding.clone()),
            layers: weights
                .layers
                .iter()
                .map(|layer| QuantizedLlamaLayerWeights::from_f32(layer, quantization, block_size))
                .collect::<ModelResult<Vec<_>>>()?,
            output_norm_weight: weights.output_norm_weight.clone(),
            lm_head: QuantizedLinearWeight::quantize_rhs(
                &weights.lm_head,
                quantization,
                block_size,
            )?,
        })
    }

    fn validate(&self, config: &LlamaConfig) -> ModelResult<()> {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let vocab = config.vocab_size;
        let head_dim = hidden / config.num_attention_heads;
        let kv_width = config.num_kv_heads * head_dim;

        ensure_quantized_embedding_shape(
            &self.token_embedding,
            &[vocab, hidden],
            "token_embedding",
        )?;
        if self.layers.len() != config.num_layers {
            return Err(ModelError::Format(format!(
                "expected {} quantized layers, got {}",
                config.num_layers,
                self.layers.len()
            )));
        }

        for (index, layer) in self.layers.iter().enumerate() {
            let prefix = format!("layers.{index}");
            ensure_shape(
                &layer.attention_norm_weight,
                &[hidden],
                &format!("{prefix}.attention_norm_weight"),
            )?;
            ensure_quantized_linear_shape(&layer.w_q, &[hidden, hidden], &format!("{prefix}.w_q"))?;
            ensure_quantized_linear_shape(
                &layer.w_k,
                &[hidden, kv_width],
                &format!("{prefix}.w_k"),
            )?;
            ensure_quantized_linear_shape(
                &layer.w_v,
                &[hidden, kv_width],
                &format!("{prefix}.w_v"),
            )?;
            ensure_quantized_linear_shape(&layer.w_o, &[hidden, hidden], &format!("{prefix}.w_o"))?;
            ensure_shape(
                &layer.mlp_norm_weight,
                &[hidden],
                &format!("{prefix}.mlp_norm_weight"),
            )?;
            ensure_quantized_linear_shape(
                &layer.w_gate,
                &[hidden, intermediate],
                &format!("{prefix}.w_gate"),
            )?;
            ensure_quantized_linear_shape(
                &layer.w_up,
                &[hidden, intermediate],
                &format!("{prefix}.w_up"),
            )?;
            ensure_quantized_linear_shape(
                &layer.w_down,
                &[intermediate, hidden],
                &format!("{prefix}.w_down"),
            )?;
        }

        ensure_shape(&self.output_norm_weight, &[hidden], "output_norm_weight")?;
        ensure_quantized_linear_shape(&self.lm_head, &[hidden, vocab], "lm_head")?;

        Ok(())
    }
}

impl QuantizedLlamaLayerWeights {
    pub fn resident_bytes(&self) -> usize {
        tensor_resident_bytes(&self.attention_norm_weight)
            + self.w_q.resident_bytes()
            + self.w_k.resident_bytes()
            + self.w_v.resident_bytes()
            + self.w_o.resident_bytes()
            + tensor_resident_bytes(&self.mlp_norm_weight)
            + self.w_gate.resident_bytes()
            + self.w_up.resident_bytes()
            + self.w_down.resident_bytes()
    }

    fn from_f32(
        layer: &LlamaLayerWeights,
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<Self> {
        Ok(Self {
            attention_norm_weight: layer.attention_norm_weight.clone(),
            w_q: QuantizedLinearWeight::quantize_rhs(&layer.w_q, quantization, block_size)?,
            w_k: QuantizedLinearWeight::quantize_rhs(&layer.w_k, quantization, block_size)?,
            w_v: QuantizedLinearWeight::quantize_rhs(&layer.w_v, quantization, block_size)?,
            w_o: QuantizedLinearWeight::quantize_rhs(&layer.w_o, quantization, block_size)?,
            mlp_norm_weight: layer.mlp_norm_weight.clone(),
            w_gate: QuantizedLinearWeight::quantize_rhs(&layer.w_gate, quantization, block_size)?,
            w_up: QuantizedLinearWeight::quantize_rhs(&layer.w_up, quantization, block_size)?,
            w_down: QuantizedLinearWeight::quantize_rhs(&layer.w_down, quantization, block_size)?,
        })
    }
}

fn tensor_resident_bytes(tensor: &Tensor) -> usize {
    size_of_val(tensor.as_slice())
}

fn validate_config(config: &LlamaConfig) -> ModelResult<()> {
    if config.context_length == 0
        || config.vocab_size == 0
        || config.hidden_size == 0
        || config.intermediate_size == 0
        || config.num_layers == 0
        || config.num_attention_heads == 0
        || config.num_kv_heads == 0
    {
        return Err(ModelError::Format(
            "llama config dimensions must be greater than zero".to_owned(),
        ));
    }

    if !config
        .hidden_size
        .is_multiple_of(config.num_attention_heads)
    {
        return Err(ModelError::Format(format!(
            "hidden_size {} must be divisible by num_attention_heads {}",
            config.hidden_size, config.num_attention_heads
        )));
    }

    if !config
        .num_attention_heads
        .is_multiple_of(config.num_kv_heads)
    {
        return Err(ModelError::Format(format!(
            "num_attention_heads {} must be divisible by num_kv_heads {}",
            config.num_attention_heads, config.num_kv_heads
        )));
    }

    let head_dim = config.hidden_size / config.num_attention_heads;
    if !head_dim.is_multiple_of(2) {
        return Err(ModelError::Format(format!(
            "head_dim {head_dim} must be even for RoPE"
        )));
    }

    if config.rope_theta <= 0.0 || !config.rope_theta.is_finite() {
        return Err(ModelError::Format(
            "rope_theta must be finite and greater than zero".to_owned(),
        ));
    }

    if config.rms_norm_epsilon < 0.0 || !config.rms_norm_epsilon.is_finite() {
        return Err(ModelError::Format(
            "rms_norm_epsilon must be finite and non-negative".to_owned(),
        ));
    }

    Ok(())
}

fn apply_rope(
    data: &mut [f32],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    theta: f32,
) -> ModelResult<()> {
    let expected_len = seq_len
        .checked_mul(heads)
        .and_then(|value| value.checked_mul(head_dim))
        .ok_or_else(|| ModelError::Format("RoPE input length overflow".to_owned()))?;
    if data.len() != expected_len {
        return Err(ModelError::Format(format!(
            "RoPE input length mismatch: expected {expected_len}, got {}",
            data.len()
        )));
    }

    for position in 0..seq_len {
        for head in 0..heads {
            let head_offset = (position * heads + head) * head_dim;
            for pair_start in (0..head_dim).step_by(2) {
                let pair = pair_start / 2;
                let inv_frequency = theta.powf(-(pair_start as f32) / head_dim as f32);
                let angle = position as f32 * inv_frequency;
                let cos = angle.cos();
                let sin = angle.sin();
                let x0_index = head_offset + pair * 2;
                let x1_index = x0_index + 1;
                let x0 = data[x0_index];
                let x1 = data[x1_index];

                data[x0_index] = x0 * cos - x1 * sin;
                data[x1_index] = x0 * sin + x1 * cos;
            }
        }
    }

    Ok(())
}

fn apply_rope_at_position(
    data: &mut [f32],
    position: usize,
    heads: usize,
    head_dim: usize,
    theta: f32,
) -> ModelResult<()> {
    let expected_len = heads
        .checked_mul(head_dim)
        .ok_or_else(|| ModelError::Format("RoPE token length overflow".to_owned()))?;
    if data.len() != expected_len {
        return Err(ModelError::Format(format!(
            "RoPE token length mismatch: expected {expected_len}, got {}",
            data.len()
        )));
    }

    for head in 0..heads {
        let head_offset = head * head_dim;
        for pair_start in (0..head_dim).step_by(2) {
            let pair = pair_start / 2;
            let inv_frequency = theta.powf(-(pair_start as f32) / head_dim as f32);
            let angle = position as f32 * inv_frequency;
            let cos = angle.cos();
            let sin = angle.sin();
            let x0_index = head_offset + pair * 2;
            let x1_index = x0_index + 1;
            let x0 = data[x0_index];
            let x1 = data[x1_index];

            data[x0_index] = x0 * cos - x1 * sin;
            data[x1_index] = x0 * sin + x1 * cos;
        }
    }

    Ok(())
}

fn grouped_query_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    config: &LlamaConfig,
    head_dim: usize,
) -> ModelResult<Tensor> {
    let seq_len = q.shape().dims()[0];
    let hidden = config.hidden_size;
    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_kv_heads;
    let kv_group_size = num_heads / num_kv_heads;
    let mut context = vec![0.0; seq_len * hidden];
    let scale = (head_dim as f32).sqrt().recip();

    for target in 0..seq_len {
        for head in 0..num_heads {
            let kv_head = head / kv_group_size;
            let mut scores = vec![0.0; target + 1];

            for (source, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0;
                for dim in 0..head_dim {
                    dot += q_value(q, target, head, dim, num_heads, head_dim)
                        * kv_value(k, source, kv_head, dim, num_kv_heads, head_dim);
                }
                *score = dot * scale;
            }

            let mut probabilities = vec![0.0; scores.len()];
            softmax_f32(&scores, &mut probabilities)?;

            for (source, probability) in probabilities.iter().copied().enumerate() {
                for dim in 0..head_dim {
                    let out_index = (target * num_heads + head) * head_dim + dim;
                    context[out_index] +=
                        probability * kv_value(v, source, kv_head, dim, num_kv_heads, head_dim);
                }
            }
        }
    }

    Ok(Tensor::from_vec(Shape::new([seq_len, hidden])?, context)?)
}

fn grouped_query_attention_cached(
    q: &Tensor,
    cache: &LlamaLayerKvCache,
    target_position: usize,
    config: &LlamaConfig,
    head_dim: usize,
) -> ModelResult<Tensor> {
    ensure_shape(q, &[1, config.hidden_size], "cached_attention_q")?;

    let hidden = config.hidden_size;
    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_kv_heads;
    let kv_group_size = num_heads / num_kv_heads;
    let mut context = vec![0.0; hidden];
    let scale = (head_dim as f32).sqrt().recip();

    for head in 0..num_heads {
        let kv_head = head / kv_group_size;
        let mut scores = vec![0.0; target_position + 1];

        for (source, score) in scores.iter_mut().enumerate() {
            let mut dot = 0.0;
            for dim in 0..head_dim {
                dot += q_value(q, 0, head, dim, num_heads, head_dim)
                    * cache.key_value(source, kv_head, dim, num_kv_heads, head_dim);
            }
            *score = dot * scale;
        }

        let mut probabilities = vec![0.0; scores.len()];
        softmax_f32(&scores, &mut probabilities)?;

        for (source, probability) in probabilities.iter().copied().enumerate() {
            for dim in 0..head_dim {
                let out_index = head * head_dim + dim;
                context[out_index] +=
                    probability * cache.value_value(source, kv_head, dim, num_kv_heads, head_dim);
            }
        }
    }

    Ok(Tensor::from_vec(Shape::new([1, hidden])?, context)?)
}

fn grouped_query_attention_cached_profiled(
    q: &Tensor,
    cache: &LlamaLayerKvCache,
    target_position: usize,
    config: &LlamaConfig,
    head_dim: usize,
    profile: &mut QuantizedLlamaProfile,
) -> ModelResult<Tensor> {
    ensure_shape(q, &[1, config.hidden_size], "cached_attention_q")?;

    let hidden = config.hidden_size;
    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_kv_heads;
    let kv_group_size = num_heads / num_kv_heads;
    let mut context = vec![0.0; hidden];
    let scale = (head_dim as f32).sqrt().recip();

    for head in 0..num_heads {
        let kv_head = head / kv_group_size;
        let mut scores = vec![0.0; target_position + 1];

        let scores_start = Instant::now();
        for (source, score) in scores.iter_mut().enumerate() {
            let mut dot = 0.0;
            for dim in 0..head_dim {
                dot += q_value(q, 0, head, dim, num_heads, head_dim)
                    * cache.key_value(source, kv_head, dim, num_kv_heads, head_dim);
            }
            *score = dot * scale;
        }
        profile.add(ProfileBucket::AttentionScores, scores_start.elapsed());

        let mut probabilities = vec![0.0; scores.len()];
        profile.record(ProfileBucket::AttentionSoftmax, || {
            softmax_f32(&scores, &mut probabilities).map_err(ModelError::from)
        })?;

        let values_start = Instant::now();
        for (source, probability) in probabilities.iter().copied().enumerate() {
            for dim in 0..head_dim {
                let out_index = head * head_dim + dim;
                context[out_index] +=
                    probability * cache.value_value(source, kv_head, dim, num_kv_heads, head_dim);
            }
        }
        profile.add(ProfileBucket::AttentionValues, values_start.elapsed());
    }

    Ok(Tensor::from_vec(Shape::new([1, hidden])?, context)?)
}

fn grouped_query_attention_paged(
    q: &Tensor,
    cache: &LlamaPagedLayerKvCache,
    attention_start: usize,
    target_position: usize,
    config: &LlamaConfig,
    head_dim: usize,
) -> ModelResult<Tensor> {
    ensure_shape(q, &[1, config.hidden_size], "paged_cached_attention_q")?;

    if attention_start > target_position {
        return Err(ModelError::Format(format!(
            "paged attention start {attention_start} exceeds target position {target_position}"
        )));
    }

    let hidden = config.hidden_size;
    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_kv_heads;
    let kv_group_size = num_heads / num_kv_heads;
    let source_count = target_position - attention_start + 1;
    let mut context = vec![0.0; hidden];
    let scale = (head_dim as f32).sqrt().recip();

    for head in 0..num_heads {
        let kv_head = head / kv_group_size;
        let mut scores = vec![0.0; source_count];

        for (score_index, score) in scores.iter_mut().enumerate() {
            let source = attention_start + score_index;
            let mut dot = 0.0;
            for dim in 0..head_dim {
                dot += q_value(q, 0, head, dim, num_heads, head_dim)
                    * cache.key_value(
                        source,
                        attention_start,
                        kv_head,
                        dim,
                        num_kv_heads,
                        head_dim,
                    )?;
            }
            *score = dot * scale;
        }

        let mut probabilities = vec![0.0; scores.len()];
        softmax_f32(&scores, &mut probabilities)?;

        for (score_index, probability) in probabilities.iter().copied().enumerate() {
            let source = attention_start + score_index;
            for dim in 0..head_dim {
                let out_index = head * head_dim + dim;
                context[out_index] += probability
                    * cache.value_value(
                        source,
                        attention_start,
                        kv_head,
                        dim,
                        num_kv_heads,
                        head_dim,
                    )?;
            }
        }
    }

    Ok(Tensor::from_vec(Shape::new([1, hidden])?, context)?)
}

fn q_value(
    tensor: &Tensor,
    position: usize,
    head: usize,
    dim: usize,
    heads: usize,
    head_dim: usize,
) -> f32 {
    tensor.as_slice()[(position * heads + head) * head_dim + dim]
}

fn kv_value(
    tensor: &Tensor,
    position: usize,
    head: usize,
    dim: usize,
    heads: usize,
    head_dim: usize,
) -> f32 {
    tensor.as_slice()[(position * heads + head) * head_dim + dim]
}

fn silu_mul(gate: &Tensor, up: &Tensor) -> ModelResult<Tensor> {
    if gate.shape() != up.shape() {
        return Err(ModelError::Format(format!(
            "silu_mul shape mismatch: gate={:?}, up={:?}",
            gate.shape().dims(),
            up.shape().dims()
        )));
    }

    let data = gate
        .as_slice()
        .iter()
        .zip(up.as_slice().iter())
        .map(|(gate_value, up_value)| silu(*gate_value) * *up_value)
        .collect();

    Ok(Tensor::from_vec(gate.shape().clone(), data)?)
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn ensure_shape(tensor: &Tensor, expected: &[usize], name: &str) -> ModelResult<()> {
    if tensor.shape().dims() == expected {
        Ok(())
    } else {
        Err(ModelError::Format(format!(
            "tensor {name} shape mismatch: expected {expected:?}, got {:?}",
            tensor.shape().dims()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!(
                (*left - *right).abs() < 1.0e-5,
                "actual={actual:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn llama_forward_supports_multiple_layers_and_gqa() {
        let model = identity_fixture_model();

        let logits = model.forward_logits(&[1]).unwrap();
        assert_close(&logits, &[0.0, 0.0, 1.0, 0.0]);

        let logits = model.forward_logits(&[1, 2]).unwrap();
        assert_close(&logits, &[0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn prefill_and_decode_match_full_forward_with_nonzero_weights() {
        let model = patterned_fixture_model();
        let tokens = [1, 2, 3, 4];
        let mut cache = model.create_kv_cache();

        let prefill_logits = model.prefill(&tokens[..3], &mut cache).unwrap();
        let full_prefix_logits = model.forward_logits(&tokens[..3]).unwrap();
        assert_close(&prefill_logits, &full_prefix_logits);
        assert_eq!(cache.seq_len(), 3);

        let decode_logits = model.decode(tokens[3], &mut cache).unwrap();
        let full_logits = model.forward_logits(&tokens).unwrap();
        assert_close(&decode_logits, &full_logits);
        assert_eq!(cache.seq_len(), 4);
    }

    #[test]
    fn kv_cache_tracks_used_and_allocated_bytes() {
        let model = patterned_fixture_model();
        let mut cache = model.create_kv_cache();

        assert!(cache.is_empty());
        assert_eq!(cache.capacity_tokens(), model.config().context_length);
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(
            cache.allocated_bytes(),
            model.config().context_length
                * model.config().num_layers
                * model.config().num_kv_heads
                * 2
                * 2
                * size_of::<f32>()
        );

        model.prefill(&[1, 2], &mut cache).unwrap();
        assert_eq!(
            cache.used_bytes(),
            2 * model.config().num_layers * model.config().num_kv_heads * 2 * 2 * size_of::<f32>()
        );

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.used_bytes(), 0);
    }

    #[test]
    fn model_resident_bytes_tracks_weight_storage() {
        let model = patterned_fixture_model();
        let q4 = QuantizedLlamaModel::quantize(
            &model,
            WeightQuantization::Q4,
            WeightQuantization::Q4.default_block_size(),
        )
        .unwrap();

        assert_eq!(model.resident_bytes(), 1200);
        assert_eq!(model.resident_bytes(), model.weights().resident_bytes());
        assert_eq!(q4.resident_bytes(), q4.weights().resident_bytes());
        assert!(q4.resident_bytes() > 0);
        assert!(q4.resident_bytes() < model.resident_bytes());
    }

    #[test]
    fn paged_prefill_and_decode_match_full_forward() {
        let model = patterned_fixture_model();
        let tokens = [1, 2, 3, 4];
        let mut cache = model.create_paged_kv_cache(2).unwrap();

        let prefill_logits = model.prefill_paged(&tokens[..3], &mut cache).unwrap();
        let full_prefix_logits = model.forward_logits(&tokens[..3]).unwrap();
        assert_close(&prefill_logits, &full_prefix_logits);
        assert_eq!(cache.seq_len(), 3);
        assert_eq!(cache.window_start(), 0);

        let decode_logits = model.decode_paged(tokens[3], &mut cache).unwrap();
        let full_logits = model.forward_logits(&tokens).unwrap();
        assert_close(&decode_logits, &full_logits);
        assert_eq!(cache.seq_len(), 4);
        assert_eq!(cache.retained_tokens(), 4);
        assert_eq!(cache.active_blocks(), 4);
        assert_eq!(cache.free_blocks(), 0);
        assert_eq!(
            cache.used_bytes(),
            4 * model.config().num_layers * model.config().num_kv_heads * 2 * 2 * size_of::<f32>()
        );
    }

    #[test]
    fn paged_cache_allocates_on_demand_and_clear_releases_pages() {
        let model = patterned_fixture_model();
        let mut cache = model.create_paged_kv_cache(2).unwrap();

        assert_eq!(cache.block_size_tokens(), 2);
        assert_eq!(cache.capacity_tokens(), model.config().context_length);
        assert_eq!(cache.allocated_bytes(), 0);
        assert_eq!(cache.pool_bytes(), 0);

        model.prefill_paged(&[1, 2, 3], &mut cache).unwrap();
        assert_eq!(cache.active_blocks(), 4);
        assert_eq!(cache.resident_blocks(), 4);
        assert_eq!(cache.free_blocks(), 0);
        assert_eq!(
            cache.used_bytes(),
            3 * model.config().num_layers * model.config().num_kv_heads * 2 * 2 * size_of::<f32>()
        );
        assert_eq!(
            cache.allocated_bytes(),
            4 * 2 * model.config().num_kv_heads * 2 * 2 * size_of::<f32>()
        );

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.active_blocks(), 0);
        assert_eq!(cache.resident_blocks(), 0);
        assert_eq!(cache.free_blocks(), 0);
        assert_eq!(cache.allocated_bytes(), 0);
    }

    #[test]
    fn sliding_paged_cache_releases_full_prefix_blocks() {
        let model = patterned_fixture_model();
        let mut cache = model.create_sliding_paged_kv_cache(2, 3).unwrap();

        model.prefill_paged(&[1, 2, 3, 4, 1], &mut cache).unwrap();

        assert_eq!(cache.sliding_window_tokens(), Some(3));
        assert_eq!(cache.seq_len(), 5);
        assert_eq!(cache.window_start(), 2);
        assert_eq!(cache.retained_tokens(), 3);
        assert_eq!(cache.active_blocks(), 4);
        assert_eq!(cache.free_blocks(), 2);
        assert_eq!(cache.resident_blocks(), 6);
        assert_eq!(
            cache.used_bytes(),
            3 * model.config().num_layers * model.config().num_kv_heads * 2 * 2 * size_of::<f32>()
        );
    }

    #[test]
    fn paged_cache_clone_prefix_can_continue_decoding() {
        let model = patterned_fixture_model();
        let mut cache = model.create_paged_kv_cache(2).unwrap();
        model.prefill_paged(&[1, 2, 3], &mut cache).unwrap();

        let mut prefix = cache.clone_prefix(2).unwrap();
        assert_eq!(prefix.seq_len(), 2);
        assert_eq!(prefix.retained_tokens(), 2);
        assert_eq!(prefix.active_blocks(), model.config().num_layers);

        let logits = model.decode_paged(3, &mut prefix).unwrap();
        let full_logits = model.forward_logits(&[1, 2, 3]).unwrap();

        assert_close(&logits, &full_logits);
    }

    #[test]
    fn paged_cache_rejects_invalid_block_size() {
        let model = patterned_fixture_model();

        let err = model.create_paged_kv_cache(0).unwrap_err();

        assert!(err.to_string().contains("block_size_tokens"));
    }

    #[test]
    fn decode_rejects_context_overflow_without_advancing_cache() {
        let model = patterned_fixture_model();
        let mut cache = model.create_kv_cache();
        model.prefill(&[1, 2, 3, 4, 1, 2], &mut cache).unwrap();

        let err = model.decode(3, &mut cache).unwrap_err();

        assert!(err.to_string().contains("exceeds model limit"));
        assert_eq!(cache.seq_len(), model.config().context_length);
    }

    #[test]
    fn llama_validates_gqa_head_ratio() {
        let mut config = identity_fixture_config();
        config.num_kv_heads = 3;

        let err = LlamaModel::new(config, identity_fixture_weights()).unwrap_err();

        assert!(err.to_string().contains("must be divisible"));
    }

    #[test]
    fn rope_rotates_nonzero_positions() {
        let mut values = vec![
            1.0, 0.0, 0.0, 1.0, // position 0, two heads
            1.0, 0.0, 0.0, 1.0, // position 1, two heads
        ];

        apply_rope(&mut values, 2, 2, 2, 10_000.0).unwrap();

        let cos = 1.0_f32.cos();
        let sin = 1.0_f32.sin();
        assert_close(&values[0..4], &[1.0, 0.0, 0.0, 1.0]);
        assert_close(&values[4..8], &[cos, sin, -sin, cos]);
    }

    fn identity_fixture_model() -> LlamaModel {
        LlamaModel::new(identity_fixture_config(), identity_fixture_weights()).unwrap()
    }

    fn patterned_fixture_model() -> LlamaModel {
        let config = LlamaConfig {
            name: "llama-patterned-fixture".to_owned(),
            context_length: 6,
            vocab_size: 5,
            hidden_size: 4,
            intermediate_size: 6,
            num_layers: 2,
            num_attention_heads: 2,
            num_kv_heads: 1,
            rope_theta: 10_000.0,
            rms_norm_epsilon: 1.0e-5,
        };

        let weights = LlamaModelWeights {
            token_embedding: pattern_tensor([5, 4], 0.15, 0.03),
            layers: vec![patterned_layer(0.01, 0.9), patterned_layer(0.02, 1.1)],
            output_norm_weight: tensor([4], vec![1.0, 0.95, 1.05, 0.9]),
            lm_head: pattern_tensor([4, 5], 0.08, -0.02),
        };

        LlamaModel::new(config, weights).unwrap()
    }

    fn patterned_layer(scale: f32, offset: f32) -> LlamaLayerWeights {
        LlamaLayerWeights {
            attention_norm_weight: tensor([4], vec![offset, 1.0, 1.0 + scale, 0.95]),
            w_q: pattern_tensor([4, 4], scale, 0.01),
            w_k: pattern_tensor([4, 2], scale * 1.3, -0.02),
            w_v: pattern_tensor([4, 2], scale * 0.9, 0.03),
            w_o: pattern_tensor([4, 4], scale * 0.7, -0.01),
            mlp_norm_weight: tensor([4], vec![1.0, offset, 0.9, 1.1]),
            w_gate: pattern_tensor([4, 6], scale * 1.1, 0.02),
            w_up: pattern_tensor([4, 6], scale * 0.8, -0.01),
            w_down: pattern_tensor([6, 4], scale * 0.6, 0.01),
        }
    }

    fn identity_fixture_config() -> LlamaConfig {
        LlamaConfig {
            name: "llama-fixture".to_owned(),
            context_length: 4,
            vocab_size: 4,
            hidden_size: 4,
            intermediate_size: 4,
            num_layers: 2,
            num_attention_heads: 2,
            num_kv_heads: 1,
            rope_theta: 10_000.0,
            rms_norm_epsilon: 0.0,
        }
    }

    fn identity_fixture_weights() -> LlamaModelWeights {
        LlamaModelWeights {
            token_embedding: tensor(
                [4, 4],
                vec![
                    1.0, 0.0, 0.0, 0.0, //
                    0.0, 1.0, 0.0, 0.0, //
                    0.0, 0.0, 1.0, 0.0, //
                    0.0, 0.0, 0.0, 1.0,
                ],
            ),
            layers: vec![zero_layer(), zero_layer()],
            output_norm_weight: tensor([4], vec![1.0, 1.0, 1.0, 1.0]),
            lm_head: tensor(
                [4, 4],
                vec![
                    0.0, 0.5, 0.0, 0.0, //
                    0.0, 0.0, 0.5, 0.0, //
                    0.0, 0.0, 0.0, 0.5, //
                    0.5, 0.0, 0.0, 0.0,
                ],
            ),
        }
    }

    fn zero_layer() -> LlamaLayerWeights {
        LlamaLayerWeights {
            attention_norm_weight: tensor([4], vec![1.0, 1.0, 1.0, 1.0]),
            w_q: zero_tensor([4, 4]),
            w_k: zero_tensor([4, 2]),
            w_v: zero_tensor([4, 2]),
            w_o: zero_tensor([4, 4]),
            mlp_norm_weight: tensor([4], vec![1.0, 1.0, 1.0, 1.0]),
            w_gate: zero_tensor([4, 4]),
            w_up: zero_tensor([4, 4]),
            w_down: zero_tensor([4, 4]),
        }
    }

    fn zero_tensor<const N: usize>(shape: [usize; N]) -> Tensor {
        let len = shape.iter().product();
        tensor(shape, vec![0.0; len])
    }

    fn pattern_tensor<const N: usize>(shape: [usize; N], scale: f32, offset: f32) -> Tensor {
        let len = shape.iter().product();
        let data = (0..len)
            .map(|index| {
                let centered = (index % 7) as f32 - 3.0;
                offset + centered * scale
            })
            .collect();

        tensor(shape, data)
    }

    fn tensor<const N: usize>(shape: [usize; N], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(Shape::new(shape).unwrap(), data).unwrap()
    }
}
