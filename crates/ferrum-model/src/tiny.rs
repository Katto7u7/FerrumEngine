use crate::quantized::ensure_quantized_linear_shape;
use crate::{ModelError, ModelResult, QuantizedLinearWeight, WeightQuantization};
use ferrum_kernels_cpu::softmax_f32;
use ferrum_kernels_cpu::ThreadPoolConfig;
use ferrum_tensor::{Shape, Tensor};
use ferrum_tokenizer::TinyTokenizer;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const FORMAT_MAGIC: &str = "ferrum-tiny-v1";

pub trait CausalLanguageModel {
    fn vocab_size(&self) -> usize;
    fn forward_logits(&self, token_ids: &[usize]) -> ModelResult<Vec<f32>>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct TinyTransformerConfig {
    pub name: String,
    pub context_length: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub rms_norm_epsilon: f32,
}

#[derive(Debug, Clone)]
pub struct TinyTransformerWeights {
    pub token_embedding: Tensor,
    pub attention_norm_weight: Tensor,
    pub w_q: Tensor,
    pub w_k: Tensor,
    pub w_v: Tensor,
    pub w_o: Tensor,
    pub mlp_norm_weight: Tensor,
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
    pub lm_head: Tensor,
}

#[derive(Debug, Clone)]
pub struct TinyTransformer {
    config: TinyTransformerConfig,
    weights: TinyTransformerWeights,
}

#[derive(Debug, Clone)]
pub struct QuantizedTinyTransformerWeights {
    pub token_embedding: Tensor,
    pub attention_norm_weight: Tensor,
    pub w_q: QuantizedLinearWeight,
    pub w_k: QuantizedLinearWeight,
    pub w_v: QuantizedLinearWeight,
    pub w_o: QuantizedLinearWeight,
    pub mlp_norm_weight: Tensor,
    pub w_gate: QuantizedLinearWeight,
    pub w_up: QuantizedLinearWeight,
    pub w_down: QuantizedLinearWeight,
    pub lm_head: QuantizedLinearWeight,
}

#[derive(Debug, Clone)]
pub struct QuantizedTinyTransformer {
    config: TinyTransformerConfig,
    weights: QuantizedTinyTransformerWeights,
}

pub type TinyWeightQuantization = WeightQuantization;

#[derive(Debug, Clone)]
pub struct TinyModelBundle {
    pub tokenizer: TinyTokenizer,
    pub model: TinyTransformer,
}

#[derive(Debug, Clone)]
pub struct QuantizedTinyModelBundle {
    pub tokenizer: TinyTokenizer,
    pub model: QuantizedTinyTransformer,
}

pub struct TinyModelLoader;

impl TinyModelLoader {
    pub fn load_path(path: impl AsRef<Path>) -> ModelResult<TinyModelBundle> {
        let contents = fs::read_to_string(path)?;
        Self::load_str(&contents)
    }

    pub fn load_str(contents: &str) -> ModelResult<TinyModelBundle> {
        let parsed = TinyModelParser::new(contents).parse()?;
        let tokenizer = TinyTokenizer::new(parsed.vocab)?;

        let config = TinyTransformerConfig {
            name: parsed.name,
            context_length: parsed.context_length,
            vocab_size: tokenizer.vocab_size(),
            hidden_size: parsed.hidden_size,
            intermediate_size: parsed.intermediate_size,
            rms_norm_epsilon: parsed.rms_norm_epsilon,
        };

        let weights = TinyTransformerWeights::from_tensors(&config, parsed.tensors)?;
        let model = TinyTransformer::new(config, weights)?;

        Ok(TinyModelBundle { tokenizer, model })
    }
}

impl TinyModelBundle {
    pub fn quantize(
        &self,
        quantization: TinyWeightQuantization,
        block_size: usize,
    ) -> ModelResult<QuantizedTinyModelBundle> {
        Ok(QuantizedTinyModelBundle {
            tokenizer: self.tokenizer.clone(),
            model: QuantizedTinyTransformer::quantize(&self.model, quantization, block_size)?,
        })
    }
}

impl TinyTransformer {
    pub fn new(
        config: TinyTransformerConfig,
        weights: TinyTransformerWeights,
    ) -> ModelResult<Self> {
        weights.validate(&config)?;
        Ok(Self { config, weights })
    }

    pub fn config(&self) -> &TinyTransformerConfig {
        &self.config
    }

    pub fn weights(&self) -> &TinyTransformerWeights {
        &self.weights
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

        let threads = ThreadPoolConfig::new(thread_count);
        let hidden = self.embed_tokens(token_ids)?;
        let attn_norm = hidden.rms_norm(
            &self.weights.attention_norm_weight,
            self.config.rms_norm_epsilon,
        )?;
        let q = attn_norm.matmul_with_threads(&self.weights.w_q, threads)?;
        let k = attn_norm.matmul_with_threads(&self.weights.w_k, threads)?;
        let v = attn_norm.matmul_with_threads(&self.weights.w_v, threads)?;
        let context = causal_attention(&q, &k, &v, self.config.hidden_size)?;
        let attention_out = context.matmul_with_threads(&self.weights.w_o, threads)?;
        let residual = hidden.add(&attention_out)?;

        let mlp_norm =
            residual.rms_norm(&self.weights.mlp_norm_weight, self.config.rms_norm_epsilon)?;
        let gate = mlp_norm.matmul_with_threads(&self.weights.w_gate, threads)?;
        let up = mlp_norm.matmul_with_threads(&self.weights.w_up, threads)?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = activated.matmul_with_threads(&self.weights.w_down, threads)?;
        let final_hidden = residual.add(&mlp_out)?;

        let logits = final_hidden.matmul_with_threads(&self.weights.lm_head, threads)?;
        let vocab_size = self.config.vocab_size;
        let last_start = (token_ids.len() - 1) * vocab_size;

        Ok(logits.as_slice()[last_start..last_start + vocab_size].to_vec())
    }
}

impl QuantizedTinyTransformer {
    pub fn quantize(
        model: &TinyTransformer,
        quantization: TinyWeightQuantization,
        block_size: usize,
    ) -> ModelResult<Self> {
        let weights =
            QuantizedTinyTransformerWeights::from_f32(model.weights(), quantization, block_size)?;
        weights.validate(model.config())?;

        Ok(Self {
            config: model.config().clone(),
            weights,
        })
    }

    pub fn config(&self) -> &TinyTransformerConfig {
        &self.config
    }

    pub fn weights(&self) -> &QuantizedTinyTransformerWeights {
        &self.weights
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

        let threads = ThreadPoolConfig::new(thread_count);
        let hidden = self.embed_tokens(token_ids)?;
        let attn_norm = hidden.rms_norm(
            &self.weights.attention_norm_weight,
            self.config.rms_norm_epsilon,
        )?;
        let q = self
            .weights
            .w_q
            .matmul_f32_lhs_with_threads(&attn_norm, threads)?;
        let k = self
            .weights
            .w_k
            .matmul_f32_lhs_with_threads(&attn_norm, threads)?;
        let v = self
            .weights
            .w_v
            .matmul_f32_lhs_with_threads(&attn_norm, threads)?;
        let context = causal_attention(&q, &k, &v, self.config.hidden_size)?;
        let attention_out = self
            .weights
            .w_o
            .matmul_f32_lhs_with_threads(&context, threads)?;
        let residual = hidden.add(&attention_out)?;

        let mlp_norm =
            residual.rms_norm(&self.weights.mlp_norm_weight, self.config.rms_norm_epsilon)?;
        let gate = self
            .weights
            .w_gate
            .matmul_f32_lhs_with_threads(&mlp_norm, threads)?;
        let up = self
            .weights
            .w_up
            .matmul_f32_lhs_with_threads(&mlp_norm, threads)?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = self
            .weights
            .w_down
            .matmul_f32_lhs_with_threads(&activated, threads)?;
        let final_hidden = residual.add(&mlp_out)?;

        let logits = self
            .weights
            .lm_head
            .matmul_f32_lhs_with_threads(&final_hidden, threads)?;
        let vocab_size = self.config.vocab_size;
        let last_start = (token_ids.len() - 1) * vocab_size;

        Ok(logits.as_slice()[last_start..last_start + vocab_size].to_vec())
    }
}

impl CausalLanguageModel for TinyTransformer {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn forward_logits(&self, token_ids: &[usize]) -> ModelResult<Vec<f32>> {
        self.forward_logits_with_threads(token_ids, 1)
    }
}

impl CausalLanguageModel for QuantizedTinyTransformer {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn forward_logits(&self, token_ids: &[usize]) -> ModelResult<Vec<f32>> {
        self.forward_logits_with_threads(token_ids, 1)
    }
}

impl TinyTransformerWeights {
    fn from_tensors(
        config: &TinyTransformerConfig,
        mut tensors: HashMap<String, Tensor>,
    ) -> ModelResult<Self> {
        let weights = Self {
            token_embedding: take_tensor(&mut tensors, "token_embedding")?,
            attention_norm_weight: take_tensor(&mut tensors, "attention_norm_weight")?,
            w_q: take_tensor(&mut tensors, "w_q")?,
            w_k: take_tensor(&mut tensors, "w_k")?,
            w_v: take_tensor(&mut tensors, "w_v")?,
            w_o: take_tensor(&mut tensors, "w_o")?,
            mlp_norm_weight: take_tensor(&mut tensors, "mlp_norm_weight")?,
            w_gate: take_tensor(&mut tensors, "w_gate")?,
            w_up: take_tensor(&mut tensors, "w_up")?,
            w_down: take_tensor(&mut tensors, "w_down")?,
            lm_head: take_tensor(&mut tensors, "lm_head")?,
        };

        weights.validate(config)?;
        Ok(weights)
    }

    fn validate(&self, config: &TinyTransformerConfig) -> ModelResult<()> {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let vocab = config.vocab_size;

        ensure_shape(&self.token_embedding, &[vocab, hidden], "token_embedding")?;
        ensure_shape(
            &self.attention_norm_weight,
            &[hidden],
            "attention_norm_weight",
        )?;
        ensure_shape(&self.w_q, &[hidden, hidden], "w_q")?;
        ensure_shape(&self.w_k, &[hidden, hidden], "w_k")?;
        ensure_shape(&self.w_v, &[hidden, hidden], "w_v")?;
        ensure_shape(&self.w_o, &[hidden, hidden], "w_o")?;
        ensure_shape(&self.mlp_norm_weight, &[hidden], "mlp_norm_weight")?;
        ensure_shape(&self.w_gate, &[hidden, intermediate], "w_gate")?;
        ensure_shape(&self.w_up, &[hidden, intermediate], "w_up")?;
        ensure_shape(&self.w_down, &[intermediate, hidden], "w_down")?;
        ensure_shape(&self.lm_head, &[hidden, vocab], "lm_head")?;

        Ok(())
    }
}

impl QuantizedTinyTransformerWeights {
    fn from_f32(
        weights: &TinyTransformerWeights,
        quantization: TinyWeightQuantization,
        block_size: usize,
    ) -> ModelResult<Self> {
        let weights = Self {
            token_embedding: weights.token_embedding.clone(),
            attention_norm_weight: weights.attention_norm_weight.clone(),
            w_q: QuantizedLinearWeight::quantize_rhs(&weights.w_q, quantization, block_size)?,
            w_k: QuantizedLinearWeight::quantize_rhs(&weights.w_k, quantization, block_size)?,
            w_v: QuantizedLinearWeight::quantize_rhs(&weights.w_v, quantization, block_size)?,
            w_o: QuantizedLinearWeight::quantize_rhs(&weights.w_o, quantization, block_size)?,
            mlp_norm_weight: weights.mlp_norm_weight.clone(),
            w_gate: QuantizedLinearWeight::quantize_rhs(&weights.w_gate, quantization, block_size)?,
            w_up: QuantizedLinearWeight::quantize_rhs(&weights.w_up, quantization, block_size)?,
            w_down: QuantizedLinearWeight::quantize_rhs(&weights.w_down, quantization, block_size)?,
            lm_head: QuantizedLinearWeight::quantize_rhs(
                &weights.lm_head,
                quantization,
                block_size,
            )?,
        };

        Ok(weights)
    }

    fn validate(&self, config: &TinyTransformerConfig) -> ModelResult<()> {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let vocab = config.vocab_size;

        ensure_shape(&self.token_embedding, &[vocab, hidden], "token_embedding")?;
        ensure_shape(
            &self.attention_norm_weight,
            &[hidden],
            "attention_norm_weight",
        )?;
        ensure_quantized_linear_shape(&self.w_q, &[hidden, hidden], "w_q")?;
        ensure_quantized_linear_shape(&self.w_k, &[hidden, hidden], "w_k")?;
        ensure_quantized_linear_shape(&self.w_v, &[hidden, hidden], "w_v")?;
        ensure_quantized_linear_shape(&self.w_o, &[hidden, hidden], "w_o")?;
        ensure_shape(&self.mlp_norm_weight, &[hidden], "mlp_norm_weight")?;
        ensure_quantized_linear_shape(&self.w_gate, &[hidden, intermediate], "w_gate")?;
        ensure_quantized_linear_shape(&self.w_up, &[hidden, intermediate], "w_up")?;
        ensure_quantized_linear_shape(&self.w_down, &[intermediate, hidden], "w_down")?;
        ensure_quantized_linear_shape(&self.lm_head, &[hidden, vocab], "lm_head")?;

        Ok(())
    }
}

fn causal_attention(q: &Tensor, k: &Tensor, v: &Tensor, hidden_size: usize) -> ModelResult<Tensor> {
    let seq_len = q.shape().dims()[0];
    let mut context = vec![0.0; seq_len * hidden_size];
    let scale = (hidden_size as f32).sqrt().recip();

    for target in 0..seq_len {
        let mut scores = vec![0.0; target + 1];
        for (source, score) in scores.iter_mut().enumerate() {
            let mut dot = 0.0;
            for dim in 0..hidden_size {
                dot += q.as_slice()[target * hidden_size + dim]
                    * k.as_slice()[source * hidden_size + dim];
            }
            *score = dot * scale;
        }

        let mut probabilities = vec![0.0; scores.len()];
        softmax_f32(&scores, &mut probabilities)?;

        for (source, probability) in probabilities.iter().copied().enumerate() {
            for dim in 0..hidden_size {
                context[target * hidden_size + dim] +=
                    probability * v.as_slice()[source * hidden_size + dim];
            }
        }
    }

    Ok(Tensor::from_vec(
        Shape::new([seq_len, hidden_size])?,
        context,
    )?)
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

fn take_tensor(tensors: &mut HashMap<String, Tensor>, name: &'static str) -> ModelResult<Tensor> {
    tensors.remove(name).ok_or(ModelError::MissingTensor(name))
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

#[derive(Debug)]
struct ParsedTinyModel {
    name: String,
    context_length: usize,
    hidden_size: usize,
    intermediate_size: usize,
    rms_norm_epsilon: f32,
    vocab: Vec<String>,
    tensors: HashMap<String, Tensor>,
}

struct TinyModelParser {
    lines: Vec<ParsedLine>,
    cursor: usize,
}

#[derive(Debug, Clone)]
struct ParsedLine {
    number: usize,
    text: String,
}

impl TinyModelParser {
    fn new(contents: &str) -> Self {
        let lines = contents
            .lines()
            .enumerate()
            .filter_map(|(index, line)| {
                let text = line.split('#').next().unwrap_or_default().trim();
                if text.is_empty() {
                    None
                } else {
                    Some(ParsedLine {
                        number: index + 1,
                        text: text.to_owned(),
                    })
                }
            })
            .collect();

        Self { lines, cursor: 0 }
    }

    fn parse(mut self) -> ModelResult<ParsedTinyModel> {
        self.expect_magic()?;

        let mut name = None;
        let mut context_length = None;
        let mut hidden_size = None;
        let mut intermediate_size = None;
        let mut rms_norm_epsilon = None;
        let mut vocab = None;
        let mut tensors = HashMap::new();

        while let Some(line) = self.current().cloned() {
            let parts = split_words(&line);
            match parts.first().copied() {
                Some("name") => {
                    name = Some(parse_string_field(&line, &parts, "name")?);
                    self.cursor += 1;
                }
                Some("context_length") => {
                    context_length = Some(parse_usize_field(&line, &parts, "context_length")?);
                    self.cursor += 1;
                }
                Some("hidden_size") => {
                    hidden_size = Some(parse_usize_field(&line, &parts, "hidden_size")?);
                    self.cursor += 1;
                }
                Some("intermediate_size") => {
                    intermediate_size =
                        Some(parse_usize_field(&line, &parts, "intermediate_size")?);
                    self.cursor += 1;
                }
                Some("rms_norm_epsilon") => {
                    rms_norm_epsilon = Some(parse_f32_field(&line, &parts, "rms_norm_epsilon")?);
                    self.cursor += 1;
                }
                Some("vocab") => {
                    vocab = Some(self.parse_vocab()?);
                }
                Some("tensor") => {
                    let (tensor_name, tensor) = self.parse_tensor()?;
                    if tensors.insert(tensor_name.clone(), tensor).is_some() {
                        return Err(ModelError::Format(format!(
                            "line {}: duplicate tensor {tensor_name}",
                            line.number
                        )));
                    }
                }
                Some(other) => {
                    return Err(ModelError::Format(format!(
                        "line {}: unknown directive {other}",
                        line.number
                    )));
                }
                None => unreachable!("blank lines are filtered"),
            }
        }

        Ok(ParsedTinyModel {
            name: name.ok_or(ModelError::MissingField("name"))?,
            context_length: context_length.ok_or(ModelError::MissingField("context_length"))?,
            hidden_size: hidden_size.ok_or(ModelError::MissingField("hidden_size"))?,
            intermediate_size: intermediate_size
                .ok_or(ModelError::MissingField("intermediate_size"))?,
            rms_norm_epsilon: rms_norm_epsilon
                .ok_or(ModelError::MissingField("rms_norm_epsilon"))?,
            vocab: vocab.ok_or(ModelError::MissingField("vocab"))?,
            tensors,
        })
    }

    fn expect_magic(&mut self) -> ModelResult<()> {
        let line = self
            .current()
            .ok_or_else(|| ModelError::Format("empty model file".to_owned()))?;
        if line.text != FORMAT_MAGIC {
            return Err(ModelError::Format(format!(
                "line {}: expected {FORMAT_MAGIC}, got {}",
                line.number, line.text
            )));
        }
        self.cursor += 1;
        Ok(())
    }

    fn parse_vocab(&mut self) -> ModelResult<Vec<String>> {
        let start_line = self.current().expect("cursor points at vocab").number;
        self.cursor += 1;

        let mut vocab = Vec::new();
        while let Some(line) = self.current() {
            if line.text == "end" {
                self.cursor += 1;
                if vocab.is_empty() {
                    return Err(ModelError::Format(format!(
                        "line {start_line}: vocab section is empty"
                    )));
                }
                return Ok(vocab);
            }

            let parts = split_words(line);
            if parts.len() != 1 {
                return Err(ModelError::Format(format!(
                    "line {}: vocab tokens cannot contain whitespace",
                    line.number
                )));
            }
            vocab.push(line.text.clone());
            self.cursor += 1;
        }

        Err(ModelError::Format(format!(
            "line {start_line}: vocab section is missing end"
        )))
    }

    fn parse_tensor(&mut self) -> ModelResult<(String, Tensor)> {
        let line = self.current().expect("cursor points at tensor").clone();
        let parts = split_words(&line);
        if parts.len() < 3 {
            return Err(ModelError::Format(format!(
                "line {}: tensor directive must include name and dimensions",
                line.number
            )));
        }

        let name = parts[1].to_owned();
        let mut dims = Vec::with_capacity(parts.len() - 2);
        for dim in &parts[2..] {
            dims.push(parse_usize(line.number, dim)?);
        }
        let shape = Shape::new(dims)?;
        let expected_values = shape.num_elements();
        self.cursor += 1;

        let mut values = Vec::with_capacity(expected_values);
        while let Some(value_line) = self.current() {
            if value_line.text == "end" {
                self.cursor += 1;
                if values.len() != expected_values {
                    return Err(ModelError::Format(format!(
                        "line {}: tensor {name} expected {expected_values} values, got {}",
                        line.number,
                        values.len()
                    )));
                }
                return Ok((name, Tensor::from_vec(shape, values)?));
            }

            for value in split_words(value_line) {
                values.push(parse_f32(value_line.number, value)?);
            }
            self.cursor += 1;
        }

        Err(ModelError::Format(format!(
            "line {}: tensor {name} section is missing end",
            line.number
        )))
    }

    fn current(&self) -> Option<&ParsedLine> {
        self.lines.get(self.cursor)
    }
}

fn split_words(line: &ParsedLine) -> Vec<&str> {
    line.text.split_whitespace().collect()
}

fn parse_string_field(
    line: &ParsedLine,
    parts: &[&str],
    field_name: &'static str,
) -> ModelResult<String> {
    if parts.len() != 2 {
        return Err(ModelError::Format(format!(
            "line {}: {field_name} requires exactly one value",
            line.number
        )));
    }
    Ok(parts[1].to_owned())
}

fn parse_usize_field(
    line: &ParsedLine,
    parts: &[&str],
    field_name: &'static str,
) -> ModelResult<usize> {
    if parts.len() != 2 {
        return Err(ModelError::Format(format!(
            "line {}: {field_name} requires exactly one value",
            line.number
        )));
    }
    parse_usize(line.number, parts[1])
}

fn parse_f32_field(
    line: &ParsedLine,
    parts: &[&str],
    field_name: &'static str,
) -> ModelResult<f32> {
    if parts.len() != 2 {
        return Err(ModelError::Format(format!(
            "line {}: {field_name} requires exactly one value",
            line.number
        )));
    }
    parse_f32(line.number, parts[1])
}

fn parse_usize(line_number: usize, value: &str) -> ModelResult<usize> {
    let parsed = value.parse::<usize>().map_err(|error| {
        ModelError::Format(format!(
            "line {line_number}: invalid usize value {value}: {error}"
        ))
    })?;
    if parsed == 0 {
        return Err(ModelError::Format(format!(
            "line {line_number}: dimensions and sizes must be greater than zero"
        )));
    }
    Ok(parsed)
}

fn parse_f32(line_number: usize, value: &str) -> ModelResult<f32> {
    let parsed = value.parse::<f32>().map_err(|error| {
        ModelError::Format(format!(
            "line {line_number}: invalid f32 value {value}: {error}"
        ))
    })?;
    if !parsed.is_finite() {
        return Err(ModelError::Format(format!(
            "line {line_number}: value must be finite"
        )));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_MODEL: &str = include_str!("../../../tests/fixtures/tiny_v1.ferrum");

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!(
                (*left - *right).abs() < 1.0e-6,
                "actual={actual:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn loader_builds_tiny_model_and_tokenizer() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();

        assert_eq!(bundle.model.config().name, "tiny-reference");
        assert_eq!(bundle.model.config().hidden_size, 2);
        assert_eq!(bundle.tokenizer.token_id("hello").unwrap(), 1);
        assert_eq!(bundle.tokenizer.token_id("world").unwrap(), 2);
    }

    #[test]
    fn forward_logits_match_identity_fixture_reference() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();
        let prompt = bundle.tokenizer.encode("hello").unwrap();

        let logits = bundle.model.forward_logits(&prompt).unwrap();

        assert_close(&logits, &[0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn threaded_forward_matches_serial_identity_fixture() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();
        let prompt = bundle.tokenizer.encode("hello").unwrap();

        let serial = bundle.model.forward_logits(&prompt).unwrap();
        let threaded = bundle
            .model
            .forward_logits_with_threads(&prompt, 4)
            .unwrap();

        assert_close(&threaded, &serial);
    }

    #[test]
    fn q8_quantized_tiny_forward_matches_identity_fixture() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();
        let quantized = bundle
            .quantize(
                TinyWeightQuantization::Q8,
                TinyWeightQuantization::Q8.default_block_size(),
            )
            .unwrap();
        let prompt = quantized.tokenizer.encode("hello").unwrap();

        let logits = quantized.model.forward_logits(&prompt).unwrap();

        assert_close(&logits, &[0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn threaded_quantized_forward_matches_serial_identity_fixture() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();
        let quantized = bundle
            .quantize(
                TinyWeightQuantization::Q8,
                TinyWeightQuantization::Q8.default_block_size(),
            )
            .unwrap();
        let prompt = quantized.tokenizer.encode("hello").unwrap();

        let serial = quantized.model.forward_logits(&prompt).unwrap();
        let threaded = quantized
            .model
            .forward_logits_with_threads(&prompt, 4)
            .unwrap();

        assert_close(&threaded, &serial);
    }

    #[test]
    fn q4_quantized_tiny_forward_matches_identity_fixture() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();
        let quantized = bundle
            .quantize(
                TinyWeightQuantization::Q4,
                TinyWeightQuantization::Q4.default_block_size(),
            )
            .unwrap();
        let prompt = quantized.tokenizer.encode("hello").unwrap();

        let logits = quantized.model.forward_logits(&prompt).unwrap();

        assert_close(&logits, &[0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn loader_rejects_missing_tensor() {
        let invalid = TINY_MODEL.replace("tensor lm_head 2 4", "tensor missing_lm_head 2 4");

        let err = TinyModelLoader::load_str(&invalid).unwrap_err();

        assert!(err.to_string().contains("missing model tensor: lm_head"));
    }

    #[test]
    fn forward_rejects_context_overflow() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();

        let err = bundle.model.forward_logits(&[1, 1, 1, 1, 1]).unwrap_err();

        assert!(err.to_string().contains("exceeds model limit"));
    }
}
