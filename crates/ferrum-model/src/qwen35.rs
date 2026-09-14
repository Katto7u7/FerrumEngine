use crate::{ModelError, ModelResult};
use ferrum_format::{Architecture, GgmlType, GgufFile, GgufTensorInfo, GgufValue, ModelDescriptor};
use ferrum_kernels_cpu::{
    matmul_gguf_q4_0_f32_parallel, matmul_gguf_q8_0_f32_parallel, matmul_q6_k_f32_parallel,
    softmax_f32, unpack_q6_k_value, MatmulGgufF32Dims, MatmulQ6KF32Dims, ThreadPoolConfig,
    GGUF_Q4_0_BLOCK_BYTES, GGUF_Q4_0_BLOCK_SIZE, GGUF_Q8_0_BLOCK_BYTES, GGUF_Q8_0_BLOCK_SIZE,
    Q6_K_BLOCK_BYTES, Q6_K_BLOCK_SIZE,
};
use ferrum_tensor::{Shape, Tensor};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const COMMON_LAYER_TENSORS: &[&str] = &[
    "attn_norm.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "post_attention_norm.weight",
];

const SPLIT_ATTENTION_TENSORS: &[&str] = &[
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
];

const FUSED_ATTENTION_TENSORS: &[&str] = &["attn_qkv.weight", "attn_gate.weight"];

const SSM_TENSORS: &[&str] = &[
    "ssm_a",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
];

const NEXTN_TENSORS: &[&str] = &[
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.shared_head_norm.weight",
];

const QWEN35_LINEAR_MATMUL_CHUNK_ROWS: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen35Plan {
    pub block_count: usize,
    pub base_layer_count: usize,
    pub full_attention_interval: Option<usize>,
    pub nextn_predict_layers: usize,
    pub attention_key_length: Option<usize>,
    pub attention_value_length: Option<usize>,
    pub rope_dimension_count: Option<usize>,
    pub ssm_conv_kernel: Option<usize>,
    pub ssm_state_size: Option<usize>,
    pub ssm_group_count: Option<usize>,
    pub ssm_time_step_rank: Option<usize>,
    pub ssm_inner_size: Option<usize>,
    pub layers: Vec<Qwen35LayerPlan>,
    pub global_missing_tensors: Vec<String>,
    pub layout_warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen35LayerPlan {
    pub index: usize,
    pub kind: Qwen35LayerKind,
    pub attention_layout: Option<Qwen35AttentionLayout>,
    pub has_ssm: bool,
    pub has_nextn: bool,
    pub tensor_count: usize,
    pub missing_tensors: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35LayerKind {
    HybridSsmAttention,
    FullAttention,
    NextnPrediction,
    Incomplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35AttentionLayout {
    FusedQkv,
    SplitQkv,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen35GgufLoader;

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Inventory {
    pub model_path: PathBuf,
    pub descriptor: ModelDescriptor,
    pub plan: Qwen35Plan,
    pub token_embedding: Qwen35TensorRef,
    pub output_norm: Qwen35TensorRef,
    pub output: Option<Qwen35TensorRef>,
    pub layers: Vec<Qwen35LayerInventory>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen35LayerInventory {
    pub index: usize,
    pub kind: Qwen35LayerKind,
    pub attention_layout: Option<Qwen35AttentionLayout>,
    pub attention: Vec<Qwen35TensorRef>,
    pub mlp: Vec<Qwen35TensorRef>,
    pub ssm: Vec<Qwen35TensorRef>,
    pub nextn: Vec<Qwen35TensorRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen35TensorRef {
    pub name: String,
    pub shape: Vec<usize>,
    pub tensor_type: GgmlType,
    pub absolute_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35LinearAttentionShapePlan {
    pub conv_kernel: usize,
    pub state_size: usize,
    pub group_count: usize,
    pub time_step_rank: usize,
    pub inner_size: usize,
    pub key_width: usize,
    pub value_head_dim: usize,
    pub value_width: usize,
    pub conv_width: usize,
}

#[derive(Debug, Clone)]
pub struct Qwen35LinearAttentionProjection {
    pub plan: Qwen35LinearAttentionShapePlan,
    pub q_channels: Tensor,
    pub k_channels: Tensor,
    pub v_channels: Tensor,
    pub gate_channels: Tensor,
}

#[derive(Debug, Clone)]
pub struct Qwen35LinearAttentionConvolution {
    pub plan: Qwen35LinearAttentionShapePlan,
    pub q_channels: Tensor,
    pub k_channels: Tensor,
    pub v_channels: Tensor,
    pub gate_channels: Tensor,
}

#[derive(Debug, Clone)]
pub struct Qwen35LinearAttentionForward {
    pub plan: Qwen35LinearAttentionShapePlan,
    pub output: Tensor,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35TopLogit {
    pub token_id: usize,
    pub logit: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35ChunkedLogits {
    pub tensor_name: String,
    pub tensor_type: GgmlType,
    pub processed_rows: usize,
    pub disk_read_bytes: usize,
    pub max_raw_chunk_bytes: usize,
    pub max_decoded_chunk_bytes: usize,
    pub top_logits: Vec<Qwen35TopLogit>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35OutputRowCache {
    tensor_name: String,
    tensor_type: GgmlType,
    hidden_size: usize,
    rows: Vec<Qwen35OutputCachedRow>,
    disk_read_bytes: usize,
    max_raw_row_bytes: usize,
    max_decoded_row_bytes: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct Qwen35OutputCachedRow {
    token_id: usize,
    values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35ProjectionFeatureSelection {
    Spaced,
    ColumnNorm,
    BlockMean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35ProjectionIndexValueQuantization {
    F32,
    Q8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35OutputProjectionIndexConfig {
    pub feature_count: usize,
    pub chunk_rows: usize,
    pub row_limit: Option<usize>,
    pub feature_selection: Qwen35ProjectionFeatureSelection,
    pub value_quantization: Qwen35ProjectionIndexValueQuantization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35ProjectionFeatureSpan {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35OutputProjectionIndex {
    pub tensor_name: String,
    pub tensor_type: GgmlType,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub processed_rows: usize,
    pub feature_dims: Vec<usize>,
    pub feature_spans: Vec<Qwen35ProjectionFeatureSpan>,
    pub values: Vec<f32>,
    pub q8_values: Option<Qwen35OutputProjectionIndexQ8Values>,
    pub disk_read_bytes: usize,
    pub max_raw_chunk_bytes: usize,
    pub max_decoded_chunk_bytes: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35OutputProjectionIndexQ8Values {
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35TopLogitsConfig {
    pub thread_count: usize,
    pub layer_count: usize,
    pub top: usize,
    pub chunk_rows: usize,
    pub row_limit: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Qwen35LinearAttentionCache {
    plan: Qwen35LinearAttentionShapePlan,
    conv_state: Vec<f32>,
    ssm_state: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Qwen35FullAttentionCache {
    capacity: usize,
    len: usize,
    num_kv_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    k_state: Vec<f32>,
    v_state: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Qwen35RecurrentCache {
    linear_attention: Vec<Option<Qwen35LinearAttentionCache>>,
    full_attention: Vec<Option<Qwen35FullAttentionCache>>,
}

impl Qwen35Plan {
    pub fn from_gguf(gguf: &GgufFile, descriptor: &ModelDescriptor) -> Self {
        debug_assert_eq!(descriptor.architecture, Architecture::Qwen35);

        let tensor_names = tensor_names(gguf);
        let block_count = descriptor.metadata.num_layers;
        let nextn_predict_layers = metadata_usize(gguf, "qwen35.nextn_predict_layers").unwrap_or(0);
        let base_layer_count = block_count.saturating_sub(nextn_predict_layers);
        let full_attention_interval =
            metadata_usize(gguf, "qwen35.full_attention_interval").filter(|value| *value > 0);
        let attention_key_length = metadata_usize(gguf, "qwen35.attention.key_length");
        let attention_value_length = metadata_usize(gguf, "qwen35.attention.value_length");
        let rope_dimension_count = metadata_usize(gguf, "qwen35.rope.dimension_count");
        let ssm_conv_kernel = metadata_usize(gguf, "qwen35.ssm.conv_kernel");
        let ssm_state_size = metadata_usize(gguf, "qwen35.ssm.state_size");
        let ssm_group_count = metadata_usize(gguf, "qwen35.ssm.group_count");
        let ssm_time_step_rank = metadata_usize(gguf, "qwen35.ssm.time_step_rank");
        let ssm_inner_size = metadata_usize(gguf, "qwen35.ssm.inner_size");

        let mut global_missing_tensors = Vec::new();
        require_global_tensor(
            &tensor_names,
            &mut global_missing_tensors,
            "token_embd.weight",
        );
        require_global_tensor(
            &tensor_names,
            &mut global_missing_tensors,
            "output_norm.weight",
        );

        let mut layers = Vec::with_capacity(block_count);
        let mut layout_warnings = Vec::new();
        for index in 0..block_count {
            layers.push(plan_layer(
                &tensor_names,
                index,
                base_layer_count,
                full_attention_interval,
                &mut layout_warnings,
            ));
        }

        Self {
            block_count,
            base_layer_count,
            full_attention_interval,
            nextn_predict_layers,
            attention_key_length,
            attention_value_length,
            rope_dimension_count,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            layers,
            global_missing_tensors,
            layout_warnings,
        }
    }

    pub fn hybrid_ssm_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.kind == Qwen35LayerKind::HybridSsmAttention)
            .count()
    }

    pub fn full_attention_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.kind == Qwen35LayerKind::FullAttention)
            .count()
    }

    pub fn nextn_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.kind == Qwen35LayerKind::NextnPrediction)
            .count()
    }

    pub fn fused_attention_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.attention_layout == Some(Qwen35AttentionLayout::FusedQkv))
            .count()
    }

    pub fn split_attention_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.attention_layout == Some(Qwen35AttentionLayout::SplitQkv))
            .count()
    }

    pub fn missing_tensors(&self) -> Vec<String> {
        let mut missing = self.global_missing_tensors.clone();
        for layer in &self.layers {
            missing.extend(layer.missing_tensors.iter().cloned());
        }
        missing
    }

    pub fn summary(&self) -> String {
        format!(
            "Qwen35 plan: blocks={}, base_layers={}, hybrid_ssm_layers={}, full_attention_layers={}, fused_attention_layers={}, split_attention_layers={}, nextn_layers={}",
            self.block_count,
            self.base_layer_count,
            self.hybrid_ssm_layers(),
            self.full_attention_layers(),
            self.fused_attention_layers(),
            self.split_attention_layers(),
            self.nextn_layers()
        )
    }

    pub fn metadata_summary(&self) -> String {
        let full_attention_interval = self
            .full_attention_interval
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let attention_key_length = self
            .attention_key_length
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let attention_value_length = self
            .attention_value_length
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let rope_dimension_count = self
            .rope_dimension_count
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let ssm_conv_kernel = self
            .ssm_conv_kernel
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let ssm_state_size = self
            .ssm_state_size
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let ssm_group_count = self
            .ssm_group_count
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let ssm_time_step_rank = self
            .ssm_time_step_rank
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        let ssm_inner_size = self
            .ssm_inner_size
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        format!(
            "Qwen35 metadata: full_attention_interval={}, nextn_predict_layers={}, attention_key_length={}, attention_value_length={}, rope_dimension_count={}, ssm_conv_kernel={}, ssm_state_size={}, ssm_group_count={}, ssm_time_step_rank={}, ssm_inner_size={}",
            full_attention_interval,
            self.nextn_predict_layers,
            attention_key_length,
            attention_value_length,
            rope_dimension_count,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size
        )
    }
}

impl Qwen35GgufLoader {
    pub fn load_inventory_path(path: impl AsRef<Path>) -> ModelResult<Qwen35Inventory> {
        let path = path.as_ref();
        let gguf = GgufFile::read_path(path)?;
        let descriptor = ModelDescriptor::from_gguf(&gguf)?;
        Self::load_inventory_from_gguf(path, &gguf, descriptor)
    }

    pub fn load_inventory_from_gguf(
        path: impl AsRef<Path>,
        gguf: &GgufFile,
        descriptor: ModelDescriptor,
    ) -> ModelResult<Qwen35Inventory> {
        if descriptor.architecture != Architecture::Qwen35 {
            return Err(ModelError::Format(format!(
                "GGUF architecture {} is not supported by Qwen35GgufLoader",
                descriptor.architecture
            )));
        }

        let plan = Qwen35Plan::from_gguf(gguf, &descriptor);
        let missing_tensors = plan.missing_tensors();
        if !missing_tensors.is_empty() {
            return Err(ModelError::Format(format!(
                "Qwen35 inventory is missing required tensors: {}",
                missing_tensors.join("; ")
            )));
        }

        let table = Qwen35TensorTable::new(&gguf.tensors);
        let layers = plan
            .layers
            .iter()
            .map(|layer| inventory_layer(&table, layer))
            .collect::<ModelResult<Vec<_>>>()?;

        Ok(Qwen35Inventory {
            model_path: path.as_ref().to_owned(),
            descriptor,
            plan,
            token_embedding: table.tensor_ref("token_embd.weight")?,
            output_norm: table.tensor_ref("output_norm.weight")?,
            output: table.optional_tensor_ref("output.weight")?,
            layers,
        })
    }
}

impl Qwen35Inventory {
    pub fn resident_bytes(&self) -> usize {
        0
    }

    pub fn token_embedding_matrix_shape(&self) -> ModelResult<(usize, usize)> {
        self.token_embedding.internal_matrix_shape()
    }

    pub fn token_embedding_lookup_read_bytes(&self, token_ids: &[usize]) -> ModelResult<usize> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "Qwen35 token embedding lookup requires at least one token".to_owned(),
            ));
        }

        token_ids.iter().try_fold(0usize, |acc, token_id| {
            let bytes = self.token_embedding.row_read_bytes(*token_id)?;
            acc.checked_add(bytes).ok_or_else(|| {
                ModelError::Format("Qwen35 token embedding read byte estimate overflow".to_owned())
            })
        })
    }

    pub fn embed_tokens(&self, token_ids: &[usize]) -> ModelResult<Tensor> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "Qwen35 token embedding lookup requires at least one token".to_owned(),
            ));
        }

        let (_, hidden_size) = self.token_embedding_matrix_shape()?;
        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let mut values = Vec::with_capacity(token_ids.len() * hidden_size);
        for token_id in token_ids {
            values.extend(reader.read_tensor_row(&self.token_embedding, *token_id)?);
        }

        Ok(Tensor::from_vec(
            Shape::new([token_ids.len(), hidden_size])?,
            values,
        )?)
    }

    pub fn output_projection_matrix_shape(&self) -> ModelResult<(usize, usize)> {
        self.output_tensor_ref().internal_matrix_shape()
    }

    pub fn output_projection_read_bytes(&self) -> ModelResult<usize> {
        usize::try_from(self.output_tensor_ref().byte_len).map_err(|_| {
            ModelError::Format("Qwen35 output projection byte length exceeds usize".to_owned())
        })
    }

    pub fn top_output_logits_from_hidden(
        &self,
        hidden: &Tensor,
        top: usize,
        chunk_rows: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        self.top_output_logits_from_hidden_with_row_limit(hidden, top, chunk_rows, None)
    }

    pub fn top_output_logits_from_hidden_with_row_limit(
        &self,
        hidden: &Tensor,
        top: usize,
        chunk_rows: usize,
        row_limit: Option<usize>,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        if top == 0 {
            return Err(ModelError::Format(
                "Qwen35 top output logits requires top > 0".to_owned(),
            ));
        }
        if chunk_rows == 0 {
            return Err(ModelError::Format(
                "Qwen35 output projection chunk_rows must be greater than zero".to_owned(),
            ));
        }

        let output = self.output_tensor_ref();
        let (vocab_size, hidden_size) = output.internal_matrix_shape()?;
        if hidden_size != self.descriptor.metadata.hidden_size {
            return Err(ModelError::Format(format!(
                "Qwen35 output projection width {hidden_size} does not match hidden size {}",
                self.descriptor.metadata.hidden_size
            )));
        }
        let hidden_values = hidden_last_row(hidden, hidden_size)?;
        let rows_to_process = row_limit.unwrap_or(vocab_size).min(vocab_size);
        if rows_to_process == 0 {
            return Err(ModelError::Format(
                "Qwen35 output projection row limit must process at least one row".to_owned(),
            ));
        }

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let mut top_logits = Vec::with_capacity(top.min(rows_to_process));
        let mut disk_read_bytes = 0usize;
        let mut max_raw_chunk_bytes = 0usize;
        let mut max_decoded_chunk_bytes = 0usize;
        let mut row_start = 0usize;
        while row_start < rows_to_process {
            let row_count = chunk_rows.min(rows_to_process - row_start);
            let rows = reader.read_tensor_rows(output, row_start, row_count)?;
            disk_read_bytes = disk_read_bytes
                .checked_add(rows.read_bytes)
                .ok_or_else(|| {
                    ModelError::Format("Qwen35 output projection read byte overflow".to_owned())
                })?;
            max_raw_chunk_bytes = max_raw_chunk_bytes.max(rows.read_bytes);
            max_decoded_chunk_bytes =
                max_decoded_chunk_bytes.max(std::mem::size_of_val(rows.tensor.as_slice()));

            for (row_offset, row) in rows.tensor.as_slice().chunks_exact(hidden_size).enumerate() {
                let logit = dot(row, hidden_values);
                push_top_logit(
                    &mut top_logits,
                    Qwen35TopLogit {
                        token_id: row_start + row_offset,
                        logit,
                    },
                    top,
                );
            }

            row_start += row_count;
        }

        top_logits.sort_by(compare_top_logits_desc);
        Ok(Qwen35ChunkedLogits {
            tensor_name: output.name.clone(),
            tensor_type: output.tensor_type,
            processed_rows: rows_to_process,
            disk_read_bytes,
            max_raw_chunk_bytes,
            max_decoded_chunk_bytes,
            top_logits,
        })
    }

    pub fn top_output_logits_from_hidden_for_token_ids(
        &self,
        hidden: &Tensor,
        token_ids: &[usize],
        top: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        self.cache_output_rows(token_ids)?
            .top_logits_from_hidden_with_read_metrics(hidden, top)
    }

    pub fn build_output_projection_index(
        &self,
        config: Qwen35OutputProjectionIndexConfig,
    ) -> ModelResult<Qwen35OutputProjectionIndex> {
        if config.chunk_rows == 0 {
            return Err(ModelError::Format(
                "Qwen35 output projection index chunk_rows must be greater than zero".to_owned(),
            ));
        }

        let output = self.output_tensor_ref();
        let (vocab_size, hidden_size) = output.internal_matrix_shape()?;
        let rows_to_process = config.row_limit.unwrap_or(vocab_size).min(vocab_size);
        if rows_to_process == 0 {
            return Err(ModelError::Format(
                "Qwen35 output projection index must process at least one row".to_owned(),
            ));
        }

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let mut disk_read_bytes = 0usize;
        let mut max_raw_chunk_bytes = 0usize;
        let mut max_decoded_chunk_bytes = 0usize;
        let (feature_dims, feature_spans) = match config.feature_selection {
            Qwen35ProjectionFeatureSelection::Spaced => {
                let feature_dims =
                    qwen35_projection_feature_dims(hidden_size, config.feature_count)?;
                let feature_spans = qwen35_point_feature_spans(&feature_dims)?;
                (feature_dims, feature_spans)
            }
            Qwen35ProjectionFeatureSelection::ColumnNorm => {
                let scan = reader.scan_top_output_projection_feature_dims(
                    output,
                    config.feature_count,
                    rows_to_process,
                    config.chunk_rows,
                )?;
                disk_read_bytes = checked_add_model_usize(
                    disk_read_bytes,
                    scan.disk_read_bytes,
                    "Qwen35 output projection index read byte overflow",
                )?;
                max_raw_chunk_bytes = max_raw_chunk_bytes.max(scan.max_raw_chunk_bytes);
                max_decoded_chunk_bytes = max_decoded_chunk_bytes.max(scan.max_decoded_chunk_bytes);
                let feature_spans = qwen35_point_feature_spans(&scan.feature_dims)?;
                (scan.feature_dims, feature_spans)
            }
            Qwen35ProjectionFeatureSelection::BlockMean => {
                let feature_spans =
                    qwen35_projection_feature_spans(hidden_size, config.feature_count)?;
                let feature_dims = feature_spans
                    .iter()
                    .map(|span| span.start)
                    .collect::<Vec<_>>();
                (feature_dims, feature_spans)
            }
        };
        let mut values = Vec::with_capacity(rows_to_process * feature_spans.len());
        let mut row_start = 0usize;
        while row_start < rows_to_process {
            let row_count = config.chunk_rows.min(rows_to_process - row_start);
            let rows = reader.read_tensor_rows(output, row_start, row_count)?;
            disk_read_bytes = checked_add_model_usize(
                disk_read_bytes,
                rows.read_bytes,
                "Qwen35 output projection index read byte overflow",
            )?;
            max_raw_chunk_bytes = max_raw_chunk_bytes.max(rows.read_bytes);
            max_decoded_chunk_bytes =
                max_decoded_chunk_bytes.max(std::mem::size_of_val(rows.tensor.as_slice()));

            for row in rows.tensor.as_slice().chunks_exact(hidden_size) {
                for span in &feature_spans {
                    values.push(qwen35_row_span_average(row, *span));
                }
            }

            row_start += row_count;
        }

        match config.value_quantization {
            Qwen35ProjectionIndexValueQuantization::F32 => {
                Qwen35OutputProjectionIndex::from_parts_with_spans(
                    output.name.clone(),
                    output.tensor_type,
                    vocab_size,
                    hidden_size,
                    rows_to_process,
                    feature_dims,
                    feature_spans,
                    values,
                    disk_read_bytes,
                    max_raw_chunk_bytes,
                    max_decoded_chunk_bytes,
                )
            }
            Qwen35ProjectionIndexValueQuantization::Q8 => {
                let q8_values = qwen35_quantize_projection_index_q8_values(
                    &values,
                    rows_to_process,
                    feature_spans.len(),
                )?;
                Qwen35OutputProjectionIndex::from_q8_parts_with_spans(
                    output.name.clone(),
                    output.tensor_type,
                    vocab_size,
                    hidden_size,
                    rows_to_process,
                    feature_dims,
                    feature_spans,
                    q8_values,
                    disk_read_bytes,
                    max_raw_chunk_bytes,
                    max_decoded_chunk_bytes,
                )
            }
        }
    }

    pub fn cache_output_rows(&self, token_ids: &[usize]) -> ModelResult<Qwen35OutputRowCache> {
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "Qwen35 output row cache requires at least one token id".to_owned(),
            ));
        }

        let output = self.output_tensor_ref();
        let (vocab_size, hidden_size) = output.internal_matrix_shape()?;
        let mut candidate_token_ids = token_ids.to_vec();
        candidate_token_ids.sort_unstable();
        candidate_token_ids.dedup();

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let mut rows = Vec::with_capacity(candidate_token_ids.len());
        let mut disk_read_bytes = 0usize;
        let mut max_raw_chunk_bytes = 0usize;
        let mut max_decoded_chunk_bytes = 0usize;
        for token_id in candidate_token_ids.iter().copied() {
            if token_id >= vocab_size {
                return Err(ModelError::Format(format!(
                    "Qwen35 candidate token id {token_id} is outside output vocab size {vocab_size}"
                )));
            }

            let read_bytes = output.row_read_bytes(token_id)?;
            let row = reader.read_tensor_row(output, token_id)?;
            disk_read_bytes = disk_read_bytes.checked_add(read_bytes).ok_or_else(|| {
                ModelError::Format("Qwen35 candidate output read byte overflow".to_owned())
            })?;
            max_raw_chunk_bytes = max_raw_chunk_bytes.max(read_bytes);
            max_decoded_chunk_bytes =
                max_decoded_chunk_bytes.max(std::mem::size_of_val(row.as_slice()));
            rows.push(Qwen35OutputCachedRow {
                token_id,
                values: row,
            });
        }

        Ok(Qwen35OutputRowCache {
            tensor_name: output.name.clone(),
            tensor_type: output.tensor_type,
            hidden_size,
            rows,
            disk_read_bytes,
            max_raw_row_bytes: max_raw_chunk_bytes,
            max_decoded_row_bytes: max_decoded_chunk_bytes,
        })
    }

    pub fn normalize_output_hidden(&self, hidden: &Tensor) -> ModelResult<Tensor> {
        qwen35_hidden_seq_len(hidden, self.descriptor.metadata.hidden_size)?;
        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let output_norm = reader.read_tensor(&self.output_norm)?;
        Ok(hidden.rms_norm(&output_norm, self.descriptor.metadata.rms_norm_epsilon)?)
    }

    pub fn forward_tokens_to_top_logits(
        &self,
        token_ids: &[usize],
        thread_count: usize,
        top: usize,
        chunk_rows: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        self.forward_tokens_to_top_logits_with_row_limit(
            token_ids,
            thread_count,
            top,
            chunk_rows,
            None,
        )
    }

    pub fn forward_tokens_to_top_logits_with_row_limit(
        &self,
        token_ids: &[usize],
        thread_count: usize,
        top: usize,
        chunk_rows: usize,
        row_limit: Option<usize>,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        let capacity = token_ids.len().max(1);
        let mut cache = self.new_recurrent_cache_with_full_attention(capacity)?;
        self.forward_tokens_to_top_logits_with_cache_and_row_limit(
            token_ids,
            thread_count,
            &mut cache,
            top,
            chunk_rows,
            row_limit,
        )
    }

    pub fn forward_tokens_to_top_logits_with_cache(
        &self,
        token_ids: &[usize],
        thread_count: usize,
        cache: &mut Qwen35RecurrentCache,
        top: usize,
        chunk_rows: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        self.forward_tokens_to_top_logits_with_cache_and_row_limit(
            token_ids,
            thread_count,
            cache,
            top,
            chunk_rows,
            None,
        )
    }

    pub fn forward_tokens_to_top_logits_with_cache_and_row_limit(
        &self,
        token_ids: &[usize],
        thread_count: usize,
        cache: &mut Qwen35RecurrentCache,
        top: usize,
        chunk_rows: usize,
        row_limit: Option<usize>,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        let hidden = self.forward_tokens_to_hidden_with_cache(token_ids, thread_count, cache)?;
        let normalized = self.normalize_output_hidden(&hidden)?;
        self.top_output_logits_from_hidden_with_row_limit(&normalized, top, chunk_rows, row_limit)
    }

    pub fn forward_tokens_to_top_logits_prefix_with_row_limit(
        &self,
        token_ids: &[usize],
        thread_count: usize,
        layer_count: usize,
        top: usize,
        chunk_rows: usize,
        row_limit: Option<usize>,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        let capacity = token_ids.len().max(1);
        let mut cache =
            self.new_recurrent_cache_prefix_with_full_attention(layer_count, capacity)?;
        let hidden = self.forward_tokens_to_hidden_prefix_with_cache(
            token_ids,
            thread_count,
            &mut cache,
            layer_count,
        )?;
        let normalized = self.normalize_output_hidden(&hidden)?;
        self.top_output_logits_from_hidden_with_row_limit(&normalized, top, chunk_rows, row_limit)
    }

    pub fn forward_tokens_to_top_logits_prefix_with_cache_and_row_limit(
        &self,
        token_ids: &[usize],
        cache: &mut Qwen35RecurrentCache,
        config: Qwen35TopLogitsConfig,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        let hidden = self.forward_tokens_to_hidden_prefix_with_cache(
            token_ids,
            config.thread_count,
            cache,
            config.layer_count,
        )?;
        let normalized = self.normalize_output_hidden(&hidden)?;
        self.top_output_logits_from_hidden_with_row_limit(
            &normalized,
            config.top,
            config.chunk_rows,
            config.row_limit,
        )
    }

    pub fn forward_tokens_to_hidden_with_cache(
        &self,
        token_ids: &[usize],
        thread_count: usize,
        cache: &mut Qwen35RecurrentCache,
    ) -> ModelResult<Tensor> {
        self.forward_tokens_to_hidden_prefix_with_cache(
            token_ids,
            thread_count,
            cache,
            self.plan.base_layer_count,
        )
    }

    pub fn forward_tokens_to_hidden_prefix_with_cache(
        &self,
        token_ids: &[usize],
        thread_count: usize,
        cache: &mut Qwen35RecurrentCache,
        layer_count: usize,
    ) -> ModelResult<Tensor> {
        let hidden = self.embed_tokens(token_ids)?;
        self.forward_base_layer_prefix_with_cache(&hidden, thread_count, cache, layer_count)
    }

    pub fn forward_base_layers(&self, hidden: &Tensor, thread_count: usize) -> ModelResult<Tensor> {
        let seq_len = qwen35_hidden_seq_len(hidden, self.descriptor.metadata.hidden_size)?;
        let mut cache = self.new_recurrent_cache_with_full_attention(seq_len)?;
        self.forward_base_layers_with_cache(hidden, thread_count, &mut cache)
    }

    pub fn forward_base_layers_with_cache(
        &self,
        hidden: &Tensor,
        thread_count: usize,
        cache: &mut Qwen35RecurrentCache,
    ) -> ModelResult<Tensor> {
        self.forward_base_layer_prefix_with_cache(
            hidden,
            thread_count,
            cache,
            self.plan.base_layer_count,
        )
    }

    pub fn forward_base_layer_prefix_with_cache(
        &self,
        hidden: &Tensor,
        thread_count: usize,
        cache: &mut Qwen35RecurrentCache,
        layer_count: usize,
    ) -> ModelResult<Tensor> {
        qwen35_hidden_seq_len(hidden, self.descriptor.metadata.hidden_size)?;
        if layer_count > self.plan.base_layer_count {
            return Err(ModelError::Format(format!(
                "Qwen35 base layer prefix {layer_count} exceeds base layer count {}",
                self.plan.base_layer_count
            )));
        }
        let mut current = hidden.clone();
        for layer in self.layers.iter().take(layer_count) {
            current = match layer.kind {
                Qwen35LayerKind::HybridSsmAttention => {
                    let layer_cache = cache.linear_attention_cache_mut(layer.index)?;
                    self.forward_linear_attention_layer_with_cache(
                        layer.index,
                        &current,
                        thread_count,
                        layer_cache,
                    )?
                }
                Qwen35LayerKind::FullAttention => {
                    let layer_cache = cache.full_attention_cache_mut(layer.index)?;
                    self.forward_full_attention_layer_with_cache(
                        layer.index,
                        &current,
                        thread_count,
                        layer_cache,
                    )?
                }
                Qwen35LayerKind::NextnPrediction => {
                    return Err(ModelError::Format(format!(
                        "Qwen35 dispatcher unexpectedly reached nextn layer {} inside base layer prefix {layer_count}",
                        layer.index
                    )));
                }
                Qwen35LayerKind::Incomplete => {
                    return Err(ModelError::Format(format!(
                        "Qwen35 dispatcher cannot execute incomplete layer {}",
                        layer.index
                    )));
                }
            };
        }
        Ok(current)
    }

    pub fn new_recurrent_cache(&self) -> ModelResult<Qwen35RecurrentCache> {
        self.new_recurrent_cache_prefix(self.plan.base_layer_count)
    }

    pub fn new_recurrent_cache_prefix(
        &self,
        layer_count: usize,
    ) -> ModelResult<Qwen35RecurrentCache> {
        self.validate_base_layer_prefix(layer_count)?;

        let linear_attention = self
            .layers
            .iter()
            .map(|layer| {
                if layer.index < layer_count
                    && layer.kind == Qwen35LayerKind::HybridSsmAttention
                    && layer.attention_layout == Some(Qwen35AttentionLayout::FusedQkv)
                {
                    let plan = self.linear_attention_layer_shape_plan(layer.index)?;
                    Ok(Some(Qwen35LinearAttentionCache::new(plan)?))
                } else {
                    Ok(None)
                }
            })
            .collect::<ModelResult<Vec<_>>>()?;

        Ok(Qwen35RecurrentCache {
            linear_attention,
            full_attention: vec![None; self.layers.len()],
        })
    }

    pub fn new_recurrent_cache_with_full_attention(
        &self,
        full_attention_capacity: usize,
    ) -> ModelResult<Qwen35RecurrentCache> {
        self.new_recurrent_cache_prefix_with_full_attention(
            self.plan.base_layer_count,
            full_attention_capacity,
        )
    }

    pub fn new_recurrent_cache_prefix_with_full_attention(
        &self,
        layer_count: usize,
        full_attention_capacity: usize,
    ) -> ModelResult<Qwen35RecurrentCache> {
        self.validate_base_layer_prefix(layer_count)?;
        if full_attention_capacity == 0 {
            return Err(ModelError::Format(
                "Qwen35 full-attention cache capacity must be greater than zero".to_owned(),
            ));
        }

        let mut cache = self.new_recurrent_cache_prefix(layer_count)?;
        cache.full_attention = self
            .layers
            .iter()
            .map(|layer| {
                if layer.index < layer_count
                    && layer.kind == Qwen35LayerKind::FullAttention
                    && layer.attention_layout == Some(Qwen35AttentionLayout::SplitQkv)
                {
                    Ok(Some(self.new_full_attention_cache(
                        layer.index,
                        full_attention_capacity,
                    )?))
                } else {
                    Ok(None)
                }
            })
            .collect::<ModelResult<Vec<_>>>()?;
        Ok(cache)
    }

    pub fn new_full_attention_cache(
        &self,
        layer_index: usize,
        capacity: usize,
    ) -> ModelResult<Qwen35FullAttentionCache> {
        if capacity == 0 {
            return Err(ModelError::Format(
                "Qwen35 full-attention cache capacity must be greater than zero".to_owned(),
            ));
        }

        let plan = self.full_attention_layer_head_plan(layer_index)?;
        Qwen35FullAttentionCache::new(capacity, plan)
    }

    pub fn estimated_recurrent_cache_bytes(&self) -> ModelResult<usize> {
        self.estimated_recurrent_cache_bytes_for_prefix(self.plan.base_layer_count)
    }

    pub fn estimated_recurrent_cache_bytes_for_prefix(
        &self,
        layer_count: usize,
    ) -> ModelResult<usize> {
        self.validate_base_layer_prefix(layer_count)?;
        self.layers
            .iter()
            .take(layer_count)
            .filter(|layer| {
                layer.kind == Qwen35LayerKind::HybridSsmAttention
                    && layer.attention_layout == Some(Qwen35AttentionLayout::FusedQkv)
            })
            .try_fold(0usize, |acc, layer| {
                let plan = self.linear_attention_layer_shape_plan(layer.index)?;
                acc.checked_add(plan.recurrent_cache_bytes()?)
                    .ok_or_else(|| {
                        ModelError::Format(
                            "Qwen35 recurrent cache byte estimate overflow".to_owned(),
                        )
                    })
            })
    }

    pub fn estimated_full_attention_cache_bytes(
        &self,
        sequence_capacity: usize,
    ) -> ModelResult<usize> {
        self.estimated_full_attention_cache_bytes_for_prefix(
            self.plan.base_layer_count,
            sequence_capacity,
        )
    }

    pub fn estimated_full_attention_cache_bytes_for_prefix(
        &self,
        layer_count: usize,
        sequence_capacity: usize,
    ) -> ModelResult<usize> {
        self.validate_base_layer_prefix(layer_count)?;
        if sequence_capacity == 0 {
            return Err(ModelError::Format(
                "Qwen35 full-attention cache capacity must be greater than zero".to_owned(),
            ));
        }

        self.layers
            .iter()
            .take(layer_count)
            .filter(|layer| {
                layer.kind == Qwen35LayerKind::FullAttention
                    && layer.attention_layout == Some(Qwen35AttentionLayout::SplitQkv)
            })
            .try_fold(0usize, |acc, layer| {
                let plan = self.full_attention_layer_head_plan(layer.index)?;
                acc.checked_add(plan.full_attention_cache_bytes(sequence_capacity)?)
                    .ok_or_else(|| {
                        ModelError::Format(
                            "Qwen35 full-attention cache byte estimate overflow".to_owned(),
                        )
                    })
            })
    }

    pub fn estimated_runtime_cache_bytes(&self, sequence_capacity: usize) -> ModelResult<usize> {
        self.estimated_runtime_cache_bytes_for_prefix(self.plan.base_layer_count, sequence_capacity)
    }

    pub fn estimated_runtime_cache_bytes_for_prefix(
        &self,
        layer_count: usize,
        sequence_capacity: usize,
    ) -> ModelResult<usize> {
        let recurrent = self.estimated_recurrent_cache_bytes_for_prefix(layer_count)?;
        let full_attention =
            self.estimated_full_attention_cache_bytes_for_prefix(layer_count, sequence_capacity)?;
        recurrent.checked_add(full_attention).ok_or_else(|| {
            ModelError::Format("Qwen35 runtime cache byte estimate overflow".to_owned())
        })
    }

    pub fn linear_attention_layer_shape_plan(
        &self,
        layer_index: usize,
    ) -> ModelResult<Qwen35LinearAttentionShapePlan> {
        let layer = self.layers.get(layer_index).ok_or_else(|| {
            ModelError::Format(format!(
                "Qwen35 layer {layer_index} is outside inventory layer count {}",
                self.layers.len()
            ))
        })?;
        if layer.kind != Qwen35LayerKind::HybridSsmAttention {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} is {}; only hybrid_ssm_attention layers have fused linear-attention projections",
                layer.kind
            )));
        }
        if layer.attention_layout != Some(Qwen35AttentionLayout::FusedQkv) {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} uses {:?}; only fused_qkv attention has linear-attention channel projections",
                layer.attention_layout
            )));
        }

        let plan = Qwen35LinearAttentionShapePlan::from_plan(&self.plan)?;
        plan.validate_layer(layer, self.descriptor.metadata.hidden_size)?;
        Ok(plan)
    }

    fn full_attention_layer_head_plan(
        &self,
        layer_index: usize,
    ) -> ModelResult<Qwen35AttentionHeadPlan> {
        let layer = self.layers.get(layer_index).ok_or_else(|| {
            ModelError::Format(format!(
                "Qwen35 layer {layer_index} is outside inventory layer count {}",
                self.layers.len()
            ))
        })?;
        if layer.kind != Qwen35LayerKind::FullAttention {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} is {}; only full_attention layers have KV cache",
                layer.kind
            )));
        }
        if layer.attention_layout != Some(Qwen35AttentionLayout::SplitQkv) {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} uses {:?}; only split_qkv attention has KV cache support",
                layer.attention_layout
            )));
        }

        let q_width = projection_output_width(layer.required_tensor("attn_q.weight")?)?;
        let k_width = projection_output_width(layer.required_tensor("attn_k.weight")?)?;
        let v_width = projection_output_width(layer.required_tensor("attn_v.weight")?)?;
        let w_o_input_width = projection_input_width(layer.required_tensor("attn_output.weight")?)?;
        Qwen35AttentionHeadPlan::from_widths(
            q_width,
            k_width,
            v_width,
            w_o_input_width,
            self.descriptor.metadata.num_attention_heads,
            self.descriptor.metadata.num_kv_heads,
            Qwen35AttentionMetadata {
                key_length: self.plan.attention_key_length,
                value_length: self.plan.attention_value_length,
                rope_dim: self.plan.rope_dimension_count,
            },
        )
    }

    fn validate_base_layer_prefix(&self, layer_count: usize) -> ModelResult<()> {
        if layer_count > self.plan.base_layer_count {
            return Err(ModelError::Format(format!(
                "Qwen35 base layer prefix {layer_count} exceeds base layer count {}",
                self.plan.base_layer_count
            )));
        }

        Ok(())
    }

    pub fn project_linear_attention_layer(
        &self,
        layer_index: usize,
        hidden: &Tensor,
        thread_count: usize,
    ) -> ModelResult<Qwen35LinearAttentionProjection> {
        let layer = self.layers.get(layer_index).ok_or_else(|| {
            ModelError::Format(format!(
                "Qwen35 layer {layer_index} is outside inventory layer count {}",
                self.layers.len()
            ))
        })?;
        let plan = self.linear_attention_layer_shape_plan(layer_index)?;
        let hidden_dims = hidden.shape().dims();
        if hidden_dims.len() != 2 || hidden_dims[1] != self.descriptor.metadata.hidden_size {
            return Err(ModelError::Format(format!(
                "Qwen35 hidden state shape mismatch: expected [seq_len, {}], got {hidden_dims:?}",
                self.descriptor.metadata.hidden_size
            )));
        }

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let threads = ThreadPoolConfig::new(thread_count.max(1));
        let attention_norm = reader.read_tensor(layer.required_tensor("attn_norm.weight")?)?;
        let attention_input =
            hidden.rms_norm(&attention_norm, self.descriptor.metadata.rms_norm_epsilon)?;
        let mixed_channels = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_qkv.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let gate_channels = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_gate.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let gate_dims = gate_channels.shape().dims();
        if gate_dims != [hidden_dims[0], plan.value_width] {
            return Err(ModelError::Format(format!(
                "Qwen35 attn_gate projection shape mismatch: expected [{}, {}], got {gate_dims:?}",
                hidden_dims[0], plan.value_width
            )));
        }
        let (q_channels, k_channels, v_channels) =
            split_linear_attention_channels(&mixed_channels, plan)?;

        Ok(Qwen35LinearAttentionProjection {
            plan,
            q_channels,
            k_channels,
            v_channels,
            gate_channels,
        })
    }

    pub fn convolve_linear_attention_layer(
        &self,
        layer_index: usize,
        hidden: &Tensor,
        thread_count: usize,
    ) -> ModelResult<Qwen35LinearAttentionConvolution> {
        let layer = self.layers.get(layer_index).ok_or_else(|| {
            ModelError::Format(format!(
                "Qwen35 layer {layer_index} is outside inventory layer count {}",
                self.layers.len()
            ))
        })?;
        let plan = self.linear_attention_layer_shape_plan(layer_index)?;
        let hidden_dims = hidden.shape().dims();
        if hidden_dims.len() != 2 || hidden_dims[1] != self.descriptor.metadata.hidden_size {
            return Err(ModelError::Format(format!(
                "Qwen35 hidden state shape mismatch: expected [seq_len, {}], got {hidden_dims:?}",
                self.descriptor.metadata.hidden_size
            )));
        }

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let threads = ThreadPoolConfig::new(thread_count.max(1));
        let attention_norm = reader.read_tensor(layer.required_tensor("attn_norm.weight")?)?;
        let attention_input =
            hidden.rms_norm(&attention_norm, self.descriptor.metadata.rms_norm_epsilon)?;
        let conv_weight = reader.read_tensor(layer.required_tensor("ssm_conv1d.weight")?)?;

        let mixed_channels = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_qkv.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let convolved_channels = causal_depthwise_conv_silu(&mixed_channels, &conv_weight, plan)?;
        let gate_channels = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_gate.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let gate_dims = gate_channels.shape().dims();
        if gate_dims != [hidden_dims[0], plan.value_width] {
            return Err(ModelError::Format(format!(
                "Qwen35 attn_gate projection shape mismatch: expected [{}, {}], got {gate_dims:?}",
                hidden_dims[0], plan.value_width
            )));
        }
        let (q_channels, k_channels, v_channels) =
            split_linear_attention_channels(&convolved_channels, plan)?;

        Ok(Qwen35LinearAttentionConvolution {
            plan,
            q_channels,
            k_channels,
            v_channels,
            gate_channels,
        })
    }

    pub fn forward_linear_attention_layer(
        &self,
        layer_index: usize,
        hidden: &Tensor,
        thread_count: usize,
    ) -> ModelResult<Tensor> {
        let plan = self.linear_attention_layer_shape_plan(layer_index)?;
        let mut cache = Qwen35LinearAttentionCache::new(plan)?;
        self.forward_linear_attention_layer_with_cache(
            layer_index,
            hidden,
            thread_count,
            &mut cache,
        )
    }

    pub fn forward_linear_attention_layer_with_cache(
        &self,
        layer_index: usize,
        hidden: &Tensor,
        thread_count: usize,
        cache: &mut Qwen35LinearAttentionCache,
    ) -> ModelResult<Tensor> {
        let layer = self.layers.get(layer_index).ok_or_else(|| {
            ModelError::Format(format!(
                "Qwen35 layer {layer_index} is outside inventory layer count {}",
                self.layers.len()
            ))
        })?;
        let plan = self.linear_attention_layer_shape_plan(layer_index)?;
        if cache.plan != plan {
            return Err(ModelError::Format(format!(
                "Qwen35 linear-attention cache plan mismatch: expected {plan:?}, got {:?}",
                cache.plan
            )));
        }
        let hidden_dims = hidden.shape().dims();
        if hidden_dims.len() != 2 || hidden_dims[1] != self.descriptor.metadata.hidden_size {
            return Err(ModelError::Format(format!(
                "Qwen35 hidden state shape mismatch: expected [seq_len, {}], got {hidden_dims:?}",
                self.descriptor.metadata.hidden_size
            )));
        }

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let threads = ThreadPoolConfig::new(thread_count.max(1));
        let epsilon = self.descriptor.metadata.rms_norm_epsilon;

        let attention_norm = reader.read_tensor(layer.required_tensor("attn_norm.weight")?)?;
        let attention_input = hidden.rms_norm(&attention_norm, epsilon)?;
        let conv_weight = reader.read_tensor(layer.required_tensor("ssm_conv1d.weight")?)?;
        let ssm_a = reader.read_tensor(layer.required_tensor("ssm_a")?)?;
        let ssm_dt_bias = reader.read_tensor(layer.required_tensor("ssm_dt.bias")?)?;
        let ssm_norm = reader.read_tensor(layer.required_tensor("ssm_norm.weight")?)?;

        let mixed_channels = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_qkv.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let convolved_channels =
            causal_depthwise_conv_silu_with_cache(&mixed_channels, &conv_weight, cache)?;
        let (q_channels, k_channels, v_channels) =
            split_linear_attention_channels(&convolved_channels, plan)?;

        let gate_channels = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_gate.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let gate_dims = gate_channels.shape().dims();
        if gate_dims != [hidden_dims[0], plan.value_width] {
            return Err(ModelError::Format(format!(
                "Qwen35 attn_gate projection shape mismatch: expected [{}, {}], got {gate_dims:?}",
                hidden_dims[0], plan.value_width
            )));
        }

        let alpha_input = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("ssm_alpha.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let beta_input = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("ssm_beta.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let alpha = linear_attention_alpha(&alpha_input, &ssm_a, &ssm_dt_bias, plan)?;
        let beta = linear_attention_beta(&beta_input, plan)?;
        let ssm_channels = delta_net_with_cache(
            &q_channels,
            &k_channels,
            &v_channels,
            &alpha,
            &beta,
            cache,
            epsilon,
        )?;
        let gated_channels =
            gated_linear_attention_norm(&ssm_channels, &ssm_norm, &gate_channels, plan, epsilon)?;
        let attention_out = reader.matmul_lhs_with_tensor_rows(
            &gated_channels,
            layer.required_tensor("ssm_out.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let residual = hidden.add(&attention_out)?;

        let mlp_norm = reader.read_tensor(layer.required_tensor("post_attention_norm.weight")?)?;
        let mlp_input = residual.rms_norm(&mlp_norm, epsilon)?;
        let mlp_gate = reader.matmul_lhs_with_tensor_rows(
            &mlp_input,
            layer.required_tensor("ffn_gate.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let mlp_up = reader.matmul_lhs_with_tensor_rows(
            &mlp_input,
            layer.required_tensor("ffn_up.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let activated = silu_mul(&mlp_gate, &mlp_up)?;
        let mlp_out = reader.matmul_lhs_with_tensor_rows(
            &activated,
            layer.required_tensor("ffn_down.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;

        Ok(residual.add(&mlp_out)?)
    }

    pub fn forward_full_attention_layer(
        &self,
        layer_index: usize,
        hidden: &Tensor,
        thread_count: usize,
    ) -> ModelResult<Tensor> {
        let layer = self.layers.get(layer_index).ok_or_else(|| {
            ModelError::Format(format!(
                "Qwen35 layer {layer_index} is outside inventory layer count {}",
                self.layers.len()
            ))
        })?;
        if layer.kind != Qwen35LayerKind::FullAttention {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} is {}; only full_attention layers are supported by this forward path",
                layer.kind
            )));
        }
        if layer.attention_layout != Some(Qwen35AttentionLayout::SplitQkv) {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} uses {:?}; only split_qkv attention is supported by this forward path",
                layer.attention_layout
            )));
        }

        let hidden_dims = hidden.shape().dims();
        if hidden_dims.len() != 2 || hidden_dims[1] != self.descriptor.metadata.hidden_size {
            return Err(ModelError::Format(format!(
                "Qwen35 hidden state shape mismatch: expected [seq_len, {}], got {hidden_dims:?}",
                self.descriptor.metadata.hidden_size
            )));
        }

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let threads = ThreadPoolConfig::new(thread_count.max(1));
        let attention_norm = reader.read_tensor(layer.required_tensor("attn_norm.weight")?)?;
        let attention_input =
            hidden.rms_norm(&attention_norm, self.descriptor.metadata.rms_norm_epsilon)?;
        let mut q = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_q.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let mut k = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_k.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let v = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_v.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let head_plan = Qwen35AttentionHeadPlan::from_qkv_and_output_tensor(
            &q,
            &k,
            &v,
            layer.required_tensor("attn_output.weight")?,
            self.descriptor.metadata.num_attention_heads,
            self.descriptor.metadata.num_kv_heads,
            Qwen35AttentionMetadata {
                key_length: self.plan.attention_key_length,
                value_length: self.plan.attention_value_length,
                rope_dim: self.plan.rope_dimension_count,
            },
        )?;

        let q_norm = reader.read_tensor(layer.required_tensor("attn_q_norm.weight")?)?;
        let k_norm = reader.read_tensor(layer.required_tensor("attn_k_norm.weight")?)?;
        apply_head_rms_norm(
            &mut q,
            head_plan.num_attention_heads,
            head_plan.query_head_dim,
            head_plan.key_head_dim,
            &q_norm,
            self.descriptor.metadata.rms_norm_epsilon,
        )?;
        apply_head_rms_norm(
            &mut k,
            head_plan.num_kv_heads,
            head_plan.key_head_dim,
            head_plan.key_head_dim,
            &k_norm,
            self.descriptor.metadata.rms_norm_epsilon,
        )?;
        apply_rope(
            q.as_mut_slice(),
            hidden_dims[0],
            head_plan.num_attention_heads,
            head_plan.query_head_dim,
            head_plan.rope_dim,
            self.descriptor.metadata.rope_theta,
        )?;
        apply_rope(
            k.as_mut_slice(),
            hidden_dims[0],
            head_plan.num_kv_heads,
            head_plan.key_head_dim,
            head_plan.rope_dim,
            self.descriptor.metadata.rope_theta,
        )?;

        let context = grouped_query_attention(&q, &k, &v, head_plan)?;
        let attention_out = reader.matmul_lhs_with_tensor_rows(
            &context,
            layer.required_tensor("attn_output.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let residual = hidden.add(&attention_out)?;

        let mlp_norm = reader.read_tensor(layer.required_tensor("post_attention_norm.weight")?)?;
        let mlp_input = residual.rms_norm(&mlp_norm, self.descriptor.metadata.rms_norm_epsilon)?;
        let gate = reader.matmul_lhs_with_tensor_rows(
            &mlp_input,
            layer.required_tensor("ffn_gate.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let up = reader.matmul_lhs_with_tensor_rows(
            &mlp_input,
            layer.required_tensor("ffn_up.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = reader.matmul_lhs_with_tensor_rows(
            &activated,
            layer.required_tensor("ffn_down.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;

        Ok(residual.add(&mlp_out)?)
    }

    pub fn forward_full_attention_layer_with_cache(
        &self,
        layer_index: usize,
        hidden: &Tensor,
        thread_count: usize,
        cache: &mut Qwen35FullAttentionCache,
    ) -> ModelResult<Tensor> {
        let layer = self.layers.get(layer_index).ok_or_else(|| {
            ModelError::Format(format!(
                "Qwen35 layer {layer_index} is outside inventory layer count {}",
                self.layers.len()
            ))
        })?;
        if layer.kind != Qwen35LayerKind::FullAttention {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} is {}; only full_attention layers are supported by this forward path",
                layer.kind
            )));
        }
        if layer.attention_layout != Some(Qwen35AttentionLayout::SplitQkv) {
            return Err(ModelError::Format(format!(
                "Qwen35 layer {layer_index} uses {:?}; only split_qkv attention is supported by this forward path",
                layer.attention_layout
            )));
        }

        let hidden_dims = hidden.shape().dims();
        if hidden_dims.len() != 2 || hidden_dims[1] != self.descriptor.metadata.hidden_size {
            return Err(ModelError::Format(format!(
                "Qwen35 hidden state shape mismatch: expected [seq_len, {}], got {hidden_dims:?}",
                self.descriptor.metadata.hidden_size
            )));
        }

        let mut reader = Qwen35TensorReader::open(&self.model_path)?;
        let threads = ThreadPoolConfig::new(thread_count.max(1));
        let epsilon = self.descriptor.metadata.rms_norm_epsilon;
        let attention_norm = reader.read_tensor(layer.required_tensor("attn_norm.weight")?)?;
        let attention_input = hidden.rms_norm(&attention_norm, epsilon)?;
        let mut q = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_q.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let mut k = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_k.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let v = reader.matmul_lhs_with_tensor_rows(
            &attention_input,
            layer.required_tensor("attn_v.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let head_plan = Qwen35AttentionHeadPlan::from_qkv_and_output_tensor(
            &q,
            &k,
            &v,
            layer.required_tensor("attn_output.weight")?,
            self.descriptor.metadata.num_attention_heads,
            self.descriptor.metadata.num_kv_heads,
            Qwen35AttentionMetadata {
                key_length: self.plan.attention_key_length,
                value_length: self.plan.attention_value_length,
                rope_dim: self.plan.rope_dimension_count,
            },
        )?;
        cache.validate_plan(head_plan)?;

        let q_norm = reader.read_tensor(layer.required_tensor("attn_q_norm.weight")?)?;
        let k_norm = reader.read_tensor(layer.required_tensor("attn_k_norm.weight")?)?;
        apply_head_rms_norm(
            &mut q,
            head_plan.num_attention_heads,
            head_plan.query_head_dim,
            head_plan.key_head_dim,
            &q_norm,
            epsilon,
        )?;
        apply_head_rms_norm(
            &mut k,
            head_plan.num_kv_heads,
            head_plan.key_head_dim,
            head_plan.key_head_dim,
            &k_norm,
            epsilon,
        )?;
        let position_offset = cache.len();
        apply_rope_with_offset(
            q.as_mut_slice(),
            hidden_dims[0],
            head_plan.num_attention_heads,
            head_plan.query_head_dim,
            head_plan.rope_dim,
            self.descriptor.metadata.rope_theta,
            position_offset,
        )?;
        apply_rope_with_offset(
            k.as_mut_slice(),
            hidden_dims[0],
            head_plan.num_kv_heads,
            head_plan.key_head_dim,
            head_plan.rope_dim,
            self.descriptor.metadata.rope_theta,
            position_offset,
        )?;

        let source_start = cache.append(&k, &v, head_plan)?;
        let context = grouped_query_attention_with_cache(&q, cache, head_plan, source_start)?;
        let attention_out = reader.matmul_lhs_with_tensor_rows(
            &context,
            layer.required_tensor("attn_output.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let residual = hidden.add(&attention_out)?;

        let mlp_norm = reader.read_tensor(layer.required_tensor("post_attention_norm.weight")?)?;
        let mlp_input = residual.rms_norm(&mlp_norm, epsilon)?;
        let gate = reader.matmul_lhs_with_tensor_rows(
            &mlp_input,
            layer.required_tensor("ffn_gate.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let up = reader.matmul_lhs_with_tensor_rows(
            &mlp_input,
            layer.required_tensor("ffn_up.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;
        let activated = silu_mul(&gate, &up)?;
        let mlp_out = reader.matmul_lhs_with_tensor_rows(
            &activated,
            layer.required_tensor("ffn_down.weight")?,
            threads,
            QWEN35_LINEAR_MATMUL_CHUNK_ROWS,
        )?;

        Ok(residual.add(&mlp_out)?)
    }

    pub fn tensor_count(&self) -> usize {
        2 + usize::from(self.output.is_some())
            + self
                .layers
                .iter()
                .map(Qwen35LayerInventory::tensor_count)
                .sum::<usize>()
    }

    pub fn file_backed_payload_bytes(&self) -> u128 {
        u128::from(self.token_embedding.byte_len)
            + u128::from(self.output_norm.byte_len)
            + self
                .output
                .as_ref()
                .map(|tensor| u128::from(tensor.byte_len))
                .unwrap_or(0)
            + self
                .layers
                .iter()
                .map(Qwen35LayerInventory::file_backed_payload_bytes)
                .sum::<u128>()
    }

    pub fn summary(&self) -> String {
        format!(
            "Qwen35 inventory: file_backed_tensors={}, resident_bytes={}, referenced_payload_bytes={}",
            self.tensor_count(),
            self.resident_bytes(),
            self.file_backed_payload_bytes()
        )
    }

    fn output_tensor_ref(&self) -> &Qwen35TensorRef {
        self.output.as_ref().unwrap_or(&self.token_embedding)
    }
}

impl Qwen35LayerInventory {
    pub fn tensor_count(&self) -> usize {
        self.attention.len() + self.mlp.len() + self.ssm.len() + self.nextn.len()
    }

    pub fn file_backed_payload_bytes(&self) -> u128 {
        [&self.attention, &self.mlp, &self.ssm, &self.nextn]
            .into_iter()
            .flatten()
            .map(|tensor| u128::from(tensor.byte_len))
            .sum()
    }

    fn required_tensor(&self, suffix: &str) -> ModelResult<&Qwen35TensorRef> {
        let expected = format!("blk.{}.{suffix}", self.index);
        [&self.attention, &self.mlp, &self.ssm, &self.nextn]
            .into_iter()
            .flatten()
            .find(|tensor| tensor.name == expected)
            .ok_or_else(|| ModelError::Format(format!("missing Qwen35 layer tensor: {expected}")))
    }
}

impl Qwen35LinearAttentionCache {
    pub fn new(plan: Qwen35LinearAttentionShapePlan) -> ModelResult<Self> {
        plan.validate_recurrent_state()?;
        let conv_state_len = plan
            .conv_kernel
            .saturating_sub(1)
            .checked_mul(plan.conv_width)
            .ok_or_else(|| {
                ModelError::Format("Qwen35 convolution cache size overflow".to_owned())
            })?;
        let ssm_state_len = plan
            .time_step_rank
            .checked_mul(plan.state_size)
            .and_then(|value| value.checked_mul(plan.value_head_dim))
            .ok_or_else(|| ModelError::Format("Qwen35 SSM cache size overflow".to_owned()))?;

        Ok(Self {
            plan,
            conv_state: vec![0.0; conv_state_len],
            ssm_state: vec![0.0; ssm_state_len],
        })
    }

    pub fn plan(&self) -> Qwen35LinearAttentionShapePlan {
        self.plan
    }

    pub fn conv_state(&self) -> &[f32] {
        &self.conv_state
    }

    pub fn ssm_state(&self) -> &[f32] {
        &self.ssm_state
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.conv_state.len() + self.ssm_state.len()) * std::mem::size_of::<f32>()
    }

    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }
}

impl Qwen35FullAttentionCache {
    fn new(capacity: usize, plan: Qwen35AttentionHeadPlan) -> ModelResult<Self> {
        let key_values = capacity
            .checked_mul(plan.num_kv_heads)
            .and_then(|value| value.checked_mul(plan.key_head_dim))
            .ok_or_else(|| ModelError::Format("Qwen35 KV cache key size overflow".to_owned()))?;
        let value_values = capacity
            .checked_mul(plan.num_kv_heads)
            .and_then(|value| value.checked_mul(plan.value_head_dim))
            .ok_or_else(|| ModelError::Format("Qwen35 KV cache value size overflow".to_owned()))?;

        Ok(Self {
            capacity,
            len: 0,
            num_kv_heads: plan.num_kv_heads,
            key_head_dim: plan.key_head_dim,
            value_head_dim: plan.value_head_dim,
            k_state: vec![0.0; key_values],
            v_state: vec![0.0; value_values],
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn key_head_dim(&self) -> usize {
        self.key_head_dim
    }

    pub fn value_head_dim(&self) -> usize {
        self.value_head_dim
    }

    pub fn k_state(&self) -> &[f32] {
        &self.k_state
    }

    pub fn v_state(&self) -> &[f32] {
        &self.v_state
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.k_state.len() + self.v_state.len()) * std::mem::size_of::<f32>()
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.k_state.fill(0.0);
        self.v_state.fill(0.0);
    }

    fn validate_plan(&self, plan: Qwen35AttentionHeadPlan) -> ModelResult<()> {
        if self.num_kv_heads != plan.num_kv_heads
            || self.key_head_dim != plan.key_head_dim
            || self.value_head_dim != plan.value_head_dim
        {
            return Err(ModelError::Format(format!(
                "Qwen35 full-attention cache shape mismatch: cache kv_heads={} key_dim={} value_dim={}, plan kv_heads={} key_dim={} value_dim={}",
                self.num_kv_heads,
                self.key_head_dim,
                self.value_head_dim,
                plan.num_kv_heads,
                plan.key_head_dim,
                plan.value_head_dim
            )));
        }

        Ok(())
    }

    fn append(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        plan: Qwen35AttentionHeadPlan,
    ) -> ModelResult<usize> {
        self.validate_plan(plan)?;
        let k_dims = k.shape().dims();
        let v_dims = v.shape().dims();
        let expected_k_width = plan.num_kv_heads * plan.key_head_dim;
        let expected_v_width = plan.num_kv_heads * plan.value_head_dim;
        if k_dims.len() != 2 || k_dims[1] != expected_k_width {
            return Err(ModelError::Format(format!(
                "Qwen35 cached attention k shape mismatch: expected [seq_len, {expected_k_width}], got {k_dims:?}"
            )));
        }
        if v_dims != [k_dims[0], expected_v_width] {
            return Err(ModelError::Format(format!(
                "Qwen35 cached attention v shape mismatch: expected [{}, {expected_v_width}], got {v_dims:?}",
                k_dims[0]
            )));
        }

        let start = self.len;
        let end = start.checked_add(k_dims[0]).ok_or_else(|| {
            ModelError::Format("Qwen35 full-attention cache length overflow".to_owned())
        })?;
        if end > self.capacity {
            return Err(ModelError::Format(format!(
                "Qwen35 full-attention cache capacity exceeded: requested end {end}, capacity {}",
                self.capacity
            )));
        }

        let key_row = expected_k_width;
        let value_row = expected_v_width;
        for token in 0..k_dims[0] {
            let cache_token = start + token;
            let key_target = cache_token * key_row;
            let key_source = token * key_row;
            self.k_state[key_target..key_target + key_row]
                .copy_from_slice(&k.as_slice()[key_source..key_source + key_row]);

            let value_target = cache_token * value_row;
            let value_source = token * value_row;
            self.v_state[value_target..value_target + value_row]
                .copy_from_slice(&v.as_slice()[value_source..value_source + value_row]);
        }
        self.len = end;
        Ok(start)
    }

    fn k_value(&self, position: usize, head: usize, dim: usize) -> f32 {
        self.k_state[(position * self.num_kv_heads + head) * self.key_head_dim + dim]
    }

    fn v_value(&self, position: usize, head: usize, dim: usize) -> f32 {
        self.v_state[(position * self.num_kv_heads + head) * self.value_head_dim + dim]
    }
}

impl Qwen35RecurrentCache {
    pub fn linear_attention_cache(
        &self,
        layer_index: usize,
    ) -> ModelResult<&Qwen35LinearAttentionCache> {
        self.linear_attention
            .get(layer_index)
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 cache layer {layer_index} is outside cache layer count {}",
                    self.linear_attention.len()
                ))
            })?
            .as_ref()
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 layer {layer_index} does not have a linear-attention cache"
                ))
            })
    }

    pub fn linear_attention_cache_mut(
        &mut self,
        layer_index: usize,
    ) -> ModelResult<&mut Qwen35LinearAttentionCache> {
        let layer_count = self.linear_attention.len();
        self.linear_attention
            .get_mut(layer_index)
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 cache layer {layer_index} is outside cache layer count {layer_count}"
                ))
            })?
            .as_mut()
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 layer {layer_index} does not have a linear-attention cache"
                ))
            })
    }

    pub fn full_attention_cache(
        &self,
        layer_index: usize,
    ) -> ModelResult<&Qwen35FullAttentionCache> {
        self.full_attention
            .get(layer_index)
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 full-attention cache layer {layer_index} is outside cache layer count {}",
                    self.full_attention.len()
                ))
            })?
            .as_ref()
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 layer {layer_index} does not have a full-attention cache"
                ))
            })
    }

    pub fn full_attention_cache_mut(
        &mut self,
        layer_index: usize,
    ) -> ModelResult<&mut Qwen35FullAttentionCache> {
        let layer_count = self.full_attention.len();
        self.full_attention
            .get_mut(layer_index)
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 full-attention cache layer {layer_index} is outside cache layer count {layer_count}"
                ))
            })?
            .as_mut()
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "Qwen35 layer {layer_index} does not have a full-attention cache"
                ))
            })
    }

    pub fn allocated_bytes(&self) -> usize {
        let linear_attention = self
            .linear_attention
            .iter()
            .flatten()
            .map(Qwen35LinearAttentionCache::allocated_bytes)
            .sum::<usize>();
        let full_attention = self
            .full_attention
            .iter()
            .flatten()
            .map(Qwen35FullAttentionCache::allocated_bytes)
            .sum::<usize>();
        linear_attention + full_attention
    }

    pub fn reset(&mut self) {
        for cache in self.linear_attention.iter_mut().flatten() {
            cache.reset();
        }
        for cache in self.full_attention.iter_mut().flatten() {
            cache.reset();
        }
    }
}

impl Qwen35OutputRowCache {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn disk_read_bytes(&self) -> usize {
        self.disk_read_bytes
    }

    pub fn estimated_disk_read_bytes_for_row_count(&self, row_count: usize) -> usize {
        if self.rows.is_empty() {
            return 0;
        }

        self.disk_read_bytes
            .saturating_mul(row_count.min(self.rows.len()))
            / self.rows.len()
    }

    pub fn resident_bytes(&self) -> usize {
        self.rows
            .iter()
            .map(|row| std::mem::size_of_val(row.values.as_slice()))
            .sum()
    }

    pub fn top_logits_from_hidden(
        &self,
        hidden: &Tensor,
        top: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        self.top_logits_from_hidden_with_metrics(hidden, top, 0, 0, 0)
    }

    pub fn top_logits_from_hidden_for_token_ids(
        &self,
        hidden: &Tensor,
        token_ids: &[usize],
        top: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        self.top_logits_from_hidden_for_token_ids_with_metrics(hidden, token_ids, top, 0, 0, 0)
    }

    fn top_logits_from_hidden_with_read_metrics(
        &self,
        hidden: &Tensor,
        top: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        self.top_logits_from_hidden_with_metrics(
            hidden,
            top,
            self.disk_read_bytes,
            self.max_raw_row_bytes,
            self.max_decoded_row_bytes,
        )
    }

    fn top_logits_from_hidden_with_metrics(
        &self,
        hidden: &Tensor,
        top: usize,
        disk_read_bytes: usize,
        max_raw_chunk_bytes: usize,
        max_decoded_chunk_bytes: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        if top == 0 {
            return Err(ModelError::Format(
                "Qwen35 cached output logits requires top > 0".to_owned(),
            ));
        }
        if self.rows.is_empty() {
            return Err(ModelError::Format(
                "Qwen35 cached output logits requires at least one cached row".to_owned(),
            ));
        }

        let hidden_values = hidden_last_row(hidden, self.hidden_size)?;
        let mut top_logits = Vec::with_capacity(top.min(self.rows.len()));
        for row in &self.rows {
            push_top_logit(
                &mut top_logits,
                Qwen35TopLogit {
                    token_id: row.token_id,
                    logit: dot(&row.values, hidden_values),
                },
                top,
            );
        }
        top_logits.sort_by(compare_top_logits_desc);

        Ok(Qwen35ChunkedLogits {
            tensor_name: self.tensor_name.clone(),
            tensor_type: self.tensor_type,
            processed_rows: self.rows.len(),
            disk_read_bytes,
            max_raw_chunk_bytes,
            max_decoded_chunk_bytes,
            top_logits,
        })
    }

    fn top_logits_from_hidden_for_token_ids_with_metrics(
        &self,
        hidden: &Tensor,
        token_ids: &[usize],
        top: usize,
        disk_read_bytes: usize,
        max_raw_chunk_bytes: usize,
        max_decoded_chunk_bytes: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        if top == 0 {
            return Err(ModelError::Format(
                "Qwen35 cached output logits requires top > 0".to_owned(),
            ));
        }
        if token_ids.is_empty() {
            return Err(ModelError::Format(
                "Qwen35 cached output logits requires at least one token id".to_owned(),
            ));
        }

        let hidden_values = hidden_last_row(hidden, self.hidden_size)?;
        let mut requested_token_ids = token_ids.to_vec();
        requested_token_ids.sort_unstable();
        requested_token_ids.dedup();

        let mut top_logits = Vec::with_capacity(top.min(requested_token_ids.len()));
        for &token_id in &requested_token_ids {
            let row = self
                .rows
                .binary_search_by_key(&token_id, |row| row.token_id)
                .map(|index| &self.rows[index])
                .map_err(|_| {
                    ModelError::Format(format!(
                        "Qwen35 output row cache does not contain token id {token_id}"
                    ))
                })?;
            push_top_logit(
                &mut top_logits,
                Qwen35TopLogit {
                    token_id: row.token_id,
                    logit: dot(&row.values, hidden_values),
                },
                top,
            );
        }
        top_logits.sort_by(compare_top_logits_desc);

        Ok(Qwen35ChunkedLogits {
            tensor_name: self.tensor_name.clone(),
            tensor_type: self.tensor_type,
            processed_rows: requested_token_ids.len(),
            disk_read_bytes,
            max_raw_chunk_bytes,
            max_decoded_chunk_bytes,
            top_logits,
        })
    }
}

impl Qwen35OutputProjectionIndex {
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        tensor_name: String,
        tensor_type: GgmlType,
        vocab_size: usize,
        hidden_size: usize,
        processed_rows: usize,
        feature_dims: Vec<usize>,
        values: Vec<f32>,
        disk_read_bytes: usize,
        max_raw_chunk_bytes: usize,
        max_decoded_chunk_bytes: usize,
    ) -> ModelResult<Self> {
        let feature_spans = qwen35_point_feature_spans(&feature_dims)?;
        Self::from_parts_with_spans(
            tensor_name,
            tensor_type,
            vocab_size,
            hidden_size,
            processed_rows,
            feature_dims,
            feature_spans,
            values,
            disk_read_bytes,
            max_raw_chunk_bytes,
            max_decoded_chunk_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_with_spans(
        tensor_name: String,
        tensor_type: GgmlType,
        vocab_size: usize,
        hidden_size: usize,
        processed_rows: usize,
        feature_dims: Vec<usize>,
        feature_spans: Vec<Qwen35ProjectionFeatureSpan>,
        values: Vec<f32>,
        disk_read_bytes: usize,
        max_raw_chunk_bytes: usize,
        max_decoded_chunk_bytes: usize,
    ) -> ModelResult<Self> {
        let expected_values = Self::validate_parts(
            vocab_size,
            hidden_size,
            processed_rows,
            &feature_dims,
            &feature_spans,
        )?;
        if values.len() != expected_values {
            return Err(ModelError::Format(format!(
                "Qwen35 output projection index has {} values, expected {expected_values}",
                values.len()
            )));
        }

        Ok(Self {
            tensor_name,
            tensor_type,
            vocab_size,
            hidden_size,
            processed_rows,
            feature_dims,
            feature_spans,
            values,
            q8_values: None,
            disk_read_bytes,
            max_raw_chunk_bytes,
            max_decoded_chunk_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_q8_parts_with_spans(
        tensor_name: String,
        tensor_type: GgmlType,
        vocab_size: usize,
        hidden_size: usize,
        processed_rows: usize,
        feature_dims: Vec<usize>,
        feature_spans: Vec<Qwen35ProjectionFeatureSpan>,
        q8_values: Qwen35OutputProjectionIndexQ8Values,
        disk_read_bytes: usize,
        max_raw_chunk_bytes: usize,
        max_decoded_chunk_bytes: usize,
    ) -> ModelResult<Self> {
        let expected_values = Self::validate_parts(
            vocab_size,
            hidden_size,
            processed_rows,
            &feature_dims,
            &feature_spans,
        )?;
        if q8_values.values.len() != expected_values {
            return Err(ModelError::Format(format!(
                "Qwen35 Q8 output projection index has {} values, expected {expected_values}",
                q8_values.values.len()
            )));
        }
        if q8_values.scales.len() != processed_rows {
            return Err(ModelError::Format(format!(
                "Qwen35 Q8 output projection index has {} scales, expected {processed_rows}",
                q8_values.scales.len()
            )));
        }
        for scale in &q8_values.scales {
            if !scale.is_finite() || *scale < 0.0 {
                return Err(ModelError::Format(
                    "Qwen35 Q8 output projection index scales must be finite and non-negative"
                        .to_owned(),
                ));
            }
        }

        Ok(Self {
            tensor_name,
            tensor_type,
            vocab_size,
            hidden_size,
            processed_rows,
            feature_dims,
            feature_spans,
            values: Vec::new(),
            q8_values: Some(q8_values),
            disk_read_bytes,
            max_raw_chunk_bytes,
            max_decoded_chunk_bytes,
        })
    }

    fn validate_parts(
        vocab_size: usize,
        hidden_size: usize,
        processed_rows: usize,
        feature_dims: &[usize],
        feature_spans: &[Qwen35ProjectionFeatureSpan],
    ) -> ModelResult<usize> {
        if hidden_size == 0 {
            return Err(ModelError::Format(
                "Qwen35 output projection index hidden size must be greater than zero".to_owned(),
            ));
        }
        if processed_rows == 0 {
            return Err(ModelError::Format(
                "Qwen35 output projection index must contain at least one row".to_owned(),
            ));
        }
        if processed_rows > vocab_size {
            return Err(ModelError::Format(format!(
                "Qwen35 output projection index rows {processed_rows} exceed vocab size {vocab_size}"
            )));
        }
        if feature_dims.is_empty() {
            return Err(ModelError::Format(
                "Qwen35 output projection index must contain at least one feature".to_owned(),
            ));
        }
        if feature_dims.len() != feature_spans.len() {
            return Err(ModelError::Format(format!(
                "Qwen35 output projection index has {} feature dims but {} spans",
                feature_dims.len(),
                feature_spans.len()
            )));
        }
        for dim in feature_dims {
            if *dim >= hidden_size {
                return Err(ModelError::Format(format!(
                    "Qwen35 output projection index feature dim {dim} is outside hidden size {hidden_size}"
                )));
            }
        }
        for span in feature_spans {
            if span.start >= span.end {
                return Err(ModelError::Format(format!(
                    "Qwen35 output projection index feature span {}..{} is empty",
                    span.start, span.end
                )));
            }
            if span.end > hidden_size {
                return Err(ModelError::Format(format!(
                    "Qwen35 output projection index feature span {}..{} exceeds hidden size {hidden_size}",
                    span.start, span.end
                )));
            }
        }

        processed_rows
            .checked_mul(feature_spans.len())
            .ok_or_else(|| {
                ModelError::Format("Qwen35 output projection index value count overflow".to_owned())
            })
    }

    pub fn feature_count(&self) -> usize {
        self.feature_spans.len()
    }

    pub fn resident_bytes(&self) -> usize {
        let value_bytes = if let Some(q8_values) = &self.q8_values {
            std::mem::size_of_val(q8_values.values.as_slice())
                + std::mem::size_of_val(q8_values.scales.as_slice())
        } else {
            std::mem::size_of_val(self.values.as_slice())
        };
        std::mem::size_of_val(self.feature_dims.as_slice())
            + std::mem::size_of_val(self.feature_spans.as_slice())
            + value_bytes
    }

    pub fn value_quantization(&self) -> Qwen35ProjectionIndexValueQuantization {
        if self.q8_values.is_some() {
            Qwen35ProjectionIndexValueQuantization::Q8
        } else {
            Qwen35ProjectionIndexValueQuantization::F32
        }
    }

    pub fn top_logits_from_hidden(
        &self,
        hidden: &Tensor,
        top: usize,
    ) -> ModelResult<Qwen35ChunkedLogits> {
        if top == 0 {
            return Err(ModelError::Format(
                "Qwen35 output projection index top logits requires top > 0".to_owned(),
            ));
        }
        let hidden_values = hidden_last_row(hidden, self.hidden_size)?;
        let mut hidden_features = Vec::with_capacity(self.feature_spans.len());
        for span in &self.feature_spans {
            let value = if span.end == span.start + 1 {
                hidden_values[span.start]
            } else {
                hidden_values[span.start..span.end].iter().copied().sum()
            };
            hidden_features.push(value);
        }

        let feature_count = self.feature_spans.len();
        let mut top_logits = Vec::with_capacity(top.min(self.processed_rows));
        if let Some(q8_values) = &self.q8_values {
            for (token_id, row) in q8_values.values.chunks_exact(feature_count).enumerate() {
                push_top_logit(
                    &mut top_logits,
                    Qwen35TopLogit {
                        token_id,
                        logit: q8_values.scales[token_id]
                            * qwen35_dot_q8_projection_row(row, &hidden_features),
                    },
                    top,
                );
            }
        } else {
            for (token_id, row) in self.values.chunks_exact(feature_count).enumerate() {
                push_top_logit(
                    &mut top_logits,
                    Qwen35TopLogit {
                        token_id,
                        logit: dot(row, &hidden_features),
                    },
                    top,
                );
            }
        }
        top_logits.sort_by(compare_top_logits_desc);

        Ok(Qwen35ChunkedLogits {
            tensor_name: format!("{}.projection_index", self.tensor_name),
            tensor_type: self.tensor_type,
            processed_rows: self.processed_rows,
            disk_read_bytes: 0,
            max_raw_chunk_bytes: 0,
            max_decoded_chunk_bytes: 0,
            top_logits,
        })
    }
}

impl Qwen35TensorRef {
    fn from_tensor(tensor: &GgufTensorInfo) -> ModelResult<Self> {
        let shape = tensor
            .shape
            .iter()
            .map(|dim| {
                usize::try_from(*dim).map_err(|_| {
                    ModelError::Format("GGUF tensor dimension exceeds usize".to_owned())
                })
            })
            .collect::<ModelResult<Vec<_>>>()?;
        let byte_len = tensor.byte_len.ok_or_else(|| {
            ModelError::Format(format!(
                "GGUF tensor {} has unknown byte length and cannot be file-backed",
                tensor.name
            ))
        })?;

        Ok(Self {
            name: tensor.name.clone(),
            shape,
            tensor_type: tensor.tensor_type,
            absolute_offset: tensor.absolute_offset,
            byte_len,
        })
    }

    pub fn internal_shape(&self) -> Vec<usize> {
        self.shape.iter().rev().copied().collect()
    }

    fn internal_matrix_shape(&self) -> ModelResult<(usize, usize)> {
        let shape = self.internal_shape();
        if shape.len() != 2 {
            return Err(ModelError::Format(format!(
                "Qwen35 tensor {} must be rank 2, got internal shape {shape:?}",
                self.name
            )));
        }

        Ok((shape[0], shape[1]))
    }

    fn row_read_bytes(&self, row: usize) -> ModelResult<usize> {
        Ok(tensor_row_read_plan(self, row)?.read_len)
    }
}

struct Qwen35TensorReader {
    file: File,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Qwen35TensorRowReadPlan {
    relative_offset: usize,
    read_len: usize,
    decode_elements: usize,
    value_offset: usize,
}

#[derive(Debug, Clone)]
struct Qwen35TensorRows {
    tensor: Tensor,
    read_bytes: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct Qwen35FeatureScan {
    feature_dims: Vec<usize>,
    disk_read_bytes: usize,
    max_raw_chunk_bytes: usize,
    max_decoded_chunk_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Qwen35RawMatmulFormat {
    kind: Qwen35RawMatmulKind,
    block_size: usize,
    block_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen35RawMatmulKind {
    Q4_0,
    Q8_0,
    Q6K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Qwen35AttentionHeadPlan {
    num_attention_heads: usize,
    num_kv_heads: usize,
    query_head_dim: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    rope_dim: usize,
    gate_offset: Option<usize>,
    context_width: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Qwen35AttentionMetadata {
    key_length: Option<usize>,
    value_length: Option<usize>,
    rope_dim: Option<usize>,
}

impl Qwen35TensorReader {
    fn open(path: impl AsRef<Path>) -> ModelResult<Self> {
        Ok(Self {
            file: File::open(path)?,
        })
    }

    fn read_tensor(&mut self, tensor: &Qwen35TensorRef) -> ModelResult<Tensor> {
        let shape = tensor.internal_shape();
        let element_count = checked_element_count(&shape)?;
        let bytes = self.read_bytes(tensor)?;
        let values = match tensor.tensor_type {
            GgmlType::F32 => read_f32_values(&bytes, element_count, &tensor.name)?,
            GgmlType::F16 => read_f16_values(&bytes, element_count, &tensor.name)?,
            GgmlType::Q4_0 => read_q4_0_values(&bytes, element_count, &tensor.name)?,
            GgmlType::Q8_0 => read_q8_0_values(&bytes, element_count, &tensor.name)?,
            GgmlType::Q6K => read_q6_k_values(&bytes, element_count, &tensor.name)?,
            GgmlType::Other(value) => {
                return Err(ModelError::Format(format!(
                    "Qwen35 tensor {} uses unsupported GGML_TYPE_{value}",
                    tensor.name
                )));
            }
        };

        Ok(Tensor::from_vec(Shape::new(shape)?, values)?)
    }

    fn read_tensor_row(&mut self, tensor: &Qwen35TensorRef, row: usize) -> ModelResult<Vec<f32>> {
        let (_, cols) = tensor.internal_matrix_shape()?;
        let plan = tensor_row_read_plan(tensor, row)?;
        let bytes = self.read_relative_bytes(tensor, plan.relative_offset, plan.read_len)?;
        let values = match tensor.tensor_type {
            GgmlType::F32 => read_f32_values(&bytes, plan.decode_elements, &tensor.name)?,
            GgmlType::F16 => read_f16_values(&bytes, plan.decode_elements, &tensor.name)?,
            GgmlType::Q4_0 => read_q4_0_values(&bytes, plan.decode_elements, &tensor.name)?,
            GgmlType::Q8_0 => read_q8_0_values(&bytes, plan.decode_elements, &tensor.name)?,
            GgmlType::Q6K => read_q6_k_values(&bytes, plan.decode_elements, &tensor.name)?,
            GgmlType::Other(value) => {
                return Err(ModelError::Format(format!(
                    "Qwen35 tensor {} uses unsupported GGML_TYPE_{value}",
                    tensor.name
                )));
            }
        };
        let end = plan.value_offset.checked_add(cols).ok_or_else(|| {
            ModelError::Format("Qwen35 tensor row value range overflow".to_owned())
        })?;
        Ok(values[plan.value_offset..end].to_vec())
    }

    fn read_tensor_rows(
        &mut self,
        tensor: &Qwen35TensorRef,
        row_start: usize,
        row_count: usize,
    ) -> ModelResult<Qwen35TensorRows> {
        let (rows, cols) = tensor.internal_matrix_shape()?;
        if row_count == 0 {
            return Err(ModelError::Format(
                "Qwen35 tensor row range must include at least one row".to_owned(),
            ));
        }
        let row_end = row_start
            .checked_add(row_count)
            .ok_or_else(|| ModelError::Format("Qwen35 tensor row range overflow".to_owned()))?;
        if row_end > rows {
            return Err(ModelError::Format(format!(
                "Qwen35 tensor {} row range {row_start}..{row_end} exceeds row count {rows}",
                tensor.name
            )));
        }

        if let Some(plan) = contiguous_tensor_rows_read_plan(tensor, row_start, row_count)? {
            let bytes = self.read_relative_bytes(tensor, plan.relative_offset, plan.read_len)?;
            let values = decode_tensor_values(
                tensor.tensor_type,
                &tensor.name,
                &bytes,
                plan.decode_elements,
            )?;
            return Ok(Qwen35TensorRows {
                tensor: Tensor::from_vec(Shape::new([row_count, cols])?, values)?,
                read_bytes: plan.read_len,
            });
        }

        let mut values = Vec::with_capacity(row_count * cols);
        let mut read_bytes = 0usize;
        for row in row_start..row_end {
            let row_plan = tensor_row_read_plan(tensor, row)?;
            read_bytes = read_bytes.checked_add(row_plan.read_len).ok_or_else(|| {
                ModelError::Format("Qwen35 tensor row read byte overflow".to_owned())
            })?;
            values.extend(self.read_tensor_row(tensor, row)?);
        }

        Ok(Qwen35TensorRows {
            tensor: Tensor::from_vec(Shape::new([row_count, cols])?, values)?,
            read_bytes,
        })
    }

    fn scan_top_output_projection_feature_dims(
        &mut self,
        tensor: &Qwen35TensorRef,
        feature_count: usize,
        rows_to_process: usize,
        chunk_rows: usize,
    ) -> ModelResult<Qwen35FeatureScan> {
        if feature_count == 0 {
            return Err(ModelError::Format(
                "Qwen35 projection index feature count must be greater than zero".to_owned(),
            ));
        }
        if chunk_rows == 0 {
            return Err(ModelError::Format(
                "Qwen35 projection index feature scan chunk_rows must be greater than zero"
                    .to_owned(),
            ));
        }

        let (rows, hidden_size) = tensor.internal_matrix_shape()?;
        let rows_to_process = rows_to_process.min(rows);
        if rows_to_process == 0 {
            return Err(ModelError::Format(
                "Qwen35 projection index feature scan must process at least one row".to_owned(),
            ));
        }

        let mut column_energy = vec![0.0f64; hidden_size];
        let mut disk_read_bytes = 0usize;
        let mut max_raw_chunk_bytes = 0usize;
        let mut max_decoded_chunk_bytes = 0usize;
        let mut row_start = 0usize;
        while row_start < rows_to_process {
            let row_count = chunk_rows.min(rows_to_process - row_start);
            let rows = self.read_tensor_rows(tensor, row_start, row_count)?;
            disk_read_bytes = checked_add_model_usize(
                disk_read_bytes,
                rows.read_bytes,
                "Qwen35 projection index feature scan read byte overflow",
            )?;
            max_raw_chunk_bytes = max_raw_chunk_bytes.max(rows.read_bytes);
            max_decoded_chunk_bytes =
                max_decoded_chunk_bytes.max(std::mem::size_of_val(rows.tensor.as_slice()));

            for row in rows.tensor.as_slice().chunks_exact(hidden_size) {
                for (dim, value) in row.iter().copied().enumerate() {
                    let value = f64::from(value);
                    column_energy[dim] += value * value;
                }
            }

            row_start += row_count;
        }

        let mut ranked = column_energy
            .into_iter()
            .enumerate()
            .collect::<Vec<(usize, f64)>>();
        ranked.sort_by(|(left_dim, left_energy), (right_dim, right_energy)| {
            right_energy
                .total_cmp(left_energy)
                .then_with(|| left_dim.cmp(right_dim))
        });
        ranked.truncate(feature_count.min(hidden_size));
        let mut feature_dims = ranked.into_iter().map(|(dim, _)| dim).collect::<Vec<_>>();
        feature_dims.sort_unstable();

        Ok(Qwen35FeatureScan {
            feature_dims,
            disk_read_bytes,
            max_raw_chunk_bytes,
            max_decoded_chunk_bytes,
        })
    }

    fn matmul_lhs_with_tensor_rows(
        &mut self,
        lhs: &Tensor,
        tensor: &Qwen35TensorRef,
        threads: ThreadPoolConfig,
        chunk_rows: usize,
    ) -> ModelResult<Tensor> {
        if chunk_rows == 0 {
            return Err(ModelError::Format(
                "Qwen35 chunked linear matmul requires chunk_rows > 0".to_owned(),
            ));
        }

        let (output_width, input_width) = tensor.internal_matrix_shape()?;
        let lhs_dims = lhs.shape().dims();
        if lhs_dims.len() != 2 || lhs_dims[1] != input_width {
            return Err(ModelError::Format(format!(
                "Qwen35 linear matmul input shape mismatch for {}: expected [seq_len, {input_width}], got {lhs_dims:?}",
                tensor.name
            )));
        }

        let seq_len = lhs_dims[0];
        if let Some(format) = raw_matmul_format(tensor, input_width) {
            return self.matmul_lhs_with_raw_tensor_rows(lhs, tensor, format, threads, chunk_rows);
        }

        let mut output = vec![0.0; seq_len * output_width];
        let mut row_start = 0usize;
        while row_start < output_width {
            let row_count = chunk_rows.min(output_width - row_start);
            let rows = self.read_tensor_rows(tensor, row_start, row_count)?;
            let rhs = transpose_2d(&rows.tensor, &tensor.name)?;
            let chunk = lhs.matmul_with_threads(&rhs, threads)?;
            let chunk_dims = chunk.shape().dims();
            if chunk_dims != [seq_len, row_count] {
                return Err(ModelError::Format(format!(
                    "Qwen35 chunked linear matmul output mismatch for {}: expected [{seq_len}, {row_count}], got {chunk_dims:?}",
                    tensor.name
                )));
            }

            for token in 0..seq_len {
                let target = token * output_width + row_start;
                let source = token * row_count;
                output[target..target + row_count]
                    .copy_from_slice(&chunk.as_slice()[source..source + row_count]);
            }

            row_start += row_count;
        }

        Ok(Tensor::from_vec(
            Shape::new([seq_len, output_width])?,
            output,
        )?)
    }

    fn matmul_lhs_with_raw_tensor_rows(
        &mut self,
        lhs: &Tensor,
        tensor: &Qwen35TensorRef,
        format: Qwen35RawMatmulFormat,
        threads: ThreadPoolConfig,
        chunk_rows: usize,
    ) -> ModelResult<Tensor> {
        let (output_width, input_width) = tensor.internal_matrix_shape()?;
        let lhs_dims = lhs.shape().dims();
        let seq_len = lhs_dims[0];
        let lhs_transposed = transpose_2d(lhs, "Qwen35 chunked linear lhs")?;
        let rhs = lhs_transposed.as_slice();
        let mut output = vec![0.0; seq_len * output_width];

        let rows_per_chunk = chunk_rows.max(1);
        let mut row_start = 0usize;
        while row_start < output_width {
            let row_count = rows_per_chunk.min(output_width - row_start);
            let plan = raw_tensor_rows_read_plan(tensor, row_start, row_count, format)?;
            let bytes = self.read_relative_bytes(tensor, plan.relative_offset, plan.read_len)?;
            let mut chunk_out = vec![0.0; row_count * seq_len];
            let dims = MatmulGgufF32Dims {
                rows: row_count,
                inner: input_width,
                cols: seq_len,
            };
            match format.kind {
                Qwen35RawMatmulKind::Q4_0 => {
                    matmul_gguf_q4_0_f32_parallel(&bytes, rhs, &mut chunk_out, dims, threads)?;
                }
                Qwen35RawMatmulKind::Q8_0 => {
                    matmul_gguf_q8_0_f32_parallel(&bytes, rhs, &mut chunk_out, dims, threads)?;
                }
                Qwen35RawMatmulKind::Q6K => {
                    matmul_q6_k_f32_parallel(
                        &bytes,
                        rhs,
                        &mut chunk_out,
                        MatmulQ6KF32Dims {
                            rows: dims.rows,
                            inner: dims.inner,
                            cols: dims.cols,
                        },
                        threads,
                    )?;
                }
            }

            for token in 0..seq_len {
                let target = token * output_width + row_start;
                for row in 0..row_count {
                    output[target + row] = chunk_out[row * seq_len + token];
                }
            }

            row_start += row_count;
        }

        Ok(Tensor::from_vec(
            Shape::new([seq_len, output_width])?,
            output,
        )?)
    }

    fn read_bytes(&mut self, tensor: &Qwen35TensorRef) -> ModelResult<Vec<u8>> {
        let len = usize::try_from(tensor.byte_len).map_err(|_| {
            ModelError::Format("Qwen35 tensor byte length exceeds usize".to_owned())
        })?;
        let mut bytes = vec![0u8; len];
        self.file.seek(SeekFrom::Start(tensor.absolute_offset))?;
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn read_relative_bytes(
        &mut self,
        tensor: &Qwen35TensorRef,
        relative_offset: usize,
        len: usize,
    ) -> ModelResult<Vec<u8>> {
        let byte_len = usize::try_from(tensor.byte_len).map_err(|_| {
            ModelError::Format("Qwen35 tensor byte length exceeds usize".to_owned())
        })?;
        let relative_end = relative_offset
            .checked_add(len)
            .ok_or_else(|| ModelError::Format("Qwen35 tensor byte range overflow".to_owned()))?;
        if relative_end > byte_len {
            return Err(ModelError::Format(format!(
                "Qwen35 tensor {} byte range {relative_offset}..{relative_end} exceeds tensor byte length {byte_len}",
                tensor.name
            )));
        }

        let mut bytes = vec![0u8; len];
        let absolute_offset = tensor
            .absolute_offset
            .checked_add(u64::try_from(relative_offset).map_err(|_| {
                ModelError::Format("Qwen35 tensor relative byte offset exceeds u64".to_owned())
            })?)
            .ok_or_else(|| {
                ModelError::Format("Qwen35 tensor absolute byte offset overflow".to_owned())
            })?;
        self.file.seek(SeekFrom::Start(absolute_offset))?;
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

impl Qwen35LinearAttentionShapePlan {
    fn from_plan(plan: &Qwen35Plan) -> ModelResult<Self> {
        let conv_kernel = required_plan_metadata(plan.ssm_conv_kernel, "qwen35.ssm.conv_kernel")?;
        let state_size = required_plan_metadata(plan.ssm_state_size, "qwen35.ssm.state_size")?;
        let group_count = required_plan_metadata(plan.ssm_group_count, "qwen35.ssm.group_count")?;
        let time_step_rank =
            required_plan_metadata(plan.ssm_time_step_rank, "qwen35.ssm.time_step_rank")?;
        let inner_size = required_plan_metadata(plan.ssm_inner_size, "qwen35.ssm.inner_size")?;
        if conv_kernel == 0
            || state_size == 0
            || group_count == 0
            || time_step_rank == 0
            || inner_size == 0
        {
            return Err(ModelError::Format(
                "Qwen35 SSM metadata values must be greater than zero".to_owned(),
            ));
        }
        if !inner_size.is_multiple_of(time_step_rank) {
            return Err(ModelError::Format(format!(
                "Qwen35 ssm.inner_size {inner_size} must be divisible by ssm.time_step_rank {time_step_rank}"
            )));
        }

        let key_width = state_size.checked_mul(group_count).ok_or_else(|| {
            ModelError::Format("Qwen35 linear-attention key width overflow".to_owned())
        })?;
        let qk_width = key_width.checked_mul(2).ok_or_else(|| {
            ModelError::Format("Qwen35 linear-attention q/k width overflow".to_owned())
        })?;
        let conv_width = qk_width.checked_add(inner_size).ok_or_else(|| {
            ModelError::Format("Qwen35 linear-attention conv width overflow".to_owned())
        })?;

        Ok(Self {
            conv_kernel,
            state_size,
            group_count,
            time_step_rank,
            inner_size,
            key_width,
            value_head_dim: inner_size / time_step_rank,
            value_width: inner_size,
            conv_width,
        })
    }

    fn validate_layer(&self, layer: &Qwen35LayerInventory, hidden_size: usize) -> ModelResult<()> {
        validate_tensor_shape(
            layer.required_tensor("attn_qkv.weight")?,
            &[hidden_size, self.conv_width],
        )?;
        validate_tensor_shape(
            layer.required_tensor("attn_gate.weight")?,
            &[hidden_size, self.value_width],
        )?;
        validate_tensor_shape(
            layer.required_tensor("ssm_conv1d.weight")?,
            &[self.conv_kernel, self.conv_width],
        )?;
        validate_tensor_shape(
            layer.required_tensor("ssm_alpha.weight")?,
            &[hidden_size, self.time_step_rank],
        )?;
        validate_tensor_shape(
            layer.required_tensor("ssm_beta.weight")?,
            &[hidden_size, self.time_step_rank],
        )?;
        validate_tensor_shape(layer.required_tensor("ssm_a")?, &[self.time_step_rank])?;
        validate_tensor_shape(
            layer.required_tensor("ssm_dt.bias")?,
            &[self.time_step_rank],
        )?;
        validate_tensor_shape(
            layer.required_tensor("ssm_norm.weight")?,
            &[self.value_head_dim],
        )?;
        validate_tensor_shape(
            layer.required_tensor("ssm_out.weight")?,
            &[self.value_width, hidden_size],
        )?;
        Ok(())
    }

    fn validate_recurrent_state(&self) -> ModelResult<()> {
        self.time_step_rank
            .checked_mul(self.state_size)
            .and_then(|value| value.checked_mul(self.value_head_dim))
            .ok_or_else(|| ModelError::Format("Qwen35 recurrent state size overflow".to_owned()))?;
        Ok(())
    }

    pub fn recurrent_cache_bytes(&self) -> ModelResult<usize> {
        let conv_values = self
            .conv_kernel
            .saturating_sub(1)
            .checked_mul(self.conv_width)
            .ok_or_else(|| {
                ModelError::Format("Qwen35 convolution cache size overflow".to_owned())
            })?;
        let ssm_values = self
            .time_step_rank
            .checked_mul(self.state_size)
            .and_then(|value| value.checked_mul(self.value_head_dim))
            .ok_or_else(|| ModelError::Format("Qwen35 SSM cache size overflow".to_owned()))?;
        conv_values
            .checked_add(ssm_values)
            .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| ModelError::Format("Qwen35 recurrent cache byte overflow".to_owned()))
    }
}

impl Qwen35AttentionHeadPlan {
    fn from_widths(
        q_width: usize,
        k_width: usize,
        v_width: usize,
        w_o_input_width: usize,
        num_attention_heads: usize,
        num_kv_heads: usize,
        metadata: Qwen35AttentionMetadata,
    ) -> ModelResult<Self> {
        if num_attention_heads == 0 || num_kv_heads == 0 {
            return Err(ModelError::Format(
                "Qwen35 attention head counts must be greater than zero".to_owned(),
            ));
        }
        if !num_attention_heads.is_multiple_of(num_kv_heads) {
            return Err(ModelError::Format(format!(
                "Qwen35 attention heads ({num_attention_heads}) must be divisible by kv heads ({num_kv_heads})"
            )));
        }
        if !q_width.is_multiple_of(num_attention_heads) {
            return Err(ModelError::Format(format!(
                "Qwen35 q width {q_width} is not divisible by attention heads {num_attention_heads}"
            )));
        }
        if !k_width.is_multiple_of(num_kv_heads) || !v_width.is_multiple_of(num_kv_heads) {
            return Err(ModelError::Format(format!(
                "Qwen35 k/v widths must be divisible by kv heads {num_kv_heads}: k_width={k_width}, v_width={v_width}"
            )));
        }

        let query_head_dim = q_width / num_attention_heads;
        let k_head_dim = k_width / num_kv_heads;
        let v_head_dim = v_width / num_kv_heads;
        if let Some(expected) = metadata.key_length {
            if k_head_dim != expected {
                return Err(ModelError::Format(format!(
                    "Qwen35 attention key head dim {k_head_dim} does not match metadata key_length {expected}"
                )));
            }
        }
        if let Some(expected) = metadata.value_length {
            if v_head_dim != expected {
                return Err(ModelError::Format(format!(
                    "Qwen35 attention value head dim {v_head_dim} does not match metadata value_length {expected}"
                )));
            }
        }
        if query_head_dim < k_head_dim {
            return Err(ModelError::Format(format!(
                "Qwen35 query head dim {query_head_dim} is smaller than key head dim {k_head_dim}"
            )));
        }
        let gate_offset = if query_head_dim == k_head_dim {
            None
        } else if query_head_dim == k_head_dim + v_head_dim {
            Some(k_head_dim)
        } else {
            return Err(ModelError::Format(format!(
                "Qwen35 split attention head dims are unsupported: query={query_head_dim}, key={k_head_dim}, value={v_head_dim}; expected query==key or query==key+value for the q/gate layout"
            )));
        };

        let rope_dim = metadata.rope_dim.unwrap_or(k_head_dim);
        if rope_dim == 0 || rope_dim > k_head_dim {
            return Err(ModelError::Format(format!(
                "Qwen35 RoPE dimension {rope_dim} must be in 1..={k_head_dim}"
            )));
        }
        if !rope_dim.is_multiple_of(2) {
            return Err(ModelError::Format(format!(
                "Qwen35 RoPE dimension {rope_dim} must be even"
            )));
        }
        let context_width = num_attention_heads.checked_mul(v_head_dim).ok_or_else(|| {
            ModelError::Format("Qwen35 attention context width overflow".to_owned())
        })?;
        if w_o_input_width != context_width {
            return Err(ModelError::Format(format!(
                "Qwen35 attention output input width mismatch: context width {context_width}, attn_output input width {w_o_input_width}",
            )));
        }

        Ok(Self {
            num_attention_heads,
            num_kv_heads,
            query_head_dim,
            key_head_dim: k_head_dim,
            value_head_dim: v_head_dim,
            rope_dim,
            gate_offset,
            context_width,
        })
    }

    #[cfg(test)]
    fn from_qkv(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        w_o: &Tensor,
        num_attention_heads: usize,
        num_kv_heads: usize,
        metadata: Qwen35AttentionMetadata,
    ) -> ModelResult<Self> {
        if num_attention_heads == 0 || num_kv_heads == 0 {
            return Err(ModelError::Format(
                "Qwen35 attention head counts must be greater than zero".to_owned(),
            ));
        }
        if !num_attention_heads.is_multiple_of(num_kv_heads) {
            return Err(ModelError::Format(format!(
                "Qwen35 attention heads ({num_attention_heads}) must be divisible by kv heads ({num_kv_heads})"
            )));
        }

        let q_dims = q.shape().dims();
        let k_dims = k.shape().dims();
        let v_dims = v.shape().dims();
        let w_o_dims = w_o.shape().dims();
        if q_dims.len() != 2 || k_dims.len() != 2 || v_dims.len() != 2 || w_o_dims.len() != 2 {
            return Err(ModelError::Format(format!(
                "Qwen35 attention tensors must be rank 2, got q={q_dims:?}, k={k_dims:?}, v={v_dims:?}, w_o={w_o_dims:?}"
            )));
        }
        if q_dims[0] != k_dims[0] || q_dims[0] != v_dims[0] {
            return Err(ModelError::Format(format!(
                "Qwen35 q/k/v sequence length mismatch: q={q_dims:?}, k={k_dims:?}, v={v_dims:?}"
            )));
        }
        Self::from_widths(
            q_dims[1],
            k_dims[1],
            v_dims[1],
            w_o_dims[0],
            num_attention_heads,
            num_kv_heads,
            metadata,
        )
    }

    fn from_qkv_and_output_tensor(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        w_o: &Qwen35TensorRef,
        num_attention_heads: usize,
        num_kv_heads: usize,
        metadata: Qwen35AttentionMetadata,
    ) -> ModelResult<Self> {
        let q_dims = q.shape().dims();
        let k_dims = k.shape().dims();
        let v_dims = v.shape().dims();
        if q_dims.len() != 2 || k_dims.len() != 2 || v_dims.len() != 2 {
            return Err(ModelError::Format(format!(
                "Qwen35 attention tensors must be rank 2, got q={q_dims:?}, k={k_dims:?}, v={v_dims:?}"
            )));
        }
        if q_dims[0] != k_dims[0] || q_dims[0] != v_dims[0] {
            return Err(ModelError::Format(format!(
                "Qwen35 q/k/v sequence length mismatch: q={q_dims:?}, k={k_dims:?}, v={v_dims:?}"
            )));
        }

        Self::from_widths(
            q_dims[1],
            k_dims[1],
            v_dims[1],
            projection_input_width(w_o)?,
            num_attention_heads,
            num_kv_heads,
            metadata,
        )
    }

    fn full_attention_cache_bytes(&self, sequence_capacity: usize) -> ModelResult<usize> {
        sequence_capacity
            .checked_mul(self.num_kv_heads)
            .and_then(|value| value.checked_mul(self.key_head_dim + self.value_head_dim))
            .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| ModelError::Format("Qwen35 KV cache byte estimate overflow".to_owned()))
    }
}

fn transpose_2d(tensor: &Tensor, name: &str) -> ModelResult<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 {
        return Err(ModelError::Format(format!(
            "Qwen35 tensor {name} must be rank 2 for transpose, got {dims:?}"
        )));
    }

    let rows = dims[0];
    let cols = dims[1];
    let mut data = vec![0.0; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            data[col * rows + row] = tensor.as_slice()[row * cols + col];
        }
    }

    Ok(Tensor::from_vec(Shape::new([cols, rows])?, data)?)
}

fn split_linear_attention_channels(
    mixed: &Tensor,
    plan: Qwen35LinearAttentionShapePlan,
) -> ModelResult<(Tensor, Tensor, Tensor)> {
    let dims = mixed.shape().dims();
    if dims.len() != 2 || dims[1] != plan.conv_width {
        return Err(ModelError::Format(format!(
            "Qwen35 fused qkv projection shape mismatch: expected [seq_len, {}], got {dims:?}",
            plan.conv_width
        )));
    }

    let seq_len = dims[0];
    let mut q = Vec::with_capacity(seq_len * plan.key_width);
    let mut k = Vec::with_capacity(seq_len * plan.key_width);
    let mut v = Vec::with_capacity(seq_len * plan.value_width);
    let k_offset = plan.key_width;
    let v_offset = plan.key_width * 2;
    for row in mixed.as_slice().chunks_exact(plan.conv_width) {
        q.extend_from_slice(&row[..plan.key_width]);
        k.extend_from_slice(&row[k_offset..k_offset + plan.key_width]);
        v.extend_from_slice(&row[v_offset..v_offset + plan.value_width]);
    }

    Ok((
        Tensor::from_vec(Shape::new([seq_len, plan.key_width])?, q)?,
        Tensor::from_vec(Shape::new([seq_len, plan.key_width])?, k)?,
        Tensor::from_vec(Shape::new([seq_len, plan.value_width])?, v)?,
    ))
}

fn causal_depthwise_conv_silu(
    mixed: &Tensor,
    conv_weight: &Tensor,
    plan: Qwen35LinearAttentionShapePlan,
) -> ModelResult<Tensor> {
    let mut cache = Qwen35LinearAttentionCache::new(plan)?;
    causal_depthwise_conv_silu_with_cache(mixed, conv_weight, &mut cache)
}

fn causal_depthwise_conv_silu_with_cache(
    mixed: &Tensor,
    conv_weight: &Tensor,
    cache: &mut Qwen35LinearAttentionCache,
) -> ModelResult<Tensor> {
    let plan = cache.plan;
    let mixed_dims = mixed.shape().dims();
    if mixed_dims.len() != 2 || mixed_dims[1] != plan.conv_width {
        return Err(ModelError::Format(format!(
            "Qwen35 linear-attention convolution input shape mismatch: expected [seq_len, {}], got {mixed_dims:?}",
            plan.conv_width
        )));
    }

    let weight_dims = conv_weight.shape().dims();
    if weight_dims != [plan.conv_width, plan.conv_kernel] {
        return Err(ModelError::Format(format!(
            "Qwen35 ssm_conv1d.weight internal shape mismatch: expected [{}, {}], got {weight_dims:?}",
            plan.conv_width, plan.conv_kernel
        )));
    }

    let seq_len = mixed_dims[0];
    let mixed_data = mixed.as_slice();
    let weight_data = conv_weight.as_slice();
    let mut convolved = vec![0.0; seq_len * plan.conv_width];
    let history_len = plan.conv_kernel - 1;
    if cache.conv_state.len() != history_len * plan.conv_width {
        return Err(ModelError::Format(format!(
            "Qwen35 convolution cache shape mismatch: expected {} values, got {}",
            history_len * plan.conv_width,
            cache.conv_state.len()
        )));
    }

    for token in 0..seq_len {
        for channel in 0..plan.conv_width {
            let mut sum = 0.0;
            for tap in 0..plan.conv_kernel {
                let source_token = token as isize + tap as isize + 1 - plan.conv_kernel as isize;
                let source = if source_token < 0 {
                    let history_index = history_len as isize + source_token;
                    (history_index >= 0).then(|| {
                        cache.conv_state[history_index as usize * plan.conv_width + channel]
                    })
                } else if source_token < seq_len as isize {
                    Some(mixed_data[source_token as usize * plan.conv_width + channel])
                } else {
                    None
                };
                if let Some(value) = source {
                    let weight_index = channel * plan.conv_kernel + tap;
                    sum += value * weight_data[weight_index];
                }
            }
            convolved[token * plan.conv_width + channel] = silu_value(sum);
        }
    }

    if history_len > 0 {
        let available_rows = history_len.min(seq_len);
        let old_rows = history_len - available_rows;
        if old_rows > 0 {
            cache
                .conv_state
                .copy_within(available_rows * plan.conv_width.., 0);
        }
        let target_offset = old_rows * plan.conv_width;
        let source_offset = (seq_len - available_rows) * plan.conv_width;
        cache.conv_state[target_offset..].copy_from_slice(
            &mixed_data[source_offset..source_offset + available_rows * plan.conv_width],
        );
    }

    Ok(Tensor::from_vec(
        Shape::new([seq_len, plan.conv_width])?,
        convolved,
    )?)
}

fn linear_attention_alpha(
    alpha_input: &Tensor,
    ssm_a: &Tensor,
    dt_bias: &Tensor,
    plan: Qwen35LinearAttentionShapePlan,
) -> ModelResult<Tensor> {
    let dims = alpha_input.shape().dims();
    if dims.len() != 2 || dims[1] != plan.time_step_rank {
        return Err(ModelError::Format(format!(
            "Qwen35 ssm_alpha projection shape mismatch: expected [seq_len, {}], got {dims:?}",
            plan.time_step_rank
        )));
    }
    if ssm_a.shape().dims() != [plan.time_step_rank] {
        return Err(ModelError::Format(format!(
            "Qwen35 ssm_a shape mismatch: expected [{}], got {:?}",
            plan.time_step_rank,
            ssm_a.shape().dims()
        )));
    }
    if dt_bias.shape().dims() != [plan.time_step_rank] {
        return Err(ModelError::Format(format!(
            "Qwen35 ssm_dt.bias shape mismatch: expected [{}], got {:?}",
            plan.time_step_rank,
            dt_bias.shape().dims()
        )));
    }

    let seq_len = dims[0];
    let mut values = vec![0.0; seq_len * plan.time_step_rank];
    for token in 0..seq_len {
        for head in 0..plan.time_step_rank {
            let index = token * plan.time_step_rank + head;
            values[index] = ssm_a.as_slice()[head]
                * softplus_value(alpha_input.as_slice()[index] + dt_bias.as_slice()[head]);
        }
    }

    Ok(Tensor::from_vec(
        Shape::new([seq_len, plan.time_step_rank])?,
        values,
    )?)
}

fn linear_attention_beta(
    beta_input: &Tensor,
    plan: Qwen35LinearAttentionShapePlan,
) -> ModelResult<Tensor> {
    let dims = beta_input.shape().dims();
    if dims.len() != 2 || dims[1] != plan.time_step_rank {
        return Err(ModelError::Format(format!(
            "Qwen35 ssm_beta projection shape mismatch: expected [seq_len, {}], got {dims:?}",
            plan.time_step_rank
        )));
    }

    let values = beta_input
        .as_slice()
        .iter()
        .copied()
        .map(sigmoid)
        .collect::<Vec<_>>();
    Ok(Tensor::from_vec(beta_input.shape().clone(), values)?)
}

#[cfg(test)]
fn delta_net_zero_state(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    plan: Qwen35LinearAttentionShapePlan,
    epsilon: f32,
) -> ModelResult<Tensor> {
    let mut cache = Qwen35LinearAttentionCache::new(plan)?;
    delta_net_with_cache(q, k, v, alpha, beta, &mut cache, epsilon)
}

fn delta_net_with_cache(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    cache: &mut Qwen35LinearAttentionCache,
    epsilon: f32,
) -> ModelResult<Tensor> {
    let plan = cache.plan;
    plan.validate_recurrent_state()?;
    let q_dims = q.shape().dims();
    let k_dims = k.shape().dims();
    let v_dims = v.shape().dims();
    if q_dims.len() != 2 || q_dims[1] != plan.key_width {
        return Err(ModelError::Format(format!(
            "Qwen35 delta-net q shape mismatch: expected [seq_len, {}], got {q_dims:?}",
            plan.key_width
        )));
    }
    if k_dims != q_dims {
        return Err(ModelError::Format(format!(
            "Qwen35 delta-net q/k shape mismatch: q={q_dims:?}, k={k_dims:?}"
        )));
    }
    if v_dims != [q_dims[0], plan.value_width] {
        return Err(ModelError::Format(format!(
            "Qwen35 delta-net v shape mismatch: expected [{}, {}], got {v_dims:?}",
            q_dims[0], plan.value_width
        )));
    }
    if alpha.shape().dims() != [q_dims[0], plan.time_step_rank] {
        return Err(ModelError::Format(format!(
            "Qwen35 delta-net alpha shape mismatch: expected [{}, {}], got {:?}",
            q_dims[0],
            plan.time_step_rank,
            alpha.shape().dims()
        )));
    }
    if beta.shape().dims() != [q_dims[0], plan.time_step_rank] {
        return Err(ModelError::Format(format!(
            "Qwen35 delta-net beta shape mismatch: expected [{}, {}], got {:?}",
            q_dims[0],
            plan.time_step_rank,
            beta.shape().dims()
        )));
    }

    let seq_len = q_dims[0];
    let key_dim = plan.state_size;
    let value_dim = plan.value_head_dim;
    let heads = plan.time_step_rank;
    let q_norm = normalize_linear_attention_heads(q, plan.group_count, key_dim, epsilon)?;
    let k_norm = normalize_linear_attention_heads(k, plan.group_count, key_dim, epsilon)?;
    let q_heads = repeat_linear_attention_heads(&q_norm, plan.group_count, heads, key_dim)?;
    let k_heads = repeat_linear_attention_heads(&k_norm, plan.group_count, heads, key_dim)?;
    let q_scale = (key_dim as f32).sqrt().recip();
    let expected_state_len = heads * key_dim * value_dim;
    if cache.ssm_state.len() != expected_state_len {
        return Err(ModelError::Format(format!(
            "Qwen35 SSM cache shape mismatch: expected {expected_state_len} values, got {}",
            cache.ssm_state.len()
        )));
    }

    let mut output = vec![0.0; seq_len * plan.value_width];
    for token in 0..seq_len {
        for head in 0..heads {
            let alpha_value = alpha.as_slice()[token * heads + head];
            let beta_value = beta.as_slice()[token * heads + head];
            let state_offset = head * key_dim * value_dim;
            let qk_head_offset = (token * heads + head) * key_dim;
            let value_head_offset = (token * heads + head) * value_dim;

            let decay = alpha_value.exp();
            for value in &mut cache.ssm_state[state_offset..state_offset + key_dim * value_dim] {
                *value *= decay;
            }

            let mut state_key = vec![0.0; value_dim];
            for (value_dim, state_key_value) in state_key.iter_mut().enumerate() {
                let mut sum = 0.0;
                for key_dim_index in 0..key_dim {
                    sum += cache.ssm_state[state_offset + key_dim_index * value_dim + value_dim]
                        * k_heads.as_slice()[qk_head_offset + key_dim_index];
                }
                *state_key_value = sum;
            }

            for (value_dim, state_key_value) in state_key.iter().copied().enumerate() {
                let value_index = value_head_offset + value_dim;
                let delta = (v.as_slice()[value_index] - state_key_value) * beta_value;
                for key_dim_index in 0..key_dim {
                    cache.ssm_state[state_offset + key_dim_index * value_dim + value_dim] +=
                        k_heads.as_slice()[qk_head_offset + key_dim_index] * delta;
                }
            }

            for value_dim in 0..value_dim {
                let mut sum = 0.0;
                for key_dim_index in 0..key_dim {
                    sum += cache.ssm_state[state_offset + key_dim_index * value_dim + value_dim]
                        * q_heads.as_slice()[qk_head_offset + key_dim_index]
                        * q_scale;
                }
                output[value_head_offset + value_dim] = sum;
            }
        }
    }

    Ok(Tensor::from_vec(
        Shape::new([seq_len, plan.value_width])?,
        output,
    )?)
}

fn normalize_linear_attention_heads(
    tensor: &Tensor,
    heads: usize,
    head_dim: usize,
    epsilon: f32,
) -> ModelResult<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 || dims[1] != heads * head_dim {
        return Err(ModelError::Format(format!(
            "Qwen35 linear-attention head shape mismatch: expected [seq_len, {}], got {dims:?}",
            heads * head_dim
        )));
    }

    let seq_len = dims[0];
    let mut values = tensor.as_slice().to_vec();
    for token in 0..seq_len {
        for head in 0..heads {
            let offset = (token * heads + head) * head_dim;
            let norm = values[offset..offset + head_dim]
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                + epsilon;
            let scale = norm.sqrt().recip();
            for value in &mut values[offset..offset + head_dim] {
                *value *= scale;
            }
        }
    }

    Ok(Tensor::from_vec(tensor.shape().clone(), values)?)
}

fn repeat_linear_attention_heads(
    tensor: &Tensor,
    source_heads: usize,
    target_heads: usize,
    head_dim: usize,
) -> ModelResult<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 || dims[1] != source_heads * head_dim {
        return Err(ModelError::Format(format!(
            "Qwen35 linear-attention repeat shape mismatch: expected [seq_len, {}], got {dims:?}",
            source_heads * head_dim
        )));
    }
    if !target_heads.is_multiple_of(source_heads) {
        return Err(ModelError::Format(format!(
            "Qwen35 linear-attention cannot repeat {source_heads} heads into {target_heads} heads"
        )));
    }

    let seq_len = dims[0];
    let mut values = vec![0.0; seq_len * target_heads * head_dim];
    for token in 0..seq_len {
        for target_head in 0..target_heads {
            let source_head = target_head % source_heads;
            let source_offset = (token * source_heads + source_head) * head_dim;
            let target_offset = (token * target_heads + target_head) * head_dim;
            values[target_offset..target_offset + head_dim]
                .copy_from_slice(&tensor.as_slice()[source_offset..source_offset + head_dim]);
        }
    }

    Ok(Tensor::from_vec(
        Shape::new([seq_len, target_heads * head_dim])?,
        values,
    )?)
}

fn gated_linear_attention_norm(
    input: &Tensor,
    weight: &Tensor,
    gate: &Tensor,
    plan: Qwen35LinearAttentionShapePlan,
    epsilon: f32,
) -> ModelResult<Tensor> {
    let dims = input.shape().dims();
    if dims.len() != 2 || dims[1] != plan.value_width {
        return Err(ModelError::Format(format!(
            "Qwen35 linear-attention gated norm input shape mismatch: expected [seq_len, {}], got {dims:?}",
            plan.value_width
        )));
    }
    if gate.shape().dims() != dims {
        return Err(ModelError::Format(format!(
            "Qwen35 linear-attention gate shape mismatch: input={dims:?}, gate={:?}",
            gate.shape().dims()
        )));
    }
    if weight.shape().dims() != [plan.value_head_dim] {
        return Err(ModelError::Format(format!(
            "Qwen35 ssm_norm.weight shape mismatch: expected [{}], got {:?}",
            plan.value_head_dim,
            weight.shape().dims()
        )));
    }

    let seq_len = dims[0];
    let mut values = vec![0.0; input.as_slice().len()];
    for token in 0..seq_len {
        for head in 0..plan.time_step_rank {
            let offset = (token * plan.time_step_rank + head) * plan.value_head_dim;
            let mean_square = input.as_slice()[offset..offset + plan.value_head_dim]
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                / plan.value_head_dim as f32;
            let scale = (mean_square + epsilon).sqrt().recip();
            for dim in 0..plan.value_head_dim {
                let index = offset + dim;
                values[index] = input.as_slice()[index]
                    * scale
                    * weight.as_slice()[dim]
                    * silu_value(gate.as_slice()[index]);
            }
        }
    }

    Ok(Tensor::from_vec(input.shape().clone(), values)?)
}

fn required_plan_metadata(value: Option<usize>, key: &str) -> ModelResult<usize> {
    value.ok_or_else(|| ModelError::Format(format!("missing GGUF metadata key: {key}")))
}

fn projection_input_width(tensor: &Qwen35TensorRef) -> ModelResult<usize> {
    if tensor.shape.len() != 2 {
        return Err(ModelError::Format(format!(
            "Qwen35 projection tensor {} must be rank 2, got {:?}",
            tensor.name, tensor.shape
        )));
    }
    Ok(tensor.shape[0])
}

fn projection_output_width(tensor: &Qwen35TensorRef) -> ModelResult<usize> {
    if tensor.shape.len() != 2 {
        return Err(ModelError::Format(format!(
            "Qwen35 projection tensor {} must be rank 2, got {:?}",
            tensor.name, tensor.shape
        )));
    }
    Ok(tensor.shape[1])
}

fn validate_tensor_shape(tensor: &Qwen35TensorRef, expected: &[usize]) -> ModelResult<()> {
    if tensor.shape.as_slice() != expected {
        return Err(ModelError::Format(format!(
            "Qwen35 tensor {} shape mismatch: expected {expected:?}, got {:?}",
            tensor.name, tensor.shape
        )));
    }
    Ok(())
}

fn apply_head_rms_norm(
    tensor: &mut Tensor,
    heads: usize,
    tensor_head_dim: usize,
    norm_head_dim: usize,
    weight: &Tensor,
    epsilon: f32,
) -> ModelResult<()> {
    let dims = tensor.shape().dims();
    let weight_dims = weight.shape().dims();
    if dims.len() != 2 || dims[1] != heads * tensor_head_dim {
        return Err(ModelError::Format(format!(
            "Qwen35 head norm input shape mismatch: expected [seq_len, {}], got {dims:?}",
            heads * tensor_head_dim
        )));
    }
    if norm_head_dim == 0 || norm_head_dim > tensor_head_dim {
        return Err(ModelError::Format(format!(
            "Qwen35 head norm dimension {norm_head_dim} must be in 1..={tensor_head_dim}"
        )));
    }
    if weight_dims != [norm_head_dim] {
        return Err(ModelError::Format(format!(
            "Qwen35 q/k norm weight must have shape [{norm_head_dim}], got {weight_dims:?}"
        )));
    }

    let seq_len = dims[0];
    for position in 0..seq_len {
        for head in 0..heads {
            let offset = (position * heads + head) * tensor_head_dim;
            let values = &mut tensor.as_mut_slice()[offset..offset + norm_head_dim];
            let mean_square =
                values.iter().map(|value| value * value).sum::<f32>() / norm_head_dim as f32;
            let scale = (mean_square + epsilon).sqrt().recip();
            for (value, weight) in values.iter_mut().zip(weight.as_slice()) {
                *value *= scale * weight;
            }
        }
    }

    Ok(())
}

fn apply_rope(
    data: &mut [f32],
    seq_len: usize,
    heads: usize,
    tensor_head_dim: usize,
    rope_dim: usize,
    theta: f32,
) -> ModelResult<()> {
    apply_rope_with_offset(data, seq_len, heads, tensor_head_dim, rope_dim, theta, 0)
}

fn apply_rope_with_offset(
    data: &mut [f32],
    seq_len: usize,
    heads: usize,
    tensor_head_dim: usize,
    rope_dim: usize,
    theta: f32,
    position_offset: usize,
) -> ModelResult<()> {
    let expected_len = seq_len
        .checked_mul(heads)
        .and_then(|value| value.checked_mul(tensor_head_dim))
        .ok_or_else(|| ModelError::Format("Qwen35 RoPE input length overflow".to_owned()))?;
    if data.len() != expected_len {
        return Err(ModelError::Format(format!(
            "Qwen35 RoPE input length mismatch: expected {expected_len}, got {}",
            data.len()
        )));
    }
    if rope_dim == 0 || rope_dim > tensor_head_dim {
        return Err(ModelError::Format(format!(
            "Qwen35 RoPE dimension {rope_dim} must be in 1..={tensor_head_dim}"
        )));
    }
    if !rope_dim.is_multiple_of(2) {
        return Err(ModelError::Format(format!(
            "Qwen35 RoPE dimension {rope_dim} must be even"
        )));
    }

    for position in 0..seq_len {
        let absolute_position = position_offset
            .checked_add(position)
            .ok_or_else(|| ModelError::Format("Qwen35 RoPE position offset overflow".to_owned()))?;
        for head in 0..heads {
            let head_offset = (position * heads + head) * tensor_head_dim;
            for pair_start in (0..rope_dim).step_by(2) {
                let pair = pair_start / 2;
                let inv_frequency = theta.powf(-(pair_start as f32) / rope_dim as f32);
                let angle = absolute_position as f32 * inv_frequency;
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

fn grouped_query_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    plan: Qwen35AttentionHeadPlan,
) -> ModelResult<Tensor> {
    let seq_len = q.shape().dims()[0];
    let kv_group_size = plan.num_attention_heads / plan.num_kv_heads;
    let mut context = vec![0.0; seq_len * plan.context_width];
    let scale = (plan.key_head_dim as f32).sqrt().recip();

    for target in 0..seq_len {
        for head in 0..plan.num_attention_heads {
            let kv_head = head / kv_group_size;
            let mut scores = vec![0.0; target + 1];

            for (source, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0;
                for dim in 0..plan.key_head_dim {
                    dot += q_value(
                        q,
                        target,
                        head,
                        dim,
                        plan.num_attention_heads,
                        plan.query_head_dim,
                    ) * qwen_kv_value(
                        k,
                        source,
                        kv_head,
                        dim,
                        plan.num_kv_heads,
                        plan.key_head_dim,
                    );
                }
                *score = dot * scale;
            }

            let mut probabilities = vec![0.0; scores.len()];
            softmax_f32(&scores, &mut probabilities)?;

            for (source, probability) in probabilities.iter().copied().enumerate() {
                for dim in 0..plan.value_head_dim {
                    let out_index =
                        (target * plan.num_attention_heads + head) * plan.value_head_dim + dim;
                    context[out_index] += probability
                        * qwen_kv_value(
                            v,
                            source,
                            kv_head,
                            dim,
                            plan.num_kv_heads,
                            plan.value_head_dim,
                        );
                }
            }

            if let Some(gate_offset) = plan.gate_offset {
                for dim in 0..plan.value_head_dim {
                    let out_index =
                        (target * plan.num_attention_heads + head) * plan.value_head_dim + dim;
                    let gate = q_value(
                        q,
                        target,
                        head,
                        gate_offset + dim,
                        plan.num_attention_heads,
                        plan.query_head_dim,
                    );
                    context[out_index] *= sigmoid(gate);
                }
            }
        }
    }

    Ok(Tensor::from_vec(
        Shape::new([seq_len, plan.context_width])?,
        context,
    )?)
}

fn grouped_query_attention_with_cache(
    q: &Tensor,
    cache: &Qwen35FullAttentionCache,
    plan: Qwen35AttentionHeadPlan,
    source_start: usize,
) -> ModelResult<Tensor> {
    cache.validate_plan(plan)?;
    let q_dims = q.shape().dims();
    if q_dims.len() != 2 || q_dims[1] != plan.num_attention_heads * plan.query_head_dim {
        return Err(ModelError::Format(format!(
            "Qwen35 cached attention q shape mismatch: expected [seq_len, {}], got {q_dims:?}",
            plan.num_attention_heads * plan.query_head_dim
        )));
    }
    let seq_len = q_dims[0];
    let source_end = source_start.checked_add(seq_len).ok_or_else(|| {
        ModelError::Format("Qwen35 cached attention source range overflow".to_owned())
    })?;
    if source_end > cache.len() {
        return Err(ModelError::Format(format!(
            "Qwen35 cached attention source range {source_start}..{source_end} exceeds cache length {}",
            cache.len()
        )));
    }

    let kv_group_size = plan.num_attention_heads / plan.num_kv_heads;
    let mut context = vec![0.0; seq_len * plan.context_width];
    let scale = (plan.key_head_dim as f32).sqrt().recip();

    for target in 0..seq_len {
        let absolute_target = source_start + target;
        for head in 0..plan.num_attention_heads {
            let kv_head = head / kv_group_size;
            let mut scores = vec![0.0; absolute_target + 1];

            for (source, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0;
                for dim in 0..plan.key_head_dim {
                    dot += q_value(
                        q,
                        target,
                        head,
                        dim,
                        plan.num_attention_heads,
                        plan.query_head_dim,
                    ) * cache.k_value(source, kv_head, dim);
                }
                *score = dot * scale;
            }

            let mut probabilities = vec![0.0; scores.len()];
            softmax_f32(&scores, &mut probabilities)?;

            for (source, probability) in probabilities.iter().copied().enumerate() {
                for dim in 0..plan.value_head_dim {
                    let out_index =
                        (target * plan.num_attention_heads + head) * plan.value_head_dim + dim;
                    context[out_index] += probability * cache.v_value(source, kv_head, dim);
                }
            }

            if let Some(gate_offset) = plan.gate_offset {
                for dim in 0..plan.value_head_dim {
                    let out_index =
                        (target * plan.num_attention_heads + head) * plan.value_head_dim + dim;
                    let gate = q_value(
                        q,
                        target,
                        head,
                        gate_offset + dim,
                        plan.num_attention_heads,
                        plan.query_head_dim,
                    );
                    context[out_index] *= sigmoid(gate);
                }
            }
        }
    }

    Ok(Tensor::from_vec(
        Shape::new([seq_len, plan.context_width])?,
        context,
    )?)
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

fn qwen_kv_value(
    tensor: &Tensor,
    position: usize,
    head: usize,
    dim: usize,
    heads: usize,
    head_dim: usize,
) -> f32 {
    tensor.as_slice()[(position * heads + head) * head_dim + dim]
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu_value(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn softplus_value(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        (1.0 + value.exp()).ln()
    }
}

fn silu_mul(gate: &Tensor, up: &Tensor) -> ModelResult<Tensor> {
    if gate.shape().dims() != up.shape().dims() {
        return Err(ModelError::Format(format!(
            "Qwen35 SiLU multiply shape mismatch: gate={:?}, up={:?}",
            gate.shape().dims(),
            up.shape().dims()
        )));
    }

    let data = gate
        .as_slice()
        .iter()
        .zip(up.as_slice())
        .map(|(gate, up)| {
            let silu = silu_value(*gate);
            silu * up
        })
        .collect::<Vec<_>>();
    Ok(Tensor::from_vec(gate.shape().clone(), data)?)
}

fn checked_element_count(shape: &[usize]) -> ModelResult<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| ModelError::Format("Qwen35 tensor element count overflow".to_owned()))
    })
}

fn qwen35_hidden_seq_len(hidden: &Tensor, hidden_size: usize) -> ModelResult<usize> {
    let dims = hidden.shape().dims();
    if dims.len() != 2 || dims[1] != hidden_size {
        return Err(ModelError::Format(format!(
            "Qwen35 hidden state shape mismatch: expected [seq_len, {hidden_size}], got {dims:?}"
        )));
    }
    Ok(dims[0])
}

fn hidden_last_row(hidden: &Tensor, hidden_size: usize) -> ModelResult<&[f32]> {
    let dims = hidden.shape().dims();
    match dims {
        [width] if *width == hidden_size => Ok(hidden.as_slice()),
        [rows, width] if *width == hidden_size => {
            let offset = rows.saturating_sub(1).checked_mul(hidden_size).ok_or_else(|| {
                ModelError::Format("Qwen35 hidden row offset overflow".to_owned())
            })?;
            Ok(&hidden.as_slice()[offset..offset + hidden_size])
        }
        _ => Err(ModelError::Format(format!(
            "Qwen35 hidden vector shape mismatch: expected [{hidden_size}] or [seq_len, {hidden_size}], got {dims:?}"
        ))),
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn push_top_logit(top_logits: &mut Vec<Qwen35TopLogit>, candidate: Qwen35TopLogit, top: usize) {
    if top_logits.len() < top {
        top_logits.push(candidate);
        return;
    }

    let Some((worst_index, worst)) = top_logits
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| compare_top_logits_desc(left, right).reverse())
    else {
        return;
    };

    if compare_top_logits_desc(&candidate, worst).is_lt() {
        top_logits[worst_index] = candidate;
    }
}

fn compare_top_logits_desc(left: &Qwen35TopLogit, right: &Qwen35TopLogit) -> std::cmp::Ordering {
    right
        .logit
        .total_cmp(&left.logit)
        .then_with(|| left.token_id.cmp(&right.token_id))
}

fn qwen35_projection_feature_dims(
    hidden_size: usize,
    feature_count: usize,
) -> ModelResult<Vec<usize>> {
    if hidden_size == 0 {
        return Err(ModelError::Format(
            "Qwen35 projection index hidden size must be greater than zero".to_owned(),
        ));
    }
    if feature_count == 0 {
        return Err(ModelError::Format(
            "Qwen35 projection index feature count must be greater than zero".to_owned(),
        ));
    }

    let feature_count = feature_count.min(hidden_size);
    if feature_count == 1 {
        return Ok(vec![hidden_size / 2]);
    }

    Ok((0..feature_count)
        .map(|index| index * (hidden_size - 1) / (feature_count - 1))
        .collect())
}

fn qwen35_point_feature_spans(
    feature_dims: &[usize],
) -> ModelResult<Vec<Qwen35ProjectionFeatureSpan>> {
    feature_dims
        .iter()
        .map(|dim| {
            let end = dim.checked_add(1).ok_or_else(|| {
                ModelError::Format("Qwen35 projection index feature span overflow".to_owned())
            })?;
            Ok(Qwen35ProjectionFeatureSpan { start: *dim, end })
        })
        .collect()
}

fn qwen35_projection_feature_spans(
    hidden_size: usize,
    feature_count: usize,
) -> ModelResult<Vec<Qwen35ProjectionFeatureSpan>> {
    if hidden_size == 0 {
        return Err(ModelError::Format(
            "Qwen35 projection index hidden size must be greater than zero".to_owned(),
        ));
    }
    if feature_count == 0 {
        return Err(ModelError::Format(
            "Qwen35 projection index feature count must be greater than zero".to_owned(),
        ));
    }

    let feature_count = feature_count.min(hidden_size);
    Ok((0..feature_count)
        .map(|index| Qwen35ProjectionFeatureSpan {
            start: index * hidden_size / feature_count,
            end: (index + 1) * hidden_size / feature_count,
        })
        .collect())
}

fn qwen35_row_span_average(row: &[f32], span: Qwen35ProjectionFeatureSpan) -> f32 {
    let width = span.end - span.start;
    row[span.start..span.end].iter().copied().sum::<f32>() / width as f32
}

fn qwen35_quantize_projection_index_q8_values(
    values: &[f32],
    processed_rows: usize,
    feature_count: usize,
) -> ModelResult<Qwen35OutputProjectionIndexQ8Values> {
    if feature_count == 0 {
        return Err(ModelError::Format(
            "Qwen35 projection index Q8 feature count must be greater than zero".to_owned(),
        ));
    }
    let expected_values = processed_rows.checked_mul(feature_count).ok_or_else(|| {
        ModelError::Format("Qwen35 projection index Q8 value count overflow".to_owned())
    })?;
    if values.len() != expected_values {
        return Err(ModelError::Format(format!(
            "Qwen35 projection index Q8 source has {} values, expected {expected_values}",
            values.len()
        )));
    }

    let mut quantized = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(processed_rows);
    for row in values.chunks_exact(feature_count) {
        let mut max_abs = 0.0f32;
        for value in row {
            if !value.is_finite() {
                return Err(ModelError::Format(
                    "Qwen35 projection index Q8 source values must be finite".to_owned(),
                ));
            }
            max_abs = max_abs.max(value.abs());
        }

        if max_abs == 0.0 {
            scales.push(0.0);
            quantized.extend(std::iter::repeat_n(0, feature_count));
            continue;
        }

        let scale = max_abs / 127.0;
        let inverse_scale = 1.0 / scale;
        scales.push(scale);
        for value in row {
            let quantized_value = (value * inverse_scale).round().clamp(-127.0, 127.0) as i8;
            quantized.push(quantized_value);
        }
    }

    Ok(Qwen35OutputProjectionIndexQ8Values {
        values: quantized,
        scales,
    })
}

fn qwen35_dot_q8_projection_row(row: &[i8], hidden_features: &[f32]) -> f32 {
    row.iter()
        .zip(hidden_features)
        .map(|(left, right)| f32::from(*left) * right)
        .sum()
}

fn checked_add_model_usize(left: usize, right: usize, message: &'static str) -> ModelResult<usize> {
    left.checked_add(right)
        .ok_or_else(|| ModelError::Format(message.to_owned()))
}

fn decode_tensor_values(
    tensor_type: GgmlType,
    name: &str,
    bytes: &[u8],
    element_count: usize,
) -> ModelResult<Vec<f32>> {
    match tensor_type {
        GgmlType::F32 => read_f32_values(bytes, element_count, name),
        GgmlType::F16 => read_f16_values(bytes, element_count, name),
        GgmlType::Q4_0 => read_q4_0_values(bytes, element_count, name),
        GgmlType::Q8_0 => read_q8_0_values(bytes, element_count, name),
        GgmlType::Q6K => read_q6_k_values(bytes, element_count, name),
        GgmlType::Other(value) => Err(ModelError::Format(format!(
            "Qwen35 tensor {name} uses unsupported GGML_TYPE_{value}"
        ))),
    }
}

fn raw_matmul_format(
    tensor: &Qwen35TensorRef,
    input_width: usize,
) -> Option<Qwen35RawMatmulFormat> {
    match tensor.tensor_type {
        GgmlType::Q4_0 if input_width.is_multiple_of(GGUF_Q4_0_BLOCK_SIZE) => {
            Some(Qwen35RawMatmulFormat {
                kind: Qwen35RawMatmulKind::Q4_0,
                block_size: GGUF_Q4_0_BLOCK_SIZE,
                block_bytes: GGUF_Q4_0_BLOCK_BYTES,
            })
        }
        GgmlType::Q8_0 if input_width.is_multiple_of(GGUF_Q8_0_BLOCK_SIZE) => {
            Some(Qwen35RawMatmulFormat {
                kind: Qwen35RawMatmulKind::Q8_0,
                block_size: GGUF_Q8_0_BLOCK_SIZE,
                block_bytes: GGUF_Q8_0_BLOCK_BYTES,
            })
        }
        GgmlType::Q6K if input_width.is_multiple_of(Q6_K_BLOCK_SIZE) => {
            Some(Qwen35RawMatmulFormat {
                kind: Qwen35RawMatmulKind::Q6K,
                block_size: Q6_K_BLOCK_SIZE,
                block_bytes: Q6_K_BLOCK_BYTES,
            })
        }
        _ => None,
    }
}

fn raw_tensor_rows_read_plan(
    tensor: &Qwen35TensorRef,
    row_start: usize,
    row_count: usize,
    format: Qwen35RawMatmulFormat,
) -> ModelResult<Qwen35TensorRowReadPlan> {
    let (rows, cols) = tensor.internal_matrix_shape()?;
    if row_count == 0 {
        return Err(ModelError::Format(
            "Qwen35 raw tensor row range must include at least one row".to_owned(),
        ));
    }
    let row_end = row_start
        .checked_add(row_count)
        .ok_or_else(|| ModelError::Format("Qwen35 raw tensor row range overflow".to_owned()))?;
    if row_end > rows {
        return Err(ModelError::Format(format!(
            "Qwen35 tensor {} raw row range {row_start}..{row_end} exceeds row count {rows}",
            tensor.name
        )));
    }
    if !cols.is_multiple_of(format.block_size) {
        return Err(ModelError::Format(format!(
            "Qwen35 tensor {} raw matmul width {cols} is not aligned to block size {}",
            tensor.name, format.block_size
        )));
    }

    blocked_tensor_rows_read_plan(
        row_start,
        row_count,
        cols,
        format.block_size,
        format.block_bytes,
    )
}

fn contiguous_tensor_rows_read_plan(
    tensor: &Qwen35TensorRef,
    row_start: usize,
    row_count: usize,
) -> ModelResult<Option<Qwen35TensorRowReadPlan>> {
    let (_, cols) = tensor.internal_matrix_shape()?;
    match tensor.tensor_type {
        GgmlType::F32 => dense_tensor_rows_read_plan(row_start, row_count, cols, 4).map(Some),
        GgmlType::F16 => dense_tensor_rows_read_plan(row_start, row_count, cols, 2).map(Some),
        GgmlType::Q4_0 if cols.is_multiple_of(GGUF_Q4_0_BLOCK_SIZE) => {
            blocked_tensor_rows_read_plan(
                row_start,
                row_count,
                cols,
                GGUF_Q4_0_BLOCK_SIZE,
                GGUF_Q4_0_BLOCK_BYTES,
            )
            .map(Some)
        }
        GgmlType::Q8_0 if cols.is_multiple_of(GGUF_Q8_0_BLOCK_SIZE) => {
            blocked_tensor_rows_read_plan(
                row_start,
                row_count,
                cols,
                GGUF_Q8_0_BLOCK_SIZE,
                GGUF_Q8_0_BLOCK_BYTES,
            )
            .map(Some)
        }
        GgmlType::Q6K if cols.is_multiple_of(Q6_K_BLOCK_SIZE) => blocked_tensor_rows_read_plan(
            row_start,
            row_count,
            cols,
            Q6_K_BLOCK_SIZE,
            Q6_K_BLOCK_BYTES,
        )
        .map(Some),
        GgmlType::Other(value) => Err(ModelError::Format(format!(
            "Qwen35 tensor {} uses unsupported GGML_TYPE_{value}",
            tensor.name
        ))),
        _ => Ok(None),
    }
}

fn dense_tensor_rows_read_plan(
    row_start: usize,
    row_count: usize,
    cols: usize,
    element_bytes: usize,
) -> ModelResult<Qwen35TensorRowReadPlan> {
    let start_element = row_start.checked_mul(cols).ok_or_else(|| {
        ModelError::Format("Qwen35 dense row range element offset overflow".to_owned())
    })?;
    let decode_elements = row_count.checked_mul(cols).ok_or_else(|| {
        ModelError::Format("Qwen35 dense row range decode length overflow".to_owned())
    })?;
    let relative_offset = start_element.checked_mul(element_bytes).ok_or_else(|| {
        ModelError::Format("Qwen35 dense row range byte offset overflow".to_owned())
    })?;
    let read_len = decode_elements.checked_mul(element_bytes).ok_or_else(|| {
        ModelError::Format("Qwen35 dense row range byte length overflow".to_owned())
    })?;

    Ok(Qwen35TensorRowReadPlan {
        relative_offset,
        read_len,
        decode_elements,
        value_offset: 0,
    })
}

fn blocked_tensor_rows_read_plan(
    row_start: usize,
    row_count: usize,
    cols: usize,
    block_size: usize,
    block_bytes: usize,
) -> ModelResult<Qwen35TensorRowReadPlan> {
    let start_element = row_start.checked_mul(cols).ok_or_else(|| {
        ModelError::Format("Qwen35 blocked row range element offset overflow".to_owned())
    })?;
    let decode_elements = row_count.checked_mul(cols).ok_or_else(|| {
        ModelError::Format("Qwen35 blocked row range decode length overflow".to_owned())
    })?;
    let start_block = start_element / block_size;
    let block_count = decode_elements / block_size;
    let relative_offset = start_block.checked_mul(block_bytes).ok_or_else(|| {
        ModelError::Format("Qwen35 blocked row range byte offset overflow".to_owned())
    })?;
    let read_len = block_count.checked_mul(block_bytes).ok_or_else(|| {
        ModelError::Format("Qwen35 blocked row range byte length overflow".to_owned())
    })?;

    Ok(Qwen35TensorRowReadPlan {
        relative_offset,
        read_len,
        decode_elements,
        value_offset: 0,
    })
}

fn tensor_row_read_plan(
    tensor: &Qwen35TensorRef,
    row: usize,
) -> ModelResult<Qwen35TensorRowReadPlan> {
    let (rows, cols) = tensor.internal_matrix_shape()?;
    if row >= rows {
        return Err(ModelError::Format(format!(
            "Qwen35 tensor {} row {row} is outside row count {rows}",
            tensor.name
        )));
    }

    match tensor.tensor_type {
        GgmlType::F32 => dense_tensor_row_read_plan(row, cols, 4),
        GgmlType::F16 => dense_tensor_row_read_plan(row, cols, 2),
        GgmlType::Q4_0 => {
            blocked_tensor_row_read_plan(row, cols, GGUF_Q4_0_BLOCK_SIZE, GGUF_Q4_0_BLOCK_BYTES)
        }
        GgmlType::Q8_0 => {
            blocked_tensor_row_read_plan(row, cols, GGUF_Q8_0_BLOCK_SIZE, GGUF_Q8_0_BLOCK_BYTES)
        }
        GgmlType::Q6K => blocked_tensor_row_read_plan(row, cols, Q6_K_BLOCK_SIZE, Q6_K_BLOCK_BYTES),
        GgmlType::Other(value) => Err(ModelError::Format(format!(
            "Qwen35 tensor {} uses unsupported GGML_TYPE_{value}",
            tensor.name
        ))),
    }
}

fn dense_tensor_row_read_plan(
    row: usize,
    cols: usize,
    element_bytes: usize,
) -> ModelResult<Qwen35TensorRowReadPlan> {
    let row_element_offset = row
        .checked_mul(cols)
        .ok_or_else(|| ModelError::Format("Qwen35 dense row element offset overflow".to_owned()))?;
    let relative_offset = row_element_offset
        .checked_mul(element_bytes)
        .ok_or_else(|| ModelError::Format("Qwen35 dense row byte offset overflow".to_owned()))?;
    let read_len = cols
        .checked_mul(element_bytes)
        .ok_or_else(|| ModelError::Format("Qwen35 dense row byte length overflow".to_owned()))?;

    Ok(Qwen35TensorRowReadPlan {
        relative_offset,
        read_len,
        decode_elements: cols,
        value_offset: 0,
    })
}

fn blocked_tensor_row_read_plan(
    row: usize,
    cols: usize,
    block_size: usize,
    block_bytes: usize,
) -> ModelResult<Qwen35TensorRowReadPlan> {
    let start_element = row.checked_mul(cols).ok_or_else(|| {
        ModelError::Format("Qwen35 blocked row element offset overflow".to_owned())
    })?;
    let end_element = start_element.checked_add(cols).ok_or_else(|| {
        ModelError::Format("Qwen35 blocked row element range overflow".to_owned())
    })?;
    let start_block = start_element / block_size;
    let end_block = end_element.div_ceil(block_size);
    let block_count = end_block - start_block;
    let relative_offset = start_block
        .checked_mul(block_bytes)
        .ok_or_else(|| ModelError::Format("Qwen35 blocked row byte offset overflow".to_owned()))?;
    let read_len = block_count
        .checked_mul(block_bytes)
        .ok_or_else(|| ModelError::Format("Qwen35 blocked row byte length overflow".to_owned()))?;
    let decode_elements = block_count.checked_mul(block_size).ok_or_else(|| {
        ModelError::Format("Qwen35 blocked row decode length overflow".to_owned())
    })?;
    let value_offset = start_element - start_block * block_size;

    Ok(Qwen35TensorRowReadPlan {
        relative_offset,
        read_len,
        decode_elements,
        value_offset,
    })
}

fn read_f32_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let expected_bytes = element_count
        .checked_mul(4)
        .ok_or_else(|| ModelError::Format("Qwen35 F32 byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "Qwen35 F32 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("slice length is 4")))
        .collect())
}

fn read_f16_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let expected_bytes = element_count
        .checked_mul(2)
        .ok_or_else(|| ModelError::Format("Qwen35 F16 byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "Qwen35 F16 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| {
            f16_to_f32(u16::from_le_bytes(
                chunk.try_into().expect("slice length is 2"),
            ))
        })
        .collect())
}

fn read_q4_0_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let expected_bytes = element_count
        .div_ceil(GGUF_Q4_0_BLOCK_SIZE)
        .checked_mul(GGUF_Q4_0_BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Qwen35 Q4_0 byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "Qwen35 Q4_0 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    let mut values =
        Vec::with_capacity(expected_bytes / GGUF_Q4_0_BLOCK_BYTES * GGUF_Q4_0_BLOCK_SIZE);
    for block in bytes.chunks_exact(GGUF_Q4_0_BLOCK_BYTES) {
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        for packed in &block[2..GGUF_Q4_0_BLOCK_BYTES] {
            for nibble in [packed & 0x0f, packed >> 4] {
                values.push((i32::from(nibble) - 8) as f32 * delta);
            }
        }
    }
    values.truncate(element_count);
    Ok(values)
}

fn read_q8_0_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let expected_bytes = element_count
        .div_ceil(GGUF_Q8_0_BLOCK_SIZE)
        .checked_mul(GGUF_Q8_0_BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Qwen35 Q8_0 byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "Qwen35 Q8_0 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    let mut values =
        Vec::with_capacity(expected_bytes / GGUF_Q8_0_BLOCK_BYTES * GGUF_Q8_0_BLOCK_SIZE);
    for block in bytes.chunks_exact(GGUF_Q8_0_BLOCK_BYTES) {
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        values.extend(
            block[2..GGUF_Q8_0_BLOCK_BYTES]
                .iter()
                .map(|value| i8::from_ne_bytes([*value]) as f32 * delta),
        );
    }
    values.truncate(element_count);
    Ok(values)
}

fn read_q6_k_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let expected_bytes = element_count
        .div_ceil(Q6_K_BLOCK_SIZE)
        .checked_mul(Q6_K_BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Qwen35 Q6_K byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "Qwen35 Q6_K tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    Ok((0..element_count)
        .map(|index| unpack_q6_k_value(bytes, index))
        .collect())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let fraction = bits & 0x03ff;

    let f32_bits = match exponent {
        0 => {
            if fraction == 0 {
                sign
            } else {
                let mut mantissa = fraction as u32;
                let mut exponent = -14i32;
                while mantissa & 0x0400 == 0 {
                    mantissa <<= 1;
                    exponent -= 1;
                }
                mantissa &= 0x03ff;
                let exponent_bits = ((exponent + 127) as u32) << 23;
                sign | exponent_bits | (mantissa << 13)
            }
        }
        0x1f => sign | 0x7f80_0000 | ((fraction as u32) << 13),
        _ => {
            let exponent_bits = ((i32::from(exponent) - 15 + 127) as u32) << 23;
            sign | exponent_bits | ((fraction as u32) << 13)
        }
    };

    f32::from_bits(f32_bits)
}

impl fmt::Display for Qwen35LayerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HybridSsmAttention => f.write_str("hybrid_ssm_attention"),
            Self::FullAttention => f.write_str("full_attention"),
            Self::NextnPrediction => f.write_str("nextn_prediction"),
            Self::Incomplete => f.write_str("incomplete"),
        }
    }
}

impl fmt::Display for Qwen35AttentionLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FusedQkv => f.write_str("fused_qkv"),
            Self::SplitQkv => f.write_str("split_qkv"),
        }
    }
}

struct Qwen35TensorTable<'a> {
    tensors: HashMap<&'a str, &'a GgufTensorInfo>,
}

impl<'a> Qwen35TensorTable<'a> {
    fn new(tensors: &'a [GgufTensorInfo]) -> Self {
        Self {
            tensors: tensors
                .iter()
                .map(|tensor| (tensor.name.as_str(), tensor))
                .collect(),
        }
    }

    fn tensor_ref(&self, name: &str) -> ModelResult<Qwen35TensorRef> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::Format(format!("missing GGUF tensor: {name}")))?;
        Qwen35TensorRef::from_tensor(tensor)
    }

    fn optional_tensor_ref(&self, name: &str) -> ModelResult<Option<Qwen35TensorRef>> {
        self.tensors
            .get(name)
            .map(|tensor| Qwen35TensorRef::from_tensor(tensor))
            .transpose()
    }
}

fn inventory_layer(
    table: &Qwen35TensorTable<'_>,
    plan: &Qwen35LayerPlan,
) -> ModelResult<Qwen35LayerInventory> {
    let prefix = format!("blk.{}", plan.index);
    let mut attention = vec![table.tensor_ref(&format!("{prefix}.attn_norm.weight"))?];
    match plan.attention_layout {
        Some(Qwen35AttentionLayout::FusedQkv) => {
            attention.extend(layer_tensors(table, &prefix, FUSED_ATTENTION_TENSORS)?);
        }
        Some(Qwen35AttentionLayout::SplitQkv) => {
            attention.extend(layer_tensors(table, &prefix, SPLIT_ATTENTION_TENSORS)?);
        }
        None => {
            return Err(ModelError::Format(format!(
                "{prefix} has no supported Qwen35 attention layout"
            )));
        }
    }

    let mlp = layer_tensors(
        table,
        &prefix,
        &[
            "post_attention_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ],
    )?;
    let ssm = if plan.has_ssm {
        layer_tensors(table, &prefix, SSM_TENSORS)?
    } else {
        Vec::new()
    };
    let nextn = if plan.has_nextn {
        layer_tensors(table, &prefix, NEXTN_TENSORS)?
    } else {
        Vec::new()
    };

    Ok(Qwen35LayerInventory {
        index: plan.index,
        kind: plan.kind,
        attention_layout: plan.attention_layout,
        attention,
        mlp,
        ssm,
        nextn,
    })
}

fn layer_tensors(
    table: &Qwen35TensorTable<'_>,
    prefix: &str,
    suffixes: &[&str],
) -> ModelResult<Vec<Qwen35TensorRef>> {
    suffixes
        .iter()
        .map(|suffix| table.tensor_ref(&format!("{prefix}.{suffix}")))
        .collect()
}

fn plan_layer(
    names: &HashSet<&str>,
    index: usize,
    base_layer_count: usize,
    full_attention_interval: Option<usize>,
    layout_warnings: &mut Vec<String>,
) -> Qwen35LayerPlan {
    let prefix = format!("blk.{index}");
    let tensor_count = names
        .iter()
        .filter(|name| name.starts_with(&format!("{prefix}.")))
        .count();
    let has_nextn = has_prefixed_tensor(names, &prefix, "nextn.");
    let has_ssm = has_prefixed_tensor(names, &prefix, "ssm_");
    let has_fused_qkv = contains_tensor(names, &prefix, "attn_qkv.weight");
    let has_split_qkv = ["attn_q.weight", "attn_k.weight", "attn_v.weight"]
        .into_iter()
        .all(|suffix| contains_tensor(names, &prefix, suffix));
    let attention_layout = if has_fused_qkv {
        Some(Qwen35AttentionLayout::FusedQkv)
    } else if has_split_qkv {
        Some(Qwen35AttentionLayout::SplitQkv)
    } else {
        None
    };
    let is_nextn_layer = has_nextn || index >= base_layer_count;
    let expected_full_attention = !is_nextn_layer
        && full_attention_interval
            .map(|interval| (index + 1).is_multiple_of(interval))
            .unwrap_or(false);
    let expected_hybrid_ssm = !is_nextn_layer && !expected_full_attention;

    let kind = if is_nextn_layer {
        Qwen35LayerKind::NextnPrediction
    } else if has_ssm {
        Qwen35LayerKind::HybridSsmAttention
    } else if attention_layout.is_some() {
        Qwen35LayerKind::FullAttention
    } else {
        Qwen35LayerKind::Incomplete
    };

    let mut missing_tensors = Vec::new();
    for suffix in COMMON_LAYER_TENSORS {
        require_layer_tensor(names, &mut missing_tensors, &prefix, suffix);
    }

    match attention_layout {
        Some(Qwen35AttentionLayout::FusedQkv) => {
            for suffix in FUSED_ATTENTION_TENSORS {
                require_layer_tensor(names, &mut missing_tensors, &prefix, suffix);
            }
        }
        Some(Qwen35AttentionLayout::SplitQkv) => {
            for suffix in SPLIT_ATTENTION_TENSORS {
                require_layer_tensor(names, &mut missing_tensors, &prefix, suffix);
            }
        }
        None => missing_tensors.push(format!(
            "{prefix}.<one of attn_qkv.weight or attn_q/attn_k/attn_v.weight>"
        )),
    }

    if has_ssm || expected_hybrid_ssm {
        for suffix in SSM_TENSORS {
            require_layer_tensor(names, &mut missing_tensors, &prefix, suffix);
        }
    }

    if is_nextn_layer {
        for suffix in NEXTN_TENSORS {
            require_layer_tensor(names, &mut missing_tensors, &prefix, suffix);
        }
    }

    if expected_full_attention && attention_layout != Some(Qwen35AttentionLayout::SplitQkv) {
        layout_warnings.push(format!(
            "{prefix} expected split full-attention from qwen35.full_attention_interval"
        ));
    }
    if expected_hybrid_ssm && !has_ssm {
        layout_warnings.push(format!(
            "{prefix} expected SSM tensors from qwen35.full_attention_interval"
        ));
    }

    Qwen35LayerPlan {
        index,
        kind,
        attention_layout,
        has_ssm,
        has_nextn,
        tensor_count,
        missing_tensors,
    }
}

fn contains_tensor(names: &HashSet<&str>, prefix: &str, suffix: &str) -> bool {
    names.contains(format!("{prefix}.{suffix}").as_str())
}

fn has_prefixed_tensor(names: &HashSet<&str>, prefix: &str, suffix_prefix: &str) -> bool {
    let full_prefix = format!("{prefix}.{suffix_prefix}");
    names.iter().any(|name| name.starts_with(&full_prefix))
}

fn require_global_tensor(names: &HashSet<&str>, missing: &mut Vec<String>, name: &str) {
    if !names.contains(name) {
        missing.push(name.to_owned());
    }
}

fn require_layer_tensor(
    names: &HashSet<&str>,
    missing: &mut Vec<String>,
    prefix: &str,
    suffix: &str,
) {
    let name = format!("{prefix}.{suffix}");
    if !names.contains(name.as_str()) {
        missing.push(name);
    }
}

fn tensor_names(gguf: &GgufFile) -> HashSet<&str> {
    gguf.tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect()
}

fn metadata_usize(gguf: &GgufFile, key: &str) -> Option<usize> {
    let value = gguf.metadata_value(key)?;
    let unsigned = match value {
        GgufValue::U8(value) => u64::from(*value),
        GgufValue::U16(value) => u64::from(*value),
        GgufValue::U32(value) => u64::from(*value),
        GgufValue::U64(value) => *value,
        GgufValue::I8(value) => u64::try_from(*value).ok()?,
        GgufValue::I16(value) => u64::try_from(*value).ok()?,
        GgufValue::I32(value) => u64::try_from(*value).ok()?,
        GgufValue::I64(value) => u64::try_from(*value).ok()?,
        _ => return None,
    };
    usize::try_from(unsigned).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_format::{GgmlType, GgufMetadata, GgufTensorInfo};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn qwen35_plan_detects_hybrid_full_attention_and_nextn_layers() {
        let gguf = GgufFile {
            version: 3,
            metadata: vec![
                u32_metadata("qwen35.full_attention_interval", 2),
                u32_metadata("qwen35.nextn_predict_layers", 1),
            ],
            tensors: vec![
                tensor("token_embd.weight"),
                tensor("output_norm.weight"),
                hybrid_tensor(0, "attn_gate.weight"),
                hybrid_tensor(0, "attn_norm.weight"),
                hybrid_tensor(0, "attn_qkv.weight"),
                hybrid_tensor(0, "ffn_down.weight"),
                hybrid_tensor(0, "ffn_gate.weight"),
                hybrid_tensor(0, "ffn_up.weight"),
                hybrid_tensor(0, "post_attention_norm.weight"),
                hybrid_tensor(0, "ssm_a"),
                hybrid_tensor(0, "ssm_alpha.weight"),
                hybrid_tensor(0, "ssm_beta.weight"),
                hybrid_tensor(0, "ssm_conv1d.weight"),
                hybrid_tensor(0, "ssm_dt.bias"),
                hybrid_tensor(0, "ssm_norm.weight"),
                hybrid_tensor(0, "ssm_out.weight"),
                split_tensor(1, "attn_k.weight"),
                split_tensor(1, "attn_k_norm.weight"),
                split_tensor(1, "attn_norm.weight"),
                split_tensor(1, "attn_output.weight"),
                split_tensor(1, "attn_q.weight"),
                split_tensor(1, "attn_q_norm.weight"),
                split_tensor(1, "attn_v.weight"),
                split_tensor(1, "ffn_down.weight"),
                split_tensor(1, "ffn_gate.weight"),
                split_tensor(1, "ffn_up.weight"),
                split_tensor(1, "post_attention_norm.weight"),
                split_tensor(2, "attn_k.weight"),
                split_tensor(2, "attn_k_norm.weight"),
                split_tensor(2, "attn_norm.weight"),
                split_tensor(2, "attn_output.weight"),
                split_tensor(2, "attn_q.weight"),
                split_tensor(2, "attn_q_norm.weight"),
                split_tensor(2, "attn_v.weight"),
                split_tensor(2, "ffn_down.weight"),
                split_tensor(2, "ffn_gate.weight"),
                split_tensor(2, "ffn_up.weight"),
                split_tensor(2, "nextn.eh_proj.weight"),
                split_tensor(2, "nextn.enorm.weight"),
                split_tensor(2, "nextn.hnorm.weight"),
                split_tensor(2, "nextn.shared_head_norm.weight"),
                split_tensor(2, "post_attention_norm.weight"),
            ],
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: 2048,
        };
        let descriptor = descriptor_with_layers(3);

        let plan = Qwen35Plan::from_gguf(&gguf, &descriptor);

        assert_eq!(plan.base_layer_count, 2);
        assert_eq!(plan.nextn_predict_layers, 1);
        assert_eq!(plan.hybrid_ssm_layers(), 1);
        assert_eq!(plan.full_attention_layers(), 1);
        assert_eq!(plan.nextn_layers(), 1);
        assert_eq!(plan.fused_attention_layers(), 1);
        assert_eq!(plan.split_attention_layers(), 2);
        assert!(plan.missing_tensors().is_empty());
        assert!(plan.layout_warnings.is_empty());
    }

    #[test]
    fn qwen35_plan_reports_expected_missing_ssm_layer() {
        let gguf = GgufFile {
            version: 3,
            metadata: vec![u32_metadata("qwen35.full_attention_interval", 4)],
            tensors: vec![
                tensor("token_embd.weight"),
                tensor("output_norm.weight"),
                hybrid_tensor(0, "attn_gate.weight"),
                hybrid_tensor(0, "attn_norm.weight"),
                hybrid_tensor(0, "attn_qkv.weight"),
                hybrid_tensor(0, "ffn_down.weight"),
                hybrid_tensor(0, "ffn_gate.weight"),
                hybrid_tensor(0, "ffn_up.weight"),
                hybrid_tensor(0, "post_attention_norm.weight"),
            ],
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: 2048,
        };
        let descriptor = descriptor_with_layers(1);

        let plan = Qwen35Plan::from_gguf(&gguf, &descriptor);

        assert!(plan
            .missing_tensors()
            .iter()
            .any(|name| name == "blk.0.ssm_out.weight"));
        assert!(plan
            .layout_warnings
            .iter()
            .any(|warning| warning.contains("expected SSM")));
    }

    #[test]
    fn qwen35_inventory_maps_file_backed_tensor_refs() {
        let gguf = complete_hybrid_gguf();
        let descriptor = descriptor_with_layers(1);

        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf("qwen35.gguf", &gguf, descriptor).unwrap();

        assert_eq!(inventory.model_path, PathBuf::from("qwen35.gguf"));
        assert_eq!(inventory.layers.len(), 1);
        assert_eq!(
            inventory.layers[0].kind,
            Qwen35LayerKind::HybridSsmAttention
        );
        assert_eq!(inventory.layers[0].attention.len(), 3);
        assert_eq!(inventory.layers[0].mlp.len(), 4);
        assert_eq!(inventory.layers[0].ssm.len(), SSM_TENSORS.len());
        assert!(inventory.layers[0].nextn.is_empty());
        assert_eq!(inventory.tensor_count(), 16);
        assert_eq!(inventory.file_backed_payload_bytes(), 64);
        assert_eq!(inventory.resident_bytes(), 0);
    }

    #[test]
    fn qwen35_embed_tokens_reads_file_backed_rows() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32(
            "token_embd.weight",
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        push_minimal_hybrid_layer(&mut fixture, 0);
        let path = temp_model_path("qwen35-token-embedding-rows-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: tiny_hybrid_metadata(),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.vocab_size = 3;

        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();

        assert_eq!(inventory.token_embedding_matrix_shape().unwrap(), (3, 2));
        assert_eq!(
            inventory
                .token_embedding_lookup_read_bytes(&[2, 0])
                .unwrap(),
            16
        );
        let embeddings = inventory.embed_tokens(&[2, 0]).unwrap();

        assert_eq!(embeddings.shape().dims(), &[2, 2]);
        assert_close(embeddings.as_slice(), &[5.0, 6.0, 1.0, 2.0]);

        let error = inventory.embed_tokens(&[3]).unwrap_err();
        assert!(error.to_string().contains("outside row count 3"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_top_output_logits_streams_lm_head_chunks() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32(
            "token_embd.weight",
            &[2, 3],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32("output.weight", &[2, 3], &[0.1, 0.2, 1.0, 2.0, -1.0, 4.0]);
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        push_minimal_hybrid_layer(&mut fixture, 0);
        let path = temp_model_path("qwen35-output-top-logits-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: tiny_hybrid_metadata(),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.vocab_size = 3;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();
        let hidden = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![1.0, 1.0]).unwrap();

        let logits = inventory
            .top_output_logits_from_hidden(&hidden, 2, 2)
            .unwrap();

        assert_eq!(inventory.output_projection_matrix_shape().unwrap(), (3, 2));
        assert_eq!(inventory.output_projection_read_bytes().unwrap(), 24);
        assert_eq!(logits.tensor_name, "output.weight");
        assert_eq!(logits.tensor_type, GgmlType::F32);
        assert_eq!(logits.processed_rows, 3);
        assert_eq!(logits.disk_read_bytes, 24);
        assert_eq!(logits.max_raw_chunk_bytes, 16);
        assert_eq!(logits.max_decoded_chunk_bytes, 16);
        assert_eq!(logits.top_logits.len(), 2);
        assert_eq!(logits.top_logits[0].token_id, 1);
        assert_eq!(logits.top_logits[1].token_id, 2);
        assert_close(
            &[logits.top_logits[0].logit, logits.top_logits[1].logit],
            &[3.0, 3.0],
        );

        let limited = inventory
            .top_output_logits_from_hidden_with_row_limit(&hidden, 2, 2, Some(2))
            .unwrap();
        assert_eq!(limited.processed_rows, 2);
        assert_eq!(limited.disk_read_bytes, 16);
        assert_eq!(limited.top_logits[0].token_id, 1);
        assert_eq!(limited.top_logits[1].token_id, 0);

        let candidates = inventory
            .top_output_logits_from_hidden_for_token_ids(&hidden, &[2, 0], 2)
            .unwrap();
        assert_eq!(candidates.processed_rows, 2);
        assert_eq!(candidates.disk_read_bytes, 16);
        assert_eq!(candidates.max_raw_chunk_bytes, 8);
        assert_eq!(candidates.max_decoded_chunk_bytes, 8);
        assert_eq!(candidates.top_logits[0].token_id, 2);
        assert_eq!(candidates.top_logits[1].token_id, 0);
        assert_close(
            &[
                candidates.top_logits[0].logit,
                candidates.top_logits[1].logit,
            ],
            &[3.0, 0.3],
        );

        let cached_candidates = inventory.cache_output_rows(&[2, 0, 2]).unwrap();
        assert_eq!(cached_candidates.len(), 2);
        assert!(!cached_candidates.is_empty());
        assert_eq!(cached_candidates.disk_read_bytes(), 16);
        assert_eq!(
            cached_candidates.estimated_disk_read_bytes_for_row_count(1),
            8
        );
        assert_eq!(
            cached_candidates.estimated_disk_read_bytes_for_row_count(2),
            16
        );
        assert_eq!(
            cached_candidates.estimated_disk_read_bytes_for_row_count(8),
            16
        );
        assert_eq!(cached_candidates.resident_bytes(), 16);
        let cached_logits = cached_candidates
            .top_logits_from_hidden(&hidden, 2)
            .unwrap();
        assert_eq!(cached_logits.processed_rows, 2);
        assert_eq!(cached_logits.disk_read_bytes, 0);
        assert_eq!(cached_logits.max_raw_chunk_bytes, 0);
        assert_eq!(cached_logits.max_decoded_chunk_bytes, 0);
        assert_eq!(cached_logits.top_logits[0].token_id, 2);
        assert_eq!(cached_logits.top_logits[1].token_id, 0);
        assert_close(
            &[
                cached_logits.top_logits[0].logit,
                cached_logits.top_logits[1].logit,
            ],
            &[3.0, 0.3],
        );
        let cached_subset_logits = cached_candidates
            .top_logits_from_hidden_for_token_ids(&hidden, &[0], 1)
            .unwrap();
        assert_eq!(cached_subset_logits.processed_rows, 1);
        assert_eq!(cached_subset_logits.disk_read_bytes, 0);
        assert_eq!(cached_subset_logits.top_logits[0].token_id, 0);
        assert_close(&[cached_subset_logits.top_logits[0].logit], &[0.3]);
        let missing_cached_row = cached_candidates
            .top_logits_from_hidden_for_token_ids(&hidden, &[1], 1)
            .unwrap_err();
        assert!(missing_cached_row
            .to_string()
            .contains("does not contain token id 1"));

        let index = inventory
            .build_output_projection_index(Qwen35OutputProjectionIndexConfig {
                feature_count: 2,
                chunk_rows: 2,
                row_limit: Some(3),
                feature_selection: Qwen35ProjectionFeatureSelection::Spaced,
                value_quantization: Qwen35ProjectionIndexValueQuantization::F32,
            })
            .unwrap();
        assert_eq!(index.vocab_size, 3);
        assert_eq!(index.processed_rows, 3);
        assert_eq!(index.feature_dims, vec![0, 1]);
        assert_eq!(
            index.feature_spans,
            vec![
                Qwen35ProjectionFeatureSpan { start: 0, end: 1 },
                Qwen35ProjectionFeatureSpan { start: 1, end: 2 }
            ]
        );
        assert_eq!(index.resident_bytes(), 72);
        assert_eq!(index.disk_read_bytes, 24);
        let indexed_logits = index.top_logits_from_hidden(&hidden, 2).unwrap();
        assert_eq!(indexed_logits.processed_rows, 3);
        assert_eq!(indexed_logits.disk_read_bytes, 0);
        assert_eq!(indexed_logits.top_logits[0].token_id, 1);
        assert_eq!(indexed_logits.top_logits[1].token_id, 2);
        assert_close(
            &[
                indexed_logits.top_logits[0].logit,
                indexed_logits.top_logits[1].logit,
            ],
            &[3.0, 3.0],
        );

        let norm_index = inventory
            .build_output_projection_index(Qwen35OutputProjectionIndexConfig {
                feature_count: 1,
                chunk_rows: 2,
                row_limit: Some(3),
                feature_selection: Qwen35ProjectionFeatureSelection::ColumnNorm,
                value_quantization: Qwen35ProjectionIndexValueQuantization::F32,
            })
            .unwrap();
        assert_eq!(norm_index.feature_dims, vec![1]);
        assert_eq!(norm_index.disk_read_bytes, 48);

        let block_index = inventory
            .build_output_projection_index(Qwen35OutputProjectionIndexConfig {
                feature_count: 1,
                chunk_rows: 2,
                row_limit: Some(3),
                feature_selection: Qwen35ProjectionFeatureSelection::BlockMean,
                value_quantization: Qwen35ProjectionIndexValueQuantization::F32,
            })
            .unwrap();
        assert_eq!(
            block_index.feature_spans,
            vec![Qwen35ProjectionFeatureSpan { start: 0, end: 2 }]
        );
        assert_eq!(block_index.disk_read_bytes, 24);
        let block_logits = block_index.top_logits_from_hidden(&hidden, 2).unwrap();
        assert_eq!(block_logits.top_logits[0].token_id, 1);
        assert_eq!(block_logits.top_logits[1].token_id, 2);
        assert_close(
            &[
                block_logits.top_logits[0].logit,
                block_logits.top_logits[1].logit,
            ],
            &[3.0, 3.0],
        );

        let q8_index = inventory
            .build_output_projection_index(Qwen35OutputProjectionIndexConfig {
                feature_count: 2,
                chunk_rows: 2,
                row_limit: Some(3),
                feature_selection: Qwen35ProjectionFeatureSelection::Spaced,
                value_quantization: Qwen35ProjectionIndexValueQuantization::Q8,
            })
            .unwrap();
        assert_eq!(
            q8_index.value_quantization(),
            Qwen35ProjectionIndexValueQuantization::Q8
        );
        assert!(q8_index.values.is_empty());
        assert_eq!(
            q8_index
                .q8_values
                .as_ref()
                .expect("q8 index must contain q8 values")
                .values
                .len(),
            6
        );
        assert_eq!(q8_index.resident_bytes(), 66);
        let q8_logits = q8_index.top_logits_from_hidden(&hidden, 2).unwrap();
        assert_eq!(q8_logits.top_logits[0].token_id, 1);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_chunked_linear_matmul_matches_transposed_weight() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32(
            "linear.weight",
            &[2, 3],
            &[1.0, 2.0, 10.0, 20.0, 100.0, 200.0],
        );
        let tensor_ref = Qwen35TensorRef::from_tensor(&fixture.tensors[0]).unwrap();
        let path = temp_model_path("qwen35-chunked-linear-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();
        let lhs = Tensor::from_vec(Shape::new([2, 2]).unwrap(), vec![1.0, 1.0, 2.0, -1.0]).unwrap();
        let mut reader = Qwen35TensorReader::open(&path).unwrap();

        let output = reader
            .matmul_lhs_with_tensor_rows(&lhs, &tensor_ref, ThreadPoolConfig::new(1), 2)
            .unwrap();

        assert_eq!(output.shape().dims(), &[2, 3]);
        assert_close(output.as_slice(), &[3.0, 30.0, 300.0, 0.0, 0.0, 0.0]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_raw_q8_linear_matmul_matches_decoded_rows() {
        let row0 = (1..=32).map(|value| value as i8).collect::<Vec<_>>();
        let row1 = (1..=32).map(|value| (value * 2) as i8).collect::<Vec<_>>();
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_q8_0(
            "linear.weight",
            &[32, 2],
            &[row0.as_slice(), row1.as_slice()],
        );
        let tensor_ref = Qwen35TensorRef::from_tensor(&fixture.tensors[0]).unwrap();
        let path = temp_model_path("qwen35-raw-q8-linear");
        std::fs::write(&path, &fixture.bytes).unwrap();
        let lhs = Tensor::from_vec(Shape::new([1, 32]).unwrap(), vec![1.0; 32]).unwrap();
        let mut reader = Qwen35TensorReader::open(&path).unwrap();

        let output = reader
            .matmul_lhs_with_tensor_rows(&lhs, &tensor_ref, ThreadPoolConfig::new(1), 1)
            .unwrap();

        assert_eq!(output.shape().dims(), &[1, 2]);
        assert_close(output.as_slice(), &[528.0, 1056.0]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_inventory_rejects_missing_required_tensors() {
        let gguf = GgufFile {
            version: 3,
            metadata: vec![u32_metadata("qwen35.full_attention_interval", 4)],
            tensors: vec![tensor("token_embd.weight")],
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: 2048,
        };
        let descriptor = descriptor_with_layers(1);

        let error = Qwen35GgufLoader::load_inventory_from_gguf("qwen35.gguf", &gguf, descriptor)
            .unwrap_err();

        assert!(error.to_string().contains("missing required tensors"));
        assert!(error.to_string().contains("output_norm.weight"));
    }

    #[test]
    fn qwen35_inventory_rejects_other_architectures() {
        let gguf = complete_hybrid_gguf();
        let mut descriptor = descriptor_with_layers(1);
        descriptor.architecture = Architecture::Llama;

        let error = Qwen35GgufLoader::load_inventory_from_gguf("llama.gguf", &gguf, descriptor)
            .unwrap_err();

        assert!(error
            .to_string()
            .contains("is not supported by Qwen35GgufLoader"));
    }

    #[test]
    fn qwen35_project_linear_attention_layer_splits_f32_fixture() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_gate.weight", &[2, 2], &[5.0, 50.0, 6.0, 60.0]);
        fixture.push_f32("blk.0.attn_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32(
            "blk.0.attn_qkv.weight",
            &[2, 4],
            &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
        );
        fixture.push_f32("blk.0.ffn_down.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_gate.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_up.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.post_attention_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.ssm_a", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_alpha.weight", &[2, 1], &[0.0, 0.0]);
        fixture.push_f32("blk.0.ssm_beta.weight", &[2, 1], &[0.0, 0.0]);
        fixture.push_f32("blk.0.ssm_conv1d.weight", &[2, 4], &[0.0; 8]);
        fixture.push_f32("blk.0.ssm_dt.bias", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.ssm_out.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        let path = temp_model_path("qwen35-linear-attention-projection-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: tiny_hybrid_metadata(),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.intermediate_size = 2;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 2;
        descriptor.metadata.rms_norm_epsilon = 0.0;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();
        let shape_plan = inventory.linear_attention_layer_shape_plan(0).unwrap();
        assert_eq!(
            shape_plan,
            Qwen35LinearAttentionShapePlan {
                conv_kernel: 2,
                state_size: 1,
                group_count: 1,
                time_step_rank: 1,
                inner_size: 2,
                key_width: 1,
                value_head_dim: 2,
                value_width: 2,
                conv_width: 4,
            }
        );
        let hidden = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![1.0, 1.0]).unwrap();

        let projection = inventory
            .project_linear_attention_layer(0, &hidden, 1)
            .unwrap();

        assert_eq!(projection.q_channels.shape().dims(), &[1, 1]);
        assert_eq!(projection.k_channels.shape().dims(), &[1, 1]);
        assert_eq!(projection.v_channels.shape().dims(), &[1, 2]);
        assert_eq!(projection.gate_channels.shape().dims(), &[1, 2]);
        assert_close(projection.q_channels.as_slice(), &[11.0]);
        assert_close(projection.k_channels.as_slice(), &[22.0]);
        assert_close(projection.v_channels.as_slice(), &[33.0, 44.0]);
        assert_close(projection.gate_channels.as_slice(), &[55.0, 66.0]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_convolve_linear_attention_layer_applies_causal_conv_silu() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_gate.weight", &[2, 2], &[5.0, 50.0, 6.0, 60.0]);
        fixture.push_f32("blk.0.attn_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32(
            "blk.0.attn_qkv.weight",
            &[2, 4],
            &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
        );
        fixture.push_f32("blk.0.ffn_down.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_gate.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_up.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.post_attention_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.ssm_a", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_alpha.weight", &[2, 1], &[0.0, 0.0]);
        fixture.push_f32("blk.0.ssm_beta.weight", &[2, 1], &[0.0, 0.0]);
        fixture.push_f32(
            "blk.0.ssm_conv1d.weight",
            &[2, 4],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        );
        fixture.push_f32("blk.0.ssm_dt.bias", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.ssm_out.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        let path = temp_model_path("qwen35-linear-attention-convolution-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: tiny_hybrid_metadata(),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.intermediate_size = 2;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 2;
        descriptor.metadata.rms_norm_epsilon = 0.0;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();
        let hidden =
            Tensor::from_vec(Shape::new([2, 2]).unwrap(), vec![1.0, 1.0, 1.0, -1.0]).unwrap();

        let convolution = inventory
            .convolve_linear_attention_layer(0, &hidden, 1)
            .unwrap();

        assert_eq!(convolution.q_channels.shape().dims(), &[2, 1]);
        assert_eq!(convolution.k_channels.shape().dims(), &[2, 1]);
        assert_eq!(convolution.v_channels.shape().dims(), &[2, 2]);
        assert_eq!(convolution.gate_channels.shape().dims(), &[2, 2]);
        assert_close(
            convolution.q_channels.as_slice(),
            &[silu_value(11.0), silu_value(2.0)],
        );
        assert_close(
            convolution.k_channels.as_slice(),
            &[silu_value(22.0), silu_value(4.0)],
        );
        assert_close(
            convolution.v_channels.as_slice(),
            &[
                silu_value(33.0),
                silu_value(44.0),
                silu_value(6.0),
                silu_value(8.0),
            ],
        );
        assert_close(
            convolution.gate_channels.as_slice(),
            &[55.0, 66.0, -45.0, -54.0],
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_delta_net_zero_state_updates_recurrent_state() {
        let plan = Qwen35LinearAttentionShapePlan {
            conv_kernel: 1,
            state_size: 1,
            group_count: 1,
            time_step_rank: 1,
            inner_size: 1,
            key_width: 1,
            value_head_dim: 1,
            value_width: 1,
            conv_width: 3,
        };
        let q = Tensor::from_vec(Shape::new([2, 1]).unwrap(), vec![1.0, 1.0]).unwrap();
        let k = Tensor::from_vec(Shape::new([2, 1]).unwrap(), vec![1.0, 1.0]).unwrap();
        let v = Tensor::from_vec(Shape::new([2, 1]).unwrap(), vec![2.0, 2.0]).unwrap();
        let alpha = Tensor::from_vec(Shape::new([2, 1]).unwrap(), vec![0.0, 0.0]).unwrap();
        let beta = Tensor::from_vec(Shape::new([2, 1]).unwrap(), vec![0.5, 0.5]).unwrap();

        let output = delta_net_zero_state(&q, &k, &v, &alpha, &beta, plan, 0.0).unwrap();

        assert_eq!(output.shape().dims(), &[2, 1]);
        assert_close(output.as_slice(), &[1.0, 1.5]);

        let mut cache = Qwen35LinearAttentionCache::new(plan).unwrap();
        let first = delta_net_with_cache(
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![1.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![1.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![2.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![0.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![0.5]).unwrap(),
            &mut cache,
            0.0,
        )
        .unwrap();
        let second = delta_net_with_cache(
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![1.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![1.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![2.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![0.0]).unwrap(),
            &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![0.5]).unwrap(),
            &mut cache,
            0.0,
        )
        .unwrap();

        assert_close(
            &[first.as_slice()[0], second.as_slice()[0]],
            output.as_slice(),
        );
        assert_close(cache.ssm_state(), &[1.5]);
    }

    #[test]
    fn qwen35_forward_linear_attention_layer_runs_ssm_f32_fixture() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[1, 1], &[0.0]);
        fixture.push_f32("output_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.attn_gate.weight", &[1, 1], &[1.0]);
        fixture.push_f32("blk.0.attn_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.attn_qkv.weight", &[1, 3], &[1.0, 1.0, 2.0]);
        fixture.push_f32("blk.0.ffn_down.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.ffn_gate.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.ffn_up.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.post_attention_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.ssm_a", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_alpha.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.ssm_beta.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.ssm_conv1d.weight", &[1, 3], &[1.0, 1.0, 1.0]);
        fixture.push_f32("blk.0.ssm_dt.bias", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.ssm_out.weight", &[1, 1], &[2.0]);
        let path = temp_model_path("qwen35-linear-attention-forward-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: scalar_hybrid_metadata(),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 1;
        descriptor.metadata.hidden_size = 1;
        descriptor.metadata.intermediate_size = 1;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 1;
        descriptor.metadata.rms_norm_epsilon = 0.0;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();
        let hidden = Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![1.0]).unwrap();

        let output = inventory
            .forward_linear_attention_layer(0, &hidden, 1)
            .unwrap();

        assert_eq!(output.shape().dims(), &[1, 1]);
        assert_close(output.as_slice(), &[1.0 + 2.0 * silu_value(1.0)]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_forward_linear_attention_cache_matches_full_prefill() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[1, 1], &[0.0]);
        fixture.push_f32("output_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.attn_gate.weight", &[1, 1], &[1.0]);
        fixture.push_f32("blk.0.attn_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.attn_qkv.weight", &[1, 3], &[1.0, 1.0, 2.0]);
        fixture.push_f32("blk.0.ffn_down.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.ffn_gate.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.ffn_up.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.post_attention_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.ssm_a", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_alpha.weight", &[1, 1], &[0.0]);
        fixture.push_f32("blk.0.ssm_beta.weight", &[1, 1], &[0.0]);
        fixture.push_f32(
            "blk.0.ssm_conv1d.weight",
            &[2, 3],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        );
        fixture.push_f32("blk.0.ssm_dt.bias", &[1], &[0.0]);
        fixture.push_f32("blk.0.ssm_norm.weight", &[1], &[1.0]);
        fixture.push_f32("blk.0.ssm_out.weight", &[1, 1], &[2.0]);
        let path = temp_model_path("qwen35-linear-attention-cache-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: scalar_hybrid_metadata_with_kernel(2),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 1;
        descriptor.metadata.hidden_size = 1;
        descriptor.metadata.intermediate_size = 1;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 1;
        descriptor.metadata.rms_norm_epsilon = 0.0;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();
        assert_eq!(inventory.estimated_recurrent_cache_bytes().unwrap(), 16);

        let full_hidden = Tensor::from_vec(Shape::new([2, 1]).unwrap(), vec![1.0, 1.0]).unwrap();
        let full = inventory
            .forward_linear_attention_layer(0, &full_hidden, 1)
            .unwrap();
        let mut cache = inventory.new_recurrent_cache().unwrap();
        assert_eq!(cache.allocated_bytes(), 16);
        let layer_cache = cache.linear_attention_cache_mut(0).unwrap();
        let first = inventory
            .forward_linear_attention_layer_with_cache(
                0,
                &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![1.0]).unwrap(),
                1,
                layer_cache,
            )
            .unwrap();
        let second = inventory
            .forward_linear_attention_layer_with_cache(
                0,
                &Tensor::from_vec(Shape::new([1, 1]).unwrap(), vec![1.0]).unwrap(),
                1,
                layer_cache,
            )
            .unwrap();

        assert_close(
            &[first.as_slice()[0], second.as_slice()[0]],
            full.as_slice(),
        );
        assert_close(
            cache.linear_attention_cache(0).unwrap().conv_state(),
            &[1.0, 1.0, 2.0],
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_forward_full_attention_split_layer_runs_f32_fixture() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_k.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.attn_k_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_output.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.attn_q.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.attn_q_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_v.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.ffn_down.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_gate.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_up.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.post_attention_norm.weight", &[2], &[1.0, 1.0]);
        let path = temp_model_path("qwen35-forward-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: vec![u32_metadata("qwen35.full_attention_interval", 1)],
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.intermediate_size = 2;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 2;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();
        let hidden = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![1.0, 1.0]).unwrap();

        let out = inventory
            .forward_full_attention_layer(0, &hidden, 1)
            .unwrap();

        assert_eq!(out.shape().dims(), &[1, 2]);
        assert_close(out.as_slice(), &[2.0, 2.0]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_forward_full_attention_cache_matches_full_prefill() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_k.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.attn_k_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_output.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.attn_q.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.attn_q_norm.weight", &[2], &[1.0, 1.0]);
        fixture.push_f32("blk.0.attn_v.weight", &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        fixture.push_f32("blk.0.ffn_down.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_gate.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.ffn_up.weight", &[2, 2], &[0.0, 0.0, 0.0, 0.0]);
        fixture.push_f32("blk.0.post_attention_norm.weight", &[2], &[1.0, 1.0]);
        let path = temp_model_path("qwen35-forward-cache-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: vec![u32_metadata("qwen35.full_attention_interval", 1)],
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(1);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.intermediate_size = 2;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 2;
        descriptor.metadata.rms_norm_epsilon = 1.0e-6;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();
        assert_eq!(
            inventory.estimated_full_attention_cache_bytes(2).unwrap(),
            32
        );

        let full_hidden =
            Tensor::from_vec(Shape::new([2, 2]).unwrap(), vec![1.0, 1.0, 2.0, 1.0]).unwrap();
        let full = inventory
            .forward_full_attention_layer(0, &full_hidden, 1)
            .unwrap();

        let mut runtime_cache = inventory
            .new_recurrent_cache_with_full_attention(2)
            .unwrap();
        assert_eq!(runtime_cache.allocated_bytes(), 32);
        let layer_cache = runtime_cache.full_attention_cache_mut(0).unwrap();
        assert!(layer_cache.is_empty());
        let first = inventory
            .forward_full_attention_layer_with_cache(
                0,
                &Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![1.0, 1.0]).unwrap(),
                1,
                layer_cache,
            )
            .unwrap();
        let second = inventory
            .forward_full_attention_layer_with_cache(
                0,
                &Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![2.0, 1.0]).unwrap(),
                1,
                layer_cache,
            )
            .unwrap();

        assert_eq!(layer_cache.len(), 2);
        assert_close(
            &[
                first.as_slice()[0],
                first.as_slice()[1],
                second.as_slice()[0],
                second.as_slice()[1],
            ],
            full.as_slice(),
        );

        runtime_cache.reset();
        assert_eq!(runtime_cache.full_attention_cache(0).unwrap().len(), 0);
        assert!(runtime_cache
            .full_attention_cache(0)
            .unwrap()
            .k_state()
            .iter()
            .all(|value| *value == 0.0));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_base_layer_dispatcher_matches_incremental_tokens() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[2, 2], &[1.0, 1.0, 2.0, 1.0]);
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        push_identity_hybrid_layer(&mut fixture, 0);
        push_identity_full_attention_layer(&mut fixture, 1);
        let path = temp_model_path("qwen35-base-dispatcher-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: tiny_hybrid_metadata_with_full_interval(2),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(2);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.intermediate_size = 2;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 2;
        descriptor.metadata.rms_norm_epsilon = 1.0e-6;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();

        let hidden = inventory.embed_tokens(&[0, 1]).unwrap();
        let full = inventory.forward_base_layers(&hidden, 1).unwrap();
        let mut cache = inventory
            .new_recurrent_cache_with_full_attention(2)
            .unwrap();
        let first = inventory
            .forward_tokens_to_hidden_with_cache(&[0], 1, &mut cache)
            .unwrap();
        let second = inventory
            .forward_tokens_to_hidden_with_cache(&[1], 1, &mut cache)
            .unwrap();

        assert_eq!(cache.full_attention_cache(1).unwrap().len(), 2);
        assert_eq!(
            cache.linear_attention_cache(0).unwrap().conv_state().len(),
            4
        );
        assert_close(
            &[
                first.as_slice()[0],
                first.as_slice()[1],
                second.as_slice()[0],
                second.as_slice()[1],
            ],
            full.as_slice(),
        );

        let error = inventory
            .forward_base_layer_prefix_with_cache(&hidden, 1, &mut cache, 3)
            .unwrap_err();
        assert!(error.to_string().contains("exceeds base layer count"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_recurrent_cache_prefix_allocates_only_requested_layers() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[2, 2], &[1.0, 1.0, 2.0, 1.0]);
        fixture.push_f32("output_norm.weight", &[2], &[1.0, 1.0]);
        push_identity_hybrid_layer(&mut fixture, 0);
        push_identity_full_attention_layer(&mut fixture, 1);
        let path = temp_model_path("qwen35-cache-prefix-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: tiny_hybrid_metadata_with_full_interval(2),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(2);
        descriptor.metadata.embedding_size = 2;
        descriptor.metadata.hidden_size = 2;
        descriptor.metadata.intermediate_size = 2;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 2;
        descriptor.metadata.rms_norm_epsilon = 1.0e-6;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();

        let prefix0 = inventory
            .new_recurrent_cache_prefix_with_full_attention(0, 2)
            .unwrap();
        assert_eq!(prefix0.allocated_bytes(), 0);
        assert_eq!(
            inventory
                .estimated_runtime_cache_bytes_for_prefix(0, 2)
                .unwrap(),
            0
        );
        assert!(prefix0.linear_attention_cache(0).is_err());
        assert!(prefix0.full_attention_cache(1).is_err());

        let prefix1 = inventory
            .new_recurrent_cache_prefix_with_full_attention(1, 2)
            .unwrap();
        assert_eq!(
            prefix1.allocated_bytes(),
            inventory
                .estimated_runtime_cache_bytes_for_prefix(1, 2)
                .unwrap()
        );
        assert!(prefix1.linear_attention_cache(0).is_ok());
        assert!(prefix1.full_attention_cache(1).is_err());

        let prefix2 = inventory
            .new_recurrent_cache_prefix_with_full_attention(2, 2)
            .unwrap();
        assert!(prefix2.allocated_bytes() > prefix1.allocated_bytes());
        assert!(prefix2.full_attention_cache(1).is_ok());

        let error = inventory
            .new_recurrent_cache_prefix_with_full_attention(3, 2)
            .unwrap_err();
        assert!(error.to_string().contains("exceeds base layer count"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_forward_tokens_to_top_logits_applies_output_norm_and_chunked_lm_head() {
        let mut fixture = GgufFixtureBuilder::new();
        fixture.push_f32("token_embd.weight", &[1, 2], &[0.5, 2.0]);
        fixture.push_f32("output.weight", &[1, 3], &[0.5, 2.0, -1.0]);
        fixture.push_f32("output_norm.weight", &[1], &[1.0]);
        let path = temp_model_path("qwen35-top-logits-final-f32");
        std::fs::write(&path, &fixture.bytes).unwrap();

        let gguf = GgufFile {
            version: 3,
            metadata: Vec::new(),
            tensors: fixture.tensors,
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: fixture.bytes.len() as u64,
        };
        let mut descriptor = descriptor_with_layers(0);
        descriptor.metadata.embedding_size = 1;
        descriptor.metadata.hidden_size = 1;
        descriptor.metadata.intermediate_size = 1;
        descriptor.metadata.num_attention_heads = 1;
        descriptor.metadata.num_kv_heads = 1;
        descriptor.metadata.vocab_size = 3;
        descriptor.metadata.rms_norm_epsilon = 0.0;
        let inventory =
            Qwen35GgufLoader::load_inventory_from_gguf(&path, &gguf, descriptor).unwrap();

        let logits = inventory
            .forward_tokens_to_top_logits(&[1], 1, 2, 2)
            .unwrap();

        assert_eq!(logits.tensor_name, "output.weight");
        assert_eq!(logits.processed_rows, 3);
        assert_eq!(logits.disk_read_bytes, 12);
        assert_eq!(logits.max_raw_chunk_bytes, 8);
        assert_eq!(logits.max_decoded_chunk_bytes, 8);
        assert_eq!(logits.top_logits.len(), 2);
        assert_eq!(logits.top_logits[0].token_id, 1);
        assert_eq!(logits.top_logits[1].token_id, 0);
        assert_close(
            &[logits.top_logits[0].logit, logits.top_logits[1].logit],
            &[2.0, 0.5],
        );

        let mut cache = inventory
            .new_recurrent_cache_with_full_attention(1)
            .unwrap();
        let limited = inventory
            .forward_tokens_to_top_logits_with_cache_and_row_limit(
                &[1],
                1,
                &mut cache,
                2,
                2,
                Some(2),
            )
            .unwrap();
        assert_eq!(limited.processed_rows, 2);
        assert_eq!(limited.disk_read_bytes, 8);
        assert_eq!(limited.top_logits[0].token_id, 1);

        let prefix = inventory
            .forward_tokens_to_top_logits_prefix_with_row_limit(&[1], 1, 0, 2, 2, Some(2))
            .unwrap();
        assert_eq!(prefix.processed_rows, 2);
        assert_eq!(prefix.top_logits[0].token_id, 1);

        let mut prefix_cache = inventory
            .new_recurrent_cache_prefix_with_full_attention(0, 2)
            .unwrap();
        let cached_first = inventory
            .forward_tokens_to_top_logits_prefix_with_cache_and_row_limit(
                &[1],
                &mut prefix_cache,
                Qwen35TopLogitsConfig {
                    thread_count: 1,
                    layer_count: 0,
                    top: 2,
                    chunk_rows: 2,
                    row_limit: Some(2),
                },
            )
            .unwrap();
        let cached_second = inventory
            .forward_tokens_to_top_logits_prefix_with_cache_and_row_limit(
                &[0],
                &mut prefix_cache,
                Qwen35TopLogitsConfig {
                    thread_count: 1,
                    layer_count: 0,
                    top: 2,
                    chunk_rows: 2,
                    row_limit: Some(2),
                },
            )
            .unwrap();
        assert_eq!(cached_first.top_logits[0].token_id, 1);
        assert_eq!(cached_second.top_logits[0].token_id, 1);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn qwen35_head_plan_accepts_qwen35_query_gate_partition() {
        let q = Tensor::from_vec(Shape::new([1, 4]).unwrap(), vec![0.0; 4]).unwrap();
        let k = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![0.0; 2]).unwrap();
        let v = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![0.0; 2]).unwrap();
        let w_o = Tensor::from_vec(Shape::new([2, 2]).unwrap(), vec![0.0; 4]).unwrap();

        let plan = Qwen35AttentionHeadPlan::from_qkv(
            &q,
            &k,
            &v,
            &w_o,
            1,
            1,
            Qwen35AttentionMetadata {
                key_length: Some(2),
                value_length: Some(2),
                rope_dim: Some(2),
            },
        )
        .unwrap();

        assert_eq!(plan.query_head_dim, 4);
        assert_eq!(plan.key_head_dim, 2);
        assert_eq!(plan.value_head_dim, 2);
        assert_eq!(plan.gate_offset, Some(2));
        assert_eq!(plan.context_width, 2);
    }

    #[test]
    fn qwen35_grouped_attention_applies_query_gate() {
        let q = Tensor::from_vec(Shape::new([1, 4]).unwrap(), vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        let k = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![1.0, 0.0]).unwrap();
        let v = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![2.0, 4.0]).unwrap();
        let w_o = Tensor::from_vec(Shape::new([2, 2]).unwrap(), vec![0.0; 4]).unwrap();
        let plan = Qwen35AttentionHeadPlan::from_qkv(
            &q,
            &k,
            &v,
            &w_o,
            1,
            1,
            Qwen35AttentionMetadata {
                key_length: Some(2),
                value_length: Some(2),
                rope_dim: Some(2),
            },
        )
        .unwrap();

        let context = grouped_query_attention(&q, &k, &v, plan).unwrap();

        assert_eq!(context.shape().dims(), &[1, 2]);
        assert_close(context.as_slice(), &[1.0, 2.0]);
    }

    fn descriptor_with_layers(num_layers: usize) -> ModelDescriptor {
        ModelDescriptor {
            format_version: 3,
            architecture: Architecture::Qwen35,
            metadata: ferrum_format::ModelMetadata {
                name: "qwen35-test".to_owned(),
                context_length: 8,
                embedding_size: 4,
                hidden_size: 4,
                intermediate_size: 8,
                num_layers,
                num_attention_heads: 2,
                num_kv_heads: 1,
                vocab_size: 8,
                rope_theta: 10_000.0,
                rms_norm_epsilon: 1.0e-5,
            },
            tokenizer: ferrum_format::TokenizerDescriptor {
                kind: ferrum_format::TokenizerKind::Ggml,
                vocab_size: 8,
                bos_token_id: Some(1),
                eos_token_id: Some(2),
            },
            tensors: Vec::new(),
        }
    }

    fn complete_hybrid_gguf() -> GgufFile {
        GgufFile {
            version: 3,
            metadata: vec![u32_metadata("qwen35.full_attention_interval", 4)],
            tensors: vec![
                tensor("token_embd.weight"),
                tensor("output_norm.weight"),
                hybrid_tensor(0, "attn_gate.weight"),
                hybrid_tensor(0, "attn_norm.weight"),
                hybrid_tensor(0, "attn_qkv.weight"),
                hybrid_tensor(0, "ffn_down.weight"),
                hybrid_tensor(0, "ffn_gate.weight"),
                hybrid_tensor(0, "ffn_up.weight"),
                hybrid_tensor(0, "post_attention_norm.weight"),
                hybrid_tensor(0, "ssm_a"),
                hybrid_tensor(0, "ssm_alpha.weight"),
                hybrid_tensor(0, "ssm_beta.weight"),
                hybrid_tensor(0, "ssm_conv1d.weight"),
                hybrid_tensor(0, "ssm_dt.bias"),
                hybrid_tensor(0, "ssm_norm.weight"),
                hybrid_tensor(0, "ssm_out.weight"),
            ],
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: 2048,
        }
    }

    fn tensor(name: &str) -> GgufTensorInfo {
        GgufTensorInfo {
            name: name.to_owned(),
            shape: vec![1],
            tensor_type: GgmlType::F32,
            relative_offset: 0,
            absolute_offset: 1024,
            byte_len: Some(4),
        }
    }

    fn hybrid_tensor(index: usize, suffix: &str) -> GgufTensorInfo {
        tensor(&format!("blk.{index}.{suffix}"))
    }

    fn split_tensor(index: usize, suffix: &str) -> GgufTensorInfo {
        tensor(&format!("blk.{index}.{suffix}"))
    }

    fn push_minimal_hybrid_layer(fixture: &mut GgufFixtureBuilder, index: usize) {
        for suffix in COMMON_LAYER_TENSORS
            .iter()
            .chain(FUSED_ATTENTION_TENSORS)
            .chain(SSM_TENSORS)
        {
            fixture.push_f32(&format!("blk.{index}.{suffix}"), &[1], &[0.0]);
        }
    }

    fn push_identity_hybrid_layer(fixture: &mut GgufFixtureBuilder, index: usize) {
        fixture.push_f32(
            &format!("blk.{index}.attn_gate.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32(&format!("blk.{index}.attn_norm.weight"), &[2], &[1.0, 1.0]);
        fixture.push_f32(&format!("blk.{index}.attn_qkv.weight"), &[2, 4], &[0.0; 8]);
        fixture.push_f32(
            &format!("blk.{index}.ffn_down.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.ffn_gate.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.ffn_up.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.post_attention_norm.weight"),
            &[2],
            &[1.0, 1.0],
        );
        fixture.push_f32(&format!("blk.{index}.ssm_a"), &[1], &[0.0]);
        fixture.push_f32(
            &format!("blk.{index}.ssm_alpha.weight"),
            &[2, 1],
            &[0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.ssm_beta.weight"),
            &[2, 1],
            &[0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.ssm_conv1d.weight"),
            &[2, 4],
            &[0.0; 8],
        );
        fixture.push_f32(&format!("blk.{index}.ssm_dt.bias"), &[1], &[0.0]);
        fixture.push_f32(&format!("blk.{index}.ssm_norm.weight"), &[2], &[1.0, 1.0]);
        fixture.push_f32(
            &format!("blk.{index}.ssm_out.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
    }

    fn push_identity_full_attention_layer(fixture: &mut GgufFixtureBuilder, index: usize) {
        fixture.push_f32(
            &format!("blk.{index}.attn_k.weight"),
            &[2, 2],
            &[1.0, 0.0, 0.0, 1.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.attn_k_norm.weight"),
            &[2],
            &[1.0, 1.0],
        );
        fixture.push_f32(&format!("blk.{index}.attn_norm.weight"), &[2], &[1.0, 1.0]);
        fixture.push_f32(
            &format!("blk.{index}.attn_output.weight"),
            &[2, 2],
            &[1.0, 0.0, 0.0, 1.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.attn_q.weight"),
            &[2, 2],
            &[1.0, 0.0, 0.0, 1.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.attn_q_norm.weight"),
            &[2],
            &[1.0, 1.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.attn_v.weight"),
            &[2, 2],
            &[1.0, 0.0, 0.0, 1.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.ffn_down.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.ffn_gate.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.ffn_up.weight"),
            &[2, 2],
            &[0.0, 0.0, 0.0, 0.0],
        );
        fixture.push_f32(
            &format!("blk.{index}.post_attention_norm.weight"),
            &[2],
            &[1.0, 1.0],
        );
    }

    fn u32_metadata(key: &str, value: u32) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::U32(value),
        }
    }

    fn tiny_hybrid_metadata() -> Vec<GgufMetadata> {
        tiny_hybrid_metadata_with_full_interval(4)
    }

    fn tiny_hybrid_metadata_with_full_interval(interval: u32) -> Vec<GgufMetadata> {
        vec![
            u32_metadata("qwen35.full_attention_interval", interval),
            u32_metadata("qwen35.ssm.conv_kernel", 2),
            u32_metadata("qwen35.ssm.state_size", 1),
            u32_metadata("qwen35.ssm.group_count", 1),
            u32_metadata("qwen35.ssm.time_step_rank", 1),
            u32_metadata("qwen35.ssm.inner_size", 2),
        ]
    }

    fn scalar_hybrid_metadata() -> Vec<GgufMetadata> {
        scalar_hybrid_metadata_with_kernel(1)
    }

    fn scalar_hybrid_metadata_with_kernel(conv_kernel: u32) -> Vec<GgufMetadata> {
        vec![
            u32_metadata("qwen35.full_attention_interval", 4),
            u32_metadata("qwen35.ssm.conv_kernel", conv_kernel),
            u32_metadata("qwen35.ssm.state_size", 1),
            u32_metadata("qwen35.ssm.group_count", 1),
            u32_metadata("qwen35.ssm.time_step_rank", 1),
            u32_metadata("qwen35.ssm.inner_size", 1),
        ]
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                (*actual - *expected).abs() < 1.0e-5,
                "actual={actual:?}, expected={expected:?}"
            );
        }
    }

    fn temp_model_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("{name}-{}-{nanos}.gguf", std::process::id()))
    }

    struct GgufFixtureBuilder {
        bytes: Vec<u8>,
        tensors: Vec<GgufTensorInfo>,
    }

    impl GgufFixtureBuilder {
        fn new() -> Self {
            Self {
                bytes: vec![0; 1024],
                tensors: Vec::new(),
            }
        }

        fn push_f32(&mut self, name: &str, shape: &[u64], values: &[f32]) {
            let element_count = shape.iter().product::<u64>() as usize;
            assert_eq!(element_count, values.len());
            let absolute_offset = self.bytes.len() as u64;
            for value in values {
                self.bytes.extend(value.to_le_bytes());
            }
            let byte_len = (values.len() * 4) as u64;
            self.tensors.push(GgufTensorInfo {
                name: name.to_owned(),
                shape: shape.to_vec(),
                tensor_type: GgmlType::F32,
                relative_offset: absolute_offset - 1024,
                absolute_offset,
                byte_len: Some(byte_len),
            });
        }

        fn push_q8_0(&mut self, name: &str, shape: &[u64], rows: &[&[i8]]) {
            assert_eq!(shape.len(), 2);
            let cols = shape[0] as usize;
            let internal_rows = shape[1] as usize;
            assert_eq!(cols, GGUF_Q8_0_BLOCK_SIZE);
            assert_eq!(rows.len(), internal_rows);

            let absolute_offset = self.bytes.len() as u64;
            for row in rows {
                assert_eq!(row.len(), cols);
                self.bytes.extend(0x3c00u16.to_le_bytes());
                self.bytes
                    .extend(row.iter().map(|value| value.to_ne_bytes()[0]));
            }
            let byte_len = (rows.len() * GGUF_Q8_0_BLOCK_BYTES) as u64;
            self.tensors.push(GgufTensorInfo {
                name: name.to_owned(),
                shape: shape.to_vec(),
                tensor_type: GgmlType::Q8_0,
                relative_offset: absolute_offset - 1024,
                absolute_offset,
                byte_len: Some(byte_len),
            });
        }
    }
}
