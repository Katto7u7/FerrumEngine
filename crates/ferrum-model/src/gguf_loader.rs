use crate::quantized::FileBackedGgufTensorFormat;
use crate::{
    LlamaConfig, LlamaLayerWeights, LlamaModel, LlamaModelWeights, ModelError, ModelResult,
    QuantizedEmbeddingWeight, QuantizedLinearWeight, QuantizedLlamaLayerWeights,
    QuantizedLlamaModel, QuantizedLlamaModelWeights, WeightQuantization,
};
use ferrum_format::{
    Architecture, FormatError, GgmlType, GgufFile, GgufTensorInfo, ModelDescriptor,
};
use ferrum_quant::{Q4Tensor, Q6KTensor, Q8Tensor};
use ferrum_tensor::{Shape, Tensor};
use std::{
    borrow::Cow,
    cell::RefCell,
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Debug, Clone, Copy, Default)]
pub struct LlamaGgufLoader;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorLayout {
    Direct,
    Transposed2d,
}

impl LlamaGgufLoader {
    pub fn load_path(path: impl AsRef<Path>) -> ModelResult<LlamaModel> {
        let path = path.as_ref();
        let gguf = GgufFile::read_path(path)?;
        let descriptor = ModelDescriptor::from_gguf(&gguf)?;
        let source = FileTensorData::open(path)?;
        Self::load_from_source(&gguf, &descriptor, &source)
    }

    pub fn load_bytes(bytes: &[u8]) -> ModelResult<LlamaModel> {
        let gguf = GgufFile::read_bytes(bytes)?;
        let descriptor = ModelDescriptor::from_gguf(&gguf)?;
        Self::load_from_parts(&gguf, &descriptor, bytes)
    }

    pub fn load_quantized_bytes(
        bytes: &[u8],
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<QuantizedLlamaModel> {
        let gguf = GgufFile::read_bytes(bytes)?;
        let descriptor = ModelDescriptor::from_gguf(&gguf)?;
        Self::load_quantized_from_parts(&gguf, &descriptor, bytes, quantization, block_size)
    }

    pub fn load_quantized_path(
        path: impl AsRef<Path>,
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<QuantizedLlamaModel> {
        let path = path.as_ref();
        let gguf = GgufFile::read_path(path)?;
        let descriptor = ModelDescriptor::from_gguf(&gguf)?;
        let source = FileTensorData::open(path)?;
        Self::load_quantized_from_source(&gguf, &descriptor, &source, quantization, block_size)
    }

    pub fn load_from_parts(
        gguf: &GgufFile,
        descriptor: &ModelDescriptor,
        bytes: &[u8],
    ) -> ModelResult<LlamaModel> {
        let source = BytesTensorData { bytes };
        Self::load_from_source(gguf, descriptor, &source)
    }

    fn load_from_source<S: TensorDataSource>(
        gguf: &GgufFile,
        descriptor: &ModelDescriptor,
        source: &S,
    ) -> ModelResult<LlamaModel> {
        if descriptor.architecture != Architecture::Llama {
            return Err(ModelError::Format(format!(
                "GGUF architecture {} is not supported by LlamaGgufLoader",
                descriptor.architecture
            )));
        }

        let config = llama_config_from_descriptor(descriptor);
        let table = TensorTable::new(&gguf.tensors);
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let vocab = config.vocab_size;
        let head_dim = hidden / config.num_attention_heads;
        let kv_width = config.num_kv_heads * head_dim;

        let token_embedding = table.read_tensor(
            source,
            "token_embd.weight",
            &[vocab, hidden],
            TensorLayout::Direct,
        )?;
        let output_norm_weight = table.read_tensor(
            source,
            "output_norm.weight",
            &[hidden],
            TensorLayout::Direct,
        )?;
        let lm_head = if table.contains("output.weight") {
            table.read_tensor(
                source,
                "output.weight",
                &[hidden, vocab],
                TensorLayout::Transposed2d,
            )?
        } else {
            transpose_tensor(&token_embedding, "token_embd.weight")?
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_index in 0..config.num_layers {
            let prefix = format!("blk.{layer_index}");
            layers.push(LlamaLayerWeights {
                attention_norm_weight: table.read_tensor(
                    source,
                    &format!("{prefix}.attn_norm.weight"),
                    &[hidden],
                    TensorLayout::Direct,
                )?,
                w_q: table.read_tensor(
                    source,
                    &format!("{prefix}.attn_q.weight"),
                    &[hidden, hidden],
                    TensorLayout::Transposed2d,
                )?,
                w_k: table.read_tensor(
                    source,
                    &format!("{prefix}.attn_k.weight"),
                    &[hidden, kv_width],
                    TensorLayout::Transposed2d,
                )?,
                w_v: table.read_tensor(
                    source,
                    &format!("{prefix}.attn_v.weight"),
                    &[hidden, kv_width],
                    TensorLayout::Transposed2d,
                )?,
                w_o: table.read_tensor(
                    source,
                    &format!("{prefix}.attn_output.weight"),
                    &[hidden, hidden],
                    TensorLayout::Transposed2d,
                )?,
                mlp_norm_weight: table.read_tensor(
                    source,
                    &format!("{prefix}.ffn_norm.weight"),
                    &[hidden],
                    TensorLayout::Direct,
                )?,
                w_gate: table.read_tensor(
                    source,
                    &format!("{prefix}.ffn_gate.weight"),
                    &[hidden, intermediate],
                    TensorLayout::Transposed2d,
                )?,
                w_up: table.read_tensor(
                    source,
                    &format!("{prefix}.ffn_up.weight"),
                    &[hidden, intermediate],
                    TensorLayout::Transposed2d,
                )?,
                w_down: table.read_tensor(
                    source,
                    &format!("{prefix}.ffn_down.weight"),
                    &[intermediate, hidden],
                    TensorLayout::Transposed2d,
                )?,
            });
        }

        LlamaModel::new(
            config,
            LlamaModelWeights {
                token_embedding,
                layers,
                output_norm_weight,
                lm_head,
            },
        )
    }

    pub fn load_quantized_from_parts(
        gguf: &GgufFile,
        descriptor: &ModelDescriptor,
        bytes: &[u8],
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<QuantizedLlamaModel> {
        let source = BytesTensorData { bytes };
        Self::load_quantized_from_source(gguf, descriptor, &source, quantization, block_size)
    }

    fn load_quantized_from_source<S: TensorDataSource>(
        gguf: &GgufFile,
        descriptor: &ModelDescriptor,
        source: &S,
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<QuantizedLlamaModel> {
        if descriptor.architecture != Architecture::Llama {
            return Err(ModelError::Format(format!(
                "GGUF architecture {} is not supported by LlamaGgufLoader",
                descriptor.architecture
            )));
        }

        let config = llama_config_from_descriptor(descriptor);
        let table = TensorTable::new(&gguf.tensors);
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let vocab = config.vocab_size;
        let head_dim = hidden / config.num_attention_heads;
        let kv_width = config.num_kv_heads * head_dim;

        let token_embedding =
            table.read_embedding_weight(source, "token_embd.weight", &[vocab, hidden])?;
        let output_norm_weight = table.read_tensor(
            source,
            "output_norm.weight",
            &[hidden],
            TensorLayout::Direct,
        )?;
        let lm_head = if table.contains("output.weight") {
            table.read_linear_weight(
                source,
                "output.weight",
                &[hidden, vocab],
                quantization,
                block_size,
            )?
        } else {
            QuantizedLinearWeight::quantize_rhs(
                &token_embedding.to_tensor()?,
                quantization,
                block_size,
            )?
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_index in 0..config.num_layers {
            let prefix = format!("blk.{layer_index}");
            layers.push(QuantizedLlamaLayerWeights {
                attention_norm_weight: table.read_tensor(
                    source,
                    &format!("{prefix}.attn_norm.weight"),
                    &[hidden],
                    TensorLayout::Direct,
                )?,
                w_q: table.read_linear_weight(
                    source,
                    &format!("{prefix}.attn_q.weight"),
                    &[hidden, hidden],
                    quantization,
                    block_size,
                )?,
                w_k: table.read_linear_weight(
                    source,
                    &format!("{prefix}.attn_k.weight"),
                    &[hidden, kv_width],
                    quantization,
                    block_size,
                )?,
                w_v: table.read_linear_weight(
                    source,
                    &format!("{prefix}.attn_v.weight"),
                    &[hidden, kv_width],
                    quantization,
                    block_size,
                )?,
                w_o: table.read_linear_weight(
                    source,
                    &format!("{prefix}.attn_output.weight"),
                    &[hidden, hidden],
                    quantization,
                    block_size,
                )?,
                mlp_norm_weight: table.read_tensor(
                    source,
                    &format!("{prefix}.ffn_norm.weight"),
                    &[hidden],
                    TensorLayout::Direct,
                )?,
                w_gate: table.read_linear_weight(
                    source,
                    &format!("{prefix}.ffn_gate.weight"),
                    &[hidden, intermediate],
                    quantization,
                    block_size,
                )?,
                w_up: table.read_linear_weight(
                    source,
                    &format!("{prefix}.ffn_up.weight"),
                    &[hidden, intermediate],
                    quantization,
                    block_size,
                )?,
                w_down: table.read_linear_weight(
                    source,
                    &format!("{prefix}.ffn_down.weight"),
                    &[intermediate, hidden],
                    quantization,
                    block_size,
                )?,
            });
        }

        QuantizedLlamaModel::new(
            config,
            QuantizedLlamaModelWeights::new(token_embedding, layers, output_norm_weight, lm_head),
        )
    }
}

trait TensorDataSource {
    fn tensor_bytes<'a>(&'a self, tensor: &GgufTensorInfo) -> ModelResult<Cow<'a, [u8]>>;

    fn file_backed_embedding(
        &self,
        _tensor: &GgufTensorInfo,
        _raw_shape: &[usize],
    ) -> ModelResult<Option<QuantizedEmbeddingWeight>> {
        Ok(None)
    }

    fn file_backed_linear(
        &self,
        _tensor: &GgufTensorInfo,
        _raw_shape: &[usize],
    ) -> ModelResult<Option<QuantizedLinearWeight>> {
        Ok(None)
    }
}

struct BytesTensorData<'a> {
    bytes: &'a [u8],
}

impl TensorDataSource for BytesTensorData<'_> {
    fn tensor_bytes<'a>(&'a self, tensor: &GgufTensorInfo) -> ModelResult<Cow<'a, [u8]>> {
        let file_len = u64::try_from(self.bytes.len())
            .map_err(|_| ModelError::Format("GGUF byte length exceeds u64".to_owned()))?;
        let (start, len) = tensor_byte_range(tensor, file_len)?;
        let start = usize::try_from(start)
            .map_err(|_| ModelError::Format("GGUF tensor offset exceeds usize".to_owned()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| ModelError::Format("GGUF tensor byte range overflow".to_owned()))?;

        Ok(Cow::Borrowed(&self.bytes[start..end]))
    }
}

struct FileTensorData {
    file: RefCell<File>,
    file_len: u64,
}

impl FileTensorData {
    fn open(path: &Path) -> ModelResult<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        Ok(Self {
            file: RefCell::new(file),
            file_len,
        })
    }
}

impl TensorDataSource for FileTensorData {
    fn tensor_bytes<'a>(&'a self, tensor: &GgufTensorInfo) -> ModelResult<Cow<'a, [u8]>> {
        let (start, len) = tensor_byte_range(tensor, self.file_len)?;
        let mut bytes = vec![0u8; len];
        let mut file = self.file.borrow_mut();
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut bytes)?;
        Ok(Cow::Owned(bytes))
    }

    fn file_backed_embedding(
        &self,
        tensor: &GgufTensorInfo,
        raw_shape: &[usize],
    ) -> ModelResult<Option<QuantizedEmbeddingWeight>> {
        let format = match tensor.tensor_type {
            GgmlType::Q4_0 => FileBackedGgufTensorFormat::Q4_0,
            GgmlType::Q8_0 => FileBackedGgufTensorFormat::Q8_0,
            GgmlType::Q6K => FileBackedGgufTensorFormat::Q6K,
            _ => return Ok(None),
        };
        let (_, byte_len) = tensor_byte_range(tensor, self.file_len)?;
        let byte_len = u64::try_from(byte_len)
            .map_err(|_| ModelError::Format("GGUF tensor byte length exceeds u64".to_owned()))?;
        let file = self.file.borrow().try_clone()?;

        Ok(Some(QuantizedEmbeddingWeight::from_file_backed_gguf(
            file,
            Shape::new(raw_shape.to_vec())?,
            format,
            tensor.absolute_offset,
            byte_len,
        )?))
    }

    fn file_backed_linear(
        &self,
        tensor: &GgufTensorInfo,
        raw_shape: &[usize],
    ) -> ModelResult<Option<QuantizedLinearWeight>> {
        let format = match tensor.tensor_type {
            GgmlType::Q4_0 => FileBackedGgufTensorFormat::Q4_0,
            GgmlType::Q8_0 => FileBackedGgufTensorFormat::Q8_0,
            GgmlType::Q6K => FileBackedGgufTensorFormat::Q6K,
            _ => return Ok(None),
        };
        let (_, byte_len) = tensor_byte_range(tensor, self.file_len)?;
        let byte_len = u64::try_from(byte_len)
            .map_err(|_| ModelError::Format("GGUF tensor byte length exceeds u64".to_owned()))?;
        let file = self.file.borrow().try_clone()?;

        Ok(Some(QuantizedLinearWeight::from_file_backed_gguf(
            file,
            Shape::new(raw_shape.to_vec())?,
            format,
            tensor.absolute_offset,
            byte_len,
        )?))
    }
}

struct TensorTable<'a> {
    tensors: HashMap<&'a str, &'a GgufTensorInfo>,
}

impl<'a> TensorTable<'a> {
    fn new(tensors: &'a [GgufTensorInfo]) -> Self {
        Self {
            tensors: tensors
                .iter()
                .map(|tensor| (tensor.name.as_str(), tensor))
                .collect(),
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_tensor<S: TensorDataSource>(
        &self,
        source: &S,
        name: &str,
        expected_shape: &[usize],
        layout: TensorLayout,
    ) -> ModelResult<Tensor> {
        let tensor = self
            .tensors
            .get(name)
            .copied()
            .ok_or_else(|| ModelError::Format(format!("missing GGUF tensor: {name}")))?;
        let raw_shape = internal_shape_from_gguf(tensor)?;
        let data = read_tensor_values(source, tensor)?;
        let raw = Tensor::from_vec(Shape::new(raw_shape)?, data)?;

        match layout {
            TensorLayout::Direct => ensure_tensor_shape(raw, expected_shape, name),
            TensorLayout::Transposed2d => {
                if expected_shape.len() != 2 {
                    return Err(ModelError::Format(format!(
                        "tensor {name} requested 2D transpose for shape {expected_shape:?}"
                    )));
                }
                let transposed = transpose_tensor(&raw, name)?;
                ensure_tensor_shape(transposed, expected_shape, name)
            }
        }
    }

    fn read_embedding_weight<S: TensorDataSource>(
        &self,
        source: &S,
        name: &str,
        expected_shape: &[usize],
    ) -> ModelResult<QuantizedEmbeddingWeight> {
        let tensor = self
            .tensors
            .get(name)
            .copied()
            .ok_or_else(|| ModelError::Format(format!("missing GGUF tensor: {name}")))?;
        let raw_shape = internal_shape_from_gguf(tensor)?;
        if raw_shape != expected_shape {
            return Err(ModelError::Format(format!(
                "GGUF tensor {name} shape mismatch: expected {expected_shape:?}, got {raw_shape:?}"
            )));
        }

        if let Some(weight) = source.file_backed_embedding(tensor, &raw_shape)? {
            return Ok(weight);
        }

        match tensor.tensor_type {
            GgmlType::Q8_0 => Ok(QuantizedEmbeddingWeight::from_q8(parse_q8_0_tensor(
                source, tensor, &raw_shape,
            )?)),
            GgmlType::Q4_0 => Ok(QuantizedEmbeddingWeight::from_q4(parse_q4_0_tensor(
                source, tensor, &raw_shape,
            )?)),
            GgmlType::Q6K => Ok(QuantizedEmbeddingWeight::from_q6_k(parse_q6_k_tensor(
                source, tensor, &raw_shape,
            )?)),
            _ => Ok(QuantizedEmbeddingWeight::from_f32(self.read_tensor(
                source,
                name,
                expected_shape,
                TensorLayout::Direct,
            )?)),
        }
    }

    fn read_linear_weight<S: TensorDataSource>(
        &self,
        source: &S,
        name: &str,
        expected_shape: &[usize],
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<QuantizedLinearWeight> {
        let tensor = self
            .tensors
            .get(name)
            .copied()
            .ok_or_else(|| ModelError::Format(format!("missing GGUF tensor: {name}")))?;

        if expected_shape.len() != 2 {
            return Err(ModelError::Format(format!(
                "tensor {name} requested quantized linear load for shape {expected_shape:?}"
            )));
        }

        let raw_shape = internal_shape_from_gguf(tensor)?;
        let expected_transposed_shape = [expected_shape[1], expected_shape[0]];
        if raw_shape != expected_transposed_shape {
            return Err(ModelError::Format(format!(
                "GGUF tensor {name} raw shape mismatch: expected transposed {expected_transposed_shape:?}, got {raw_shape:?}"
            )));
        }

        let use_file_backed = should_file_back_linear(name);
        match (tensor.tensor_type, quantization) {
            (GgmlType::Q8_0, WeightQuantization::Q8) => {
                if use_file_backed {
                    if let Some(weight) = source.file_backed_linear(tensor, &raw_shape)? {
                        return Ok(weight);
                    }
                }
                read_q8_0_weight(source, tensor, &raw_shape)
            }
            (GgmlType::Q4_0, WeightQuantization::Q4) => {
                if use_file_backed {
                    if let Some(weight) = source.file_backed_linear(tensor, &raw_shape)? {
                        return Ok(weight);
                    }
                }
                read_q4_0_weight(source, tensor, &raw_shape)
            }
            (GgmlType::Q6K, _) => {
                if use_file_backed {
                    if let Some(weight) = source.file_backed_linear(tensor, &raw_shape)? {
                        return Ok(weight);
                    }
                }
                read_q6_k_weight(source, tensor, &raw_shape)
            }
            _ => {
                let values = read_tensor_values(source, tensor)?;
                let raw = Tensor::from_vec(Shape::new(raw_shape)?, values)?;
                let f32_weight = transpose_tensor(&raw, name)?;
                ensure_tensor_shape(f32_weight.clone(), expected_shape, name)?;
                QuantizedLinearWeight::quantize_rhs(&f32_weight, quantization, block_size)
            }
        }
    }
}

fn should_file_back_linear(name: &str) -> bool {
    name.ends_with(".ffn_gate.weight")
        || name.ends_with(".ffn_up.weight")
        || name.ends_with(".ffn_down.weight")
}

fn llama_config_from_descriptor(descriptor: &ModelDescriptor) -> LlamaConfig {
    LlamaConfig {
        name: descriptor.metadata.name.clone(),
        context_length: descriptor.metadata.context_length,
        vocab_size: descriptor.metadata.vocab_size,
        hidden_size: descriptor.metadata.hidden_size,
        intermediate_size: descriptor.metadata.intermediate_size,
        num_layers: descriptor.metadata.num_layers,
        num_attention_heads: descriptor.metadata.num_attention_heads,
        num_kv_heads: descriptor.metadata.num_kv_heads,
        rope_theta: descriptor.metadata.rope_theta,
        rms_norm_epsilon: descriptor.metadata.rms_norm_epsilon,
    }
}

fn internal_shape_from_gguf(tensor: &GgufTensorInfo) -> ModelResult<Vec<usize>> {
    tensor
        .shape
        .iter()
        .rev()
        .map(|dim| {
            usize::try_from(*dim)
                .map_err(|_| ModelError::Format("GGUF tensor dimension exceeds usize".to_owned()))
        })
        .collect()
}

fn read_tensor_values<S: TensorDataSource>(
    source: &S,
    tensor: &GgufTensorInfo,
) -> ModelResult<Vec<f32>> {
    let tensor_bytes = source.tensor_bytes(tensor)?;
    let element_count = usize::try_from(tensor.element_count()?)
        .map_err(|_| ModelError::Format("GGUF tensor element count exceeds usize".to_owned()))?;

    match tensor.tensor_type {
        GgmlType::F32 => read_f32_values(tensor_bytes.as_ref(), element_count, &tensor.name),
        GgmlType::F16 => read_f16_values(tensor_bytes.as_ref(), element_count, &tensor.name),
        GgmlType::Q4_0 => read_q4_0_values(tensor_bytes.as_ref(), element_count, &tensor.name),
        GgmlType::Q6K => read_q6_k_values(tensor_bytes.as_ref(), element_count, &tensor.name),
        GgmlType::Q8_0 => read_q8_0_values(tensor_bytes.as_ref(), element_count, &tensor.name),
        GgmlType::Other(value) => Err(ModelError::Format(format!(
            "GGUF tensor {} uses unsupported quantized type GGML_TYPE_{value}; this loader currently supports F32/F16/Q4_0/Q6_K/Q8_0 only",
            tensor.name
        ))),
    }
}

fn tensor_byte_range(tensor: &GgufTensorInfo, file_len: u64) -> ModelResult<(u64, usize)> {
    let byte_len = tensor.byte_len.ok_or_else(|| {
        ModelError::Format(format!(
            "GGUF tensor {} type {} has unknown byte length",
            tensor.name, tensor.tensor_type
        ))
    })?;
    let len = usize::try_from(byte_len)
        .map_err(|_| ModelError::Format("GGUF tensor byte length exceeds usize".to_owned()))?;
    let end = tensor
        .absolute_offset
        .checked_add(byte_len)
        .ok_or_else(|| ModelError::Format("GGUF tensor byte range overflow".to_owned()))?;
    if end > file_len {
        return Err(ModelError::Format(format!(
            "GGUF tensor {} range {}..{end} exceeds file length {file_len}",
            tensor.name, tensor.absolute_offset
        )));
    }

    Ok((tensor.absolute_offset, len))
}

fn read_q8_0_weight<S: TensorDataSource>(
    source: &S,
    tensor: &GgufTensorInfo,
    raw_shape: &[usize],
) -> ModelResult<QuantizedLinearWeight> {
    Ok(QuantizedLinearWeight::from_transposed_q8(
        parse_q8_0_tensor(source, tensor, raw_shape)?,
    ))
}

fn parse_q8_0_tensor<S: TensorDataSource>(
    source: &S,
    tensor: &GgufTensorInfo,
    raw_shape: &[usize],
) -> ModelResult<Q8Tensor> {
    const BLOCK_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 34;

    let element_count = usize::try_from(tensor.element_count()?)
        .map_err(|_| ModelError::Format("GGUF tensor element count exceeds usize".to_owned()))?;
    let tensor_bytes = source.tensor_bytes(tensor)?;
    let tensor_bytes = tensor_bytes.as_ref();
    let expected_bytes = element_count
        .div_ceil(BLOCK_SIZE)
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Q8_0 tensor byte length overflow".to_owned()))?;
    if tensor_bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "GGUF Q8_0 tensor {} has {} bytes but expected {expected_bytes}",
            tensor.name,
            tensor_bytes.len()
        )));
    }

    let mut values = Vec::with_capacity(element_count);
    let mut scales = Vec::with_capacity(element_count.div_ceil(BLOCK_SIZE));
    for block in tensor_bytes.chunks_exact(BLOCK_BYTES) {
        let scale = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        if scale == 0.0 {
            scales.push(1.0);
            values.extend(std::iter::repeat_n(0, BLOCK_SIZE));
        } else {
            scales.push(scale);
            values.extend(block[2..34].iter().map(|value| i8::from_le_bytes([*value])));
        }
    }
    values.truncate(element_count);

    Ok(Q8Tensor::from_parts(
        Shape::new(raw_shape.to_vec())?,
        BLOCK_SIZE,
        values,
        scales,
    )?)
}

fn read_q4_0_weight<S: TensorDataSource>(
    source: &S,
    tensor: &GgufTensorInfo,
    raw_shape: &[usize],
) -> ModelResult<QuantizedLinearWeight> {
    Ok(QuantizedLinearWeight::from_transposed_q4(
        parse_q4_0_tensor(source, tensor, raw_shape)?,
    ))
}

fn parse_q4_0_tensor<S: TensorDataSource>(
    source: &S,
    tensor: &GgufTensorInfo,
    raw_shape: &[usize],
) -> ModelResult<Q4Tensor> {
    const BLOCK_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 18;

    let element_count = usize::try_from(tensor.element_count()?)
        .map_err(|_| ModelError::Format("GGUF tensor element count exceeds usize".to_owned()))?;
    let tensor_bytes = source.tensor_bytes(tensor)?;
    let tensor_bytes = tensor_bytes.as_ref();
    let expected_bytes = element_count
        .div_ceil(BLOCK_SIZE)
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Q4_0 tensor byte length overflow".to_owned()))?;
    if tensor_bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "GGUF Q4_0 tensor {} has {} bytes but expected {expected_bytes}",
            tensor.name,
            tensor_bytes.len()
        )));
    }

    let mut packed_values = Vec::with_capacity(element_count.div_ceil(2));
    let mut scales = Vec::with_capacity(element_count.div_ceil(BLOCK_SIZE));
    let mut written = 0usize;
    for block in tensor_bytes.chunks_exact(BLOCK_BYTES) {
        let scale = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        let zero_scale = scale == 0.0;
        scales.push(if zero_scale { 1.0 } else { scale });

        for packed in &block[2..18] {
            if written >= element_count {
                break;
            }
            let first = if zero_scale {
                0
            } else {
                ggml_q4_nibble_to_ferrum(*packed & 0x0f)
            };
            let second = if written + 1 < element_count {
                if zero_scale {
                    0
                } else {
                    ggml_q4_nibble_to_ferrum(*packed >> 4)
                }
            } else {
                0
            };
            packed_values.push(first | (second << 4));
            written += 2;
        }
    }

    Ok(Q4Tensor::from_parts(
        Shape::new(raw_shape.to_vec())?,
        BLOCK_SIZE,
        packed_values,
        scales,
    )?)
}

fn read_q6_k_weight<S: TensorDataSource>(
    source: &S,
    tensor: &GgufTensorInfo,
    raw_shape: &[usize],
) -> ModelResult<QuantizedLinearWeight> {
    Ok(QuantizedLinearWeight::from_transposed_q6_k(
        parse_q6_k_tensor(source, tensor, raw_shape)?,
    ))
}

fn parse_q6_k_tensor<S: TensorDataSource>(
    source: &S,
    tensor: &GgufTensorInfo,
    raw_shape: &[usize],
) -> ModelResult<Q6KTensor> {
    let tensor_bytes = source.tensor_bytes(tensor)?;
    Ok(Q6KTensor::from_gguf_blocks(
        Shape::new(raw_shape.to_vec())?,
        tensor_bytes.into_owned(),
    )?)
}

fn ggml_q4_nibble_to_ferrum(nibble: u8) -> u8 {
    ((i16::from(nibble) - 8) as i8 & 0x0f) as u8
}

fn read_f32_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let expected_bytes = element_count
        .checked_mul(4)
        .ok_or_else(|| ModelError::Format("F32 tensor byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "GGUF F32 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunk length is 4")))
        .collect())
}

fn read_f16_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let expected_bytes = element_count
        .checked_mul(2)
        .ok_or_else(|| ModelError::Format("F16 tensor byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "GGUF F16 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| {
            let bits = u16::from_le_bytes(chunk.try_into().expect("chunk length is 2"));
            f16_to_f32(bits)
        })
        .collect())
}

fn read_q4_0_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    const BLOCK_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 18;

    let block_count = element_count.div_ceil(BLOCK_SIZE);
    let expected_bytes = block_count
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Q4_0 tensor byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "GGUF Q4_0 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    let mut values = Vec::with_capacity(element_count);
    for block in bytes.chunks_exact(BLOCK_BYTES) {
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        let packed = &block[2..18];

        for byte in packed {
            for nibble in [byte & 0x0f, byte >> 4] {
                if values.len() == element_count {
                    break;
                }
                values.push((i32::from(nibble) - 8) as f32 * delta);
            }
        }
    }

    Ok(values)
}

fn read_q8_0_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    const BLOCK_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 34;

    let block_count = element_count.div_ceil(BLOCK_SIZE);
    let expected_bytes = block_count
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Q8_0 tensor byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "GGUF Q8_0 tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    let mut values = Vec::with_capacity(element_count);
    for block in bytes.chunks_exact(BLOCK_BYTES) {
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        for quantized in &block[2..34] {
            if values.len() == element_count {
                break;
            }
            values.push(i8::from_le_bytes([*quantized]) as f32 * delta);
        }
    }

    Ok(values)
}

const Q6_K_BLOCK_SIZE: usize = 256;
const Q6_K_QL_BYTES: usize = 128;
const Q6_K_QH_BYTES: usize = 64;
const Q6_K_SCALE_BYTES: usize = 16;
const Q6_K_BLOCK_BYTES: usize = Q6_K_QL_BYTES + Q6_K_QH_BYTES + Q6_K_SCALE_BYTES + 2;

fn read_q6_k_values(bytes: &[u8], element_count: usize, name: &str) -> ModelResult<Vec<f32>> {
    let mut values = Vec::with_capacity(element_count);
    for_each_q6_k_value(bytes, element_count, name, |_, value| {
        values.push(value);
        Ok(())
    })?;

    Ok(values)
}

fn for_each_q6_k_value<F>(
    bytes: &[u8],
    element_count: usize,
    name: &str,
    mut callback: F,
) -> ModelResult<()>
where
    F: FnMut(usize, f32) -> ModelResult<()>,
{
    let block_count = element_count.div_ceil(Q6_K_BLOCK_SIZE);
    let expected_bytes = block_count
        .checked_mul(Q6_K_BLOCK_BYTES)
        .ok_or_else(|| ModelError::Format("Q6_K tensor byte length overflow".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(ModelError::Format(format!(
            "GGUF Q6_K tensor {name} has {} bytes but expected {expected_bytes}",
            bytes.len()
        )));
    }

    let mut written = 0usize;
    for block in bytes.chunks_exact(Q6_K_BLOCK_BYTES) {
        let ql = &block[..Q6_K_QL_BYTES];
        let qh = &block[Q6_K_QL_BYTES..Q6_K_QL_BYTES + Q6_K_QH_BYTES];
        let scales =
            &block[Q6_K_QL_BYTES + Q6_K_QH_BYTES..Q6_K_QL_BYTES + Q6_K_QH_BYTES + Q6_K_SCALE_BYTES];
        let delta = f16_to_f32(u16::from_le_bytes(
            block[Q6_K_QL_BYTES + Q6_K_QH_BYTES + Q6_K_SCALE_BYTES..Q6_K_BLOCK_BYTES]
                .try_into()
                .expect("slice length is 2"),
        ));

        for local_index in 0..Q6_K_BLOCK_SIZE {
            if written == element_count {
                break;
            }
            let low = q6_k_low_nibble(ql, local_index);
            let high = q6_k_high_bits(qh, local_index);
            let quantized = i16::from(low | (high << 4)) - 32;
            let scale = i8::from_le_bytes([scales[local_index / 16]]) as f32;
            callback(written, delta * scale * f32::from(quantized))?;
            written += 1;
        }
    }

    Ok(())
}

fn q6_k_low_nibble(ql: &[u8], local_index: usize) -> u8 {
    let group = local_index / 32;
    let offset = local_index % 32;
    let byte_index = match group {
        0 | 2 => offset,
        1 | 3 => 32 + offset,
        4 | 6 => 64 + offset,
        5 | 7 => 96 + offset,
        _ => unreachable!("Q6_K local index is always below 256"),
    };
    if matches!(group, 0 | 1 | 4 | 5) {
        ql[byte_index] & 0x0f
    } else {
        ql[byte_index] >> 4
    }
}

fn q6_k_high_bits(qh: &[u8], local_index: usize) -> u8 {
    let group = local_index / 32;
    let offset = local_index % 32;
    let byte_index = if group < 4 { offset } else { 32 + offset };
    let shift = (group % 4) * 2;
    (qh[byte_index] >> shift) & 0x03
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

fn transpose_tensor(tensor: &Tensor, name: &str) -> ModelResult<Tensor> {
    if tensor.shape().dims().len() != 2 {
        return Err(ModelError::Format(format!(
            "tensor {name} must be rank 2 to transpose, got {:?}",
            tensor.shape().dims()
        )));
    }

    let rows = tensor.shape().dims()[0];
    let cols = tensor.shape().dims()[1];
    let mut data = vec![0.0; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            data[col * rows + row] = tensor.as_slice()[row * cols + col];
        }
    }

    Ok(Tensor::from_vec(Shape::new([cols, rows])?, data)?)
}

fn ensure_tensor_shape(
    tensor: Tensor,
    expected_shape: &[usize],
    name: &str,
) -> ModelResult<Tensor> {
    if tensor.shape().dims() == expected_shape {
        Ok(tensor)
    } else {
        Err(ModelError::Format(format!(
            "GGUF tensor {name} shape mismatch: expected {expected_shape:?}, got {:?}",
            tensor.shape().dims()
        )))
    }
}

impl From<FormatError> for ModelError {
    fn from(value: FormatError) -> Self {
        Self::Format(value.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CausalLanguageModel;

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!(
                (*left - *right).abs() <= tolerance,
                "actual={actual:?}, expected={expected:?}, tolerance={tolerance}"
            );
        }
    }

    #[test]
    fn f16_decode_handles_common_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
    }

    #[test]
    fn q8_0_decode_expands_blocks_to_f32() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f32_to_fixture_f16(0.5).to_le_bytes());
        bytes.extend((0..32).map(|index| (index as i8 - 16) as u8));

        let values = read_q8_0_values(&bytes, 3, "q8").unwrap();

        assert_eq!(values, vec![-8.0, -7.5, -7.0]);
    }

    #[test]
    fn q4_0_decode_expands_blocks_to_f32() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f32_to_fixture_f16(0.5).to_le_bytes());
        bytes.extend(std::iter::repeat_n(0x8f, 16));

        let values = read_q4_0_values(&bytes, 4, "q4").unwrap();

        assert_eq!(values, vec![3.5, 0.0, 3.5, 0.0]);
    }

    #[test]
    fn q6_k_decode_expands_blocks_to_f32() {
        let mut quantized = [0i8; 256];
        for (index, value) in [-32, -1, 0, 31, 5, -7, 12, -15].iter().enumerate() {
            quantized[index] = *value;
        }
        quantized[16] = 3;
        quantized[17] = -4;
        quantized[63] = 31;
        quantized[64] = -32;
        quantized[127] = 7;
        quantized[128] = -8;
        quantized[191] = 12;
        quantized[192] = -13;
        quantized[255] = 5;

        let mut scales = [1i8; 16];
        scales[1] = 2;
        scales[3] = -1;
        scales[4] = 3;
        scales[7] = -2;
        scales[8] = 4;
        scales[11] = -3;
        scales[12] = 5;
        scales[15] = -4;

        let bytes = q6_k_fixture_block(&quantized, &scales, f32_to_fixture_f16(0.5));
        let values = read_q6_k_values(&bytes, 256, "q6").unwrap();

        for index in [0, 1, 2, 3, 16, 17, 63, 64, 127, 128, 191, 192, 255] {
            assert_eq!(
                values[index],
                0.5 * f32::from(scales[index / 16]) * f32::from(quantized[index])
            );
        }

        let short_values = read_q6_k_values(&bytes, 20, "q6").unwrap();
        let expected = (0..20)
            .map(|index| 0.5 * f32::from(scales[index / 16]) * f32::from(quantized[index]))
            .collect::<Vec<_>>();
        assert_eq!(short_values, expected);
    }

    #[test]
    fn q6_k_decode_rejects_wrong_byte_len() {
        let error = read_q6_k_values(&[0; 209], 1, "q6").unwrap_err();

        assert!(error.to_string().contains("Q6_K tensor q6"));
    }

    #[test]
    fn q6_k_native_weight_matches_f32_matmul() {
        let bytes = q6_k_fixture_weight_bytes();
        let tensor = GgufTensorInfo {
            name: "output.weight".to_owned(),
            shape: vec![256, 2],
            tensor_type: GgmlType::Q6K,
            relative_offset: 0,
            absolute_offset: 0,
            byte_len: Some(bytes.len() as u64),
        };
        let raw_shape = internal_shape_from_gguf(&tensor).unwrap();
        let raw = Tensor::from_vec(
            Shape::new(raw_shape.clone()).unwrap(),
            read_q6_k_values(&bytes, 512, "output.weight").unwrap(),
        )
        .unwrap();
        let f32_weight = transpose_tensor(&raw, "output.weight").unwrap();
        let source = BytesTensorData { bytes: &bytes };
        let direct = read_q6_k_weight(&source, &tensor, &raw_shape).unwrap();
        assert!(matches!(direct, QuantizedLinearWeight::Q6K(_)));
        let lhs = Tensor::from_vec(
            Shape::new([2, 256]).unwrap(),
            (0..512)
                .map(|index| (index % 23) as f32 * 0.02 - 0.15)
                .collect(),
        )
        .unwrap();
        let mut expected = vec![0.0; 4];
        ferrum_kernels_cpu::matmul_f32(
            lhs.as_slice(),
            f32_weight.as_slice(),
            &mut expected,
            2,
            256,
            2,
        )
        .unwrap();

        let actual = direct.matmul_f32_lhs(&lhs).unwrap();
        let parallel = direct
            .matmul_f32_lhs_with_threads(&lhs, ferrum_kernels_cpu::ThreadPoolConfig::new(4))
            .unwrap();

        assert_close(actual.as_slice(), &expected, 1.0e-4);
        assert_close(parallel.as_slice(), actual.as_slice(), 1.0e-4);
    }

    #[test]
    fn load_minimal_llama_gguf_builds_executable_model() {
        let bytes = fixture_llama_gguf();

        let model = LlamaGgufLoader::load_bytes(&bytes).unwrap();

        assert_eq!(model.config().name, "tiny-llama-gguf");
        assert_eq!(model.config().vocab_size, 4);
        assert_eq!(model.config().hidden_size, 4);
        assert_eq!(model.weights().layers.len(), 1);
        assert_eq!(model.weights().w_q_value_for_test(), -6.0);
        assert_eq!(model.weights().layers[0].w_o.as_slice()[0], 3.5);

        let logits = model.forward_logits(&[1]).unwrap();
        assert_eq!(logits.len(), 4);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn load_path_variants_build_executable_models() {
        let bytes = fixture_llama_gguf();
        let path = write_temp_gguf(&bytes);

        let model = LlamaGgufLoader::load_path(&path).unwrap();
        let q8 = LlamaGgufLoader::load_quantized_path(
            &path,
            crate::WeightQuantization::Q8,
            crate::WeightQuantization::Q8.default_block_size(),
        )
        .unwrap();
        let q4 = LlamaGgufLoader::load_quantized_path(
            &path,
            crate::WeightQuantization::Q4,
            crate::WeightQuantization::Q4.default_block_size(),
        )
        .unwrap();
        let _ = std::fs::remove_file(&path);

        let logits = model.forward_logits(&[1]).unwrap();
        let q8_logits = q8.forward_logits(&[1]).unwrap();
        let q4_logits = q4.forward_logits(&[1]).unwrap();

        assert!(matches!(
            &q8.weights().token_embedding,
            QuantizedEmbeddingWeight::FileBackedGguf(_)
        ));
        assert!(matches!(
            &q4.weights().layers[0].w_gate,
            QuantizedLinearWeight::FileBackedGguf(_)
        ));
        assert!(matches!(
            &q4.weights().layers[0].w_up,
            QuantizedLinearWeight::FileBackedGguf(_)
        ));
        assert!(matches!(
            &q4.weights().layers[0].w_down,
            QuantizedLinearWeight::FileBackedGguf(_)
        ));
        assert_eq!(logits.len(), model.config().vocab_size);
        assert_eq!(q8_logits.len(), q8.config().vocab_size);
        assert_eq!(q4_logits.len(), q4.config().vocab_size);
        assert!(logits.iter().all(|value| value.is_finite()));
        assert!(q8_logits.iter().all(|value| value.is_finite()));
        assert!(q4_logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn quantized_llama_model_runs_forward_from_loaded_gguf() {
        let bytes = fixture_llama_gguf();
        let model = LlamaGgufLoader::load_bytes(&bytes).unwrap();
        let q8 = crate::QuantizedLlamaModel::quantize(
            &model,
            crate::WeightQuantization::Q8,
            crate::WeightQuantization::Q8.default_block_size(),
        )
        .unwrap();
        let q4 = crate::QuantizedLlamaModel::quantize(
            &model,
            crate::WeightQuantization::Q4,
            crate::WeightQuantization::Q4.default_block_size(),
        )
        .unwrap();

        let q8_logits = q8.forward_logits(&[1]).unwrap();
        let q4_logits = q4.forward_logits(&[1]).unwrap();

        assert_eq!(q8_logits.len(), model.config().vocab_size);
        assert_eq!(q4_logits.len(), model.config().vocab_size);
        assert!(q8_logits.iter().all(|value| value.is_finite()));
        assert!(q4_logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn threaded_llama_forward_matches_serial_loaded_gguf() {
        let bytes = fixture_llama_gguf();
        let model = LlamaGgufLoader::load_bytes(&bytes).unwrap();
        let q8 = LlamaGgufLoader::load_quantized_bytes(
            &bytes,
            crate::WeightQuantization::Q8,
            crate::WeightQuantization::Q8.default_block_size(),
        )
        .unwrap();

        let serial = model.forward_logits(&[1]).unwrap();
        let threaded = model.forward_logits_with_threads(&[1], 4).unwrap();
        let q8_serial = q8.forward_logits(&[1]).unwrap();
        let q8_threaded = q8.forward_logits_with_threads(&[1], 4).unwrap();

        assert_close(&threaded, &serial, 1.0e-6);
        assert_close(&q8_threaded, &q8_serial, 1.0e-6);
    }

    #[test]
    fn quantized_kv_cache_matches_full_forward_loaded_gguf() {
        let bytes = fixture_llama_gguf();
        let model = LlamaGgufLoader::load_quantized_bytes(
            &bytes,
            crate::WeightQuantization::Q8,
            crate::WeightQuantization::Q8.default_block_size(),
        )
        .unwrap();
        let tokens = [1, 2, 3, 1];
        let full_logits = model.forward_logits(&tokens).unwrap();
        let mut cache = model.create_kv_cache();

        let prefill_logits = model.prefill(&tokens[..3], &mut cache).unwrap();
        let decode_logits = model.decode(tokens[3], &mut cache).unwrap();

        assert_eq!(prefill_logits.len(), model.config().vocab_size);
        assert_close(&decode_logits, &full_logits, 1.0e-4);
    }

    #[test]
    fn threaded_kv_cache_matches_threaded_full_forward_loaded_gguf() {
        let bytes = fixture_llama_gguf();
        let f32_model = LlamaGgufLoader::load_bytes(&bytes).unwrap();
        let q8_model = LlamaGgufLoader::load_quantized_bytes(
            &bytes,
            crate::WeightQuantization::Q8,
            crate::WeightQuantization::Q8.default_block_size(),
        )
        .unwrap();
        let tokens = [1, 2, 3, 1];
        let mut f32_cache = f32_model.create_kv_cache();
        let mut q8_cache = q8_model.create_kv_cache();

        let f32_full = f32_model.forward_logits_with_threads(&tokens, 4).unwrap();
        f32_model
            .prefill_with_threads(&tokens[..3], &mut f32_cache, 4)
            .unwrap();
        let f32_decode = f32_model
            .decode_with_threads(tokens[3], &mut f32_cache, 4)
            .unwrap();

        let q8_full = q8_model.forward_logits_with_threads(&tokens, 4).unwrap();
        q8_model
            .prefill_with_threads(&tokens[..3], &mut q8_cache, 4)
            .unwrap();
        let q8_decode = q8_model
            .decode_with_threads(tokens[3], &mut q8_cache, 4)
            .unwrap();

        assert_close(&f32_decode, &f32_full, 1.0e-4);
        assert_close(&q8_decode, &q8_full, 1.0e-4);
    }

    #[test]
    fn load_quantized_gguf_builds_model_without_f32_linear_load() {
        let bytes = fixture_llama_gguf();
        let q8 = LlamaGgufLoader::load_quantized_bytes(
            &bytes,
            crate::WeightQuantization::Q8,
            crate::WeightQuantization::Q8.default_block_size(),
        )
        .unwrap();
        let q4 = LlamaGgufLoader::load_quantized_bytes(
            &bytes,
            crate::WeightQuantization::Q4,
            crate::WeightQuantization::Q4.default_block_size(),
        )
        .unwrap();

        let q8_logits = q8.forward_logits(&[1]).unwrap();
        let q4_logits = q4.forward_logits(&[1]).unwrap();

        assert!(matches!(
            &q8.weights().token_embedding,
            QuantizedEmbeddingWeight::Q4(_)
        ));
        assert!(matches!(
            &q4.weights().token_embedding,
            QuantizedEmbeddingWeight::Q4(_)
        ));
        assert_eq!(q8_logits.len(), q8.config().vocab_size);
        assert_eq!(q4_logits.len(), q4.config().vocab_size);
        assert!(q8_logits.iter().all(|value| value.is_finite()));
        assert!(q4_logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn loader_reports_missing_tensor_name() {
        let mut bytes = fixture_llama_gguf();
        replace_ascii(&mut bytes, b"output_norm.weight", b"badput_norm.weight");

        let error = LlamaGgufLoader::load_bytes(&bytes).unwrap_err();

        assert!(error.to_string().contains("output_norm.weight"));
    }

    fn fixture_llama_gguf() -> Vec<u8> {
        let config = FixtureConfig {
            vocab: 4,
            hidden: 4,
            intermediate: 6,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            context: 8,
        };
        let tensors = fixture_tensors(config);
        let mut bytes = Vec::new();

        bytes.extend_from_slice(b"GGUF");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, tensors.len() as u64);
        push_u64(&mut bytes, 14);

        push_string_metadata(&mut bytes, "general.architecture", "llama");
        push_string_metadata(&mut bytes, "general.name", "tiny-llama-gguf");
        push_string_metadata(&mut bytes, "tokenizer.ggml.model", "llama");
        push_string_array_metadata(
            &mut bytes,
            "tokenizer.ggml.tokens",
            &["<unk>", "<bos>", "<eos>", "hello"],
        );
        push_u32_metadata(&mut bytes, "tokenizer.ggml.bos_token_id", 1);
        push_u32_metadata(&mut bytes, "tokenizer.ggml.eos_token_id", 2);
        push_u32_metadata(&mut bytes, "llama.context_length", config.context as u32);
        push_u32_metadata(&mut bytes, "llama.embedding_length", config.hidden as u32);
        push_u32_metadata(
            &mut bytes,
            "llama.feed_forward_length",
            config.intermediate as u32,
        );
        push_u32_metadata(&mut bytes, "llama.block_count", config.layers as u32);
        push_u32_metadata(
            &mut bytes,
            "llama.attention.head_count",
            config.heads as u32,
        );
        push_u32_metadata(
            &mut bytes,
            "llama.attention.head_count_kv",
            config.kv_heads as u32,
        );
        push_f32_metadata(&mut bytes, "llama.rope.freq_base", 10_000.0);
        push_f32_metadata(&mut bytes, "llama.attention.layer_norm_rms_epsilon", 1.0e-5);

        let mut relative_offset = 0u64;
        for tensor in &tensors {
            push_string(&mut bytes, tensor.name);
            push_u32(&mut bytes, tensor.gguf_shape.len() as u32);
            for dim in &tensor.gguf_shape {
                push_u64(&mut bytes, *dim as u64);
            }
            push_u32(&mut bytes, tensor.ggml_type);
            push_u64(&mut bytes, relative_offset);
            relative_offset += tensor.byte_len() as u64;
        }

        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }

        for tensor in &tensors {
            tensor.push_data(&mut bytes);
        }

        bytes
    }

    fn write_temp_gguf(bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ferrum-model-loader-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn fixture_tensors(config: FixtureConfig) -> Vec<FixtureTensor> {
        let hidden = config.hidden;
        let kv_width = config.kv_heads * (config.hidden / config.heads);
        vec![
            q4_tensor(
                "token_embd.weight",
                vec![hidden, config.vocab],
                pattern(config.vocab * hidden, 0.1, -0.2),
            ),
            f32_tensor("output_norm.weight", vec![hidden], vec![1.0; hidden]),
            f32_tensor(
                "output.weight",
                vec![hidden, config.vocab],
                pattern(config.vocab * hidden, 0.05, -0.1),
            ),
            f32_tensor("blk.0.attn_norm.weight", vec![hidden], vec![1.0; hidden]),
            q8_tensor(
                "blk.0.attn_q.weight",
                vec![hidden, hidden],
                q8_fixture_values(hidden * hidden),
            ),
            f32_tensor(
                "blk.0.attn_k.weight",
                vec![hidden, kv_width],
                pattern(kv_width * hidden, 0.03, 0.01),
            ),
            f32_tensor(
                "blk.0.attn_v.weight",
                vec![hidden, kv_width],
                pattern(kv_width * hidden, -0.02, 0.02),
            ),
            q4_tensor(
                "blk.0.attn_output.weight",
                vec![hidden, hidden],
                q4_fixture_values(hidden * hidden),
            ),
            f32_tensor("blk.0.ffn_norm.weight", vec![hidden], vec![1.0; hidden]),
            q4_tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden, config.intermediate],
                q4_fixture_values(config.intermediate * hidden),
            ),
            q4_tensor(
                "blk.0.ffn_up.weight",
                vec![hidden, config.intermediate],
                q4_fixture_values(config.intermediate * hidden),
            ),
            q4_tensor(
                "blk.0.ffn_down.weight",
                vec![config.intermediate, hidden],
                q4_fixture_values(hidden * config.intermediate),
            ),
        ]
    }

    #[derive(Debug, Clone, Copy)]
    struct FixtureConfig {
        vocab: usize,
        hidden: usize,
        intermediate: usize,
        layers: usize,
        heads: usize,
        kv_heads: usize,
        context: usize,
    }

    #[derive(Debug, Clone)]
    struct FixtureTensor {
        name: &'static str,
        gguf_shape: Vec<usize>,
        ggml_type: u32,
        values: Vec<f32>,
    }

    impl FixtureTensor {
        fn byte_len(&self) -> usize {
            match self.ggml_type {
                0 => self.values.len() * 4,
                1 => self.values.len() * 2,
                2 => self.values.len().div_ceil(32) * 18,
                8 => self.values.len().div_ceil(32) * 34,
                _ => unreachable!("fixture only uses F32/F16/Q4_0/Q8_0"),
            }
        }

        fn push_data(&self, bytes: &mut Vec<u8>) {
            match self.ggml_type {
                0 => {
                    for value in &self.values {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                1 => {
                    for value in &self.values {
                        bytes.extend_from_slice(&f32_to_fixture_f16(*value).to_le_bytes());
                    }
                }
                2 => push_q4_0_fixture_data(bytes, &self.values),
                8 => push_q8_0_fixture_data(bytes, &self.values),
                _ => unreachable!("fixture only uses F32/F16/Q4_0/Q8_0"),
            }
        }
    }

    fn f32_tensor(name: &'static str, gguf_shape: Vec<usize>, values: Vec<f32>) -> FixtureTensor {
        FixtureTensor {
            name,
            gguf_shape,
            ggml_type: 0,
            values,
        }
    }

    fn q4_tensor(name: &'static str, gguf_shape: Vec<usize>, values: Vec<f32>) -> FixtureTensor {
        FixtureTensor {
            name,
            gguf_shape,
            ggml_type: 2,
            values,
        }
    }

    fn q8_tensor(name: &'static str, gguf_shape: Vec<usize>, values: Vec<f32>) -> FixtureTensor {
        FixtureTensor {
            name,
            gguf_shape,
            ggml_type: 8,
            values,
        }
    }

    fn pattern(len: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let centered = (index % 7) as f32 - 3.0;
                offset + centered * scale
            })
            .collect()
    }

    fn q8_fixture_values(len: usize) -> Vec<f32> {
        (0..len)
            .map(|index| (index as i32 - 16) as f32 * 0.5)
            .collect()
    }

    fn q4_fixture_values(len: usize) -> Vec<f32> {
        (0..len)
            .map(|index| (7 - (index % 8) as i32) as f32 * 0.5)
            .collect()
    }

    fn push_q8_0_fixture_data(bytes: &mut Vec<u8>, values: &[f32]) {
        for chunk in values.chunks(32) {
            bytes.extend_from_slice(&f32_to_fixture_f16(0.5).to_le_bytes());
            for index in 0..32 {
                let value = chunk.get(index).copied().unwrap_or(0.0);
                bytes.push((value / 0.5).round() as i8 as u8);
            }
        }
    }

    fn push_q4_0_fixture_data(bytes: &mut Vec<u8>, values: &[f32]) {
        for chunk in values.chunks(32) {
            bytes.extend_from_slice(&f32_to_fixture_f16(0.5).to_le_bytes());
            for pair_index in 0..16 {
                let first = encode_q4_0_fixture_nibble(chunk.get(pair_index * 2).copied());
                let second = encode_q4_0_fixture_nibble(chunk.get(pair_index * 2 + 1).copied());
                bytes.push(first | (second << 4));
            }
        }
    }

    fn encode_q4_0_fixture_nibble(value: Option<f32>) -> u8 {
        let quantized = value.map(|value| (value / 0.5).round() as i32).unwrap_or(0);
        (quantized + 8).clamp(0, 15) as u8
    }

    fn q6_k_fixture_block(quantized: &[i8; 256], scales: &[i8; 16], delta: u16) -> Vec<u8> {
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for (local_index, value) in quantized.iter().enumerate() {
            let encoded = (i16::from(*value) + 32).clamp(0, 63) as u8;
            set_q6_k_low_nibble(&mut ql, local_index, encoded & 0x0f);
            set_q6_k_high_bits(&mut qh, local_index, encoded >> 4);
        }

        let mut bytes = Vec::with_capacity(210);
        bytes.extend_from_slice(&ql);
        bytes.extend_from_slice(&qh);
        bytes.extend(scales.iter().map(|scale| *scale as u8));
        bytes.extend_from_slice(&delta.to_le_bytes());
        bytes
    }

    fn q6_k_fixture_weight_bytes() -> Vec<u8> {
        let mut bytes = Vec::new();
        for block_index in 0..2 {
            let mut quantized = [0i8; 256];
            for (index, value) in quantized.iter_mut().enumerate() {
                *value = ((index * 7 + block_index * 13) % 64) as i8 - 32;
            }
            let mut scales = [1i8; 16];
            for (index, scale) in scales.iter_mut().enumerate() {
                let value = ((index + block_index) % 7) as i8 - 3;
                *scale = if value == 0 { 2 } else { value };
            }
            bytes.extend(q6_k_fixture_block(
                &quantized,
                &scales,
                f32_to_fixture_f16(0.5),
            ));
        }
        bytes
    }

    fn set_q6_k_low_nibble(ql: &mut [u8; 128], local_index: usize, nibble: u8) {
        let group = local_index / 32;
        let offset = local_index % 32;
        let byte_index = match group {
            0 | 2 => offset,
            1 | 3 => 32 + offset,
            4 | 6 => 64 + offset,
            5 | 7 => 96 + offset,
            _ => unreachable!("Q6_K local index is always below 256"),
        };
        if matches!(group, 0 | 1 | 4 | 5) {
            ql[byte_index] = (ql[byte_index] & 0xf0) | nibble;
        } else {
            ql[byte_index] = (ql[byte_index] & 0x0f) | (nibble << 4);
        }
    }

    fn set_q6_k_high_bits(qh: &mut [u8; 64], local_index: usize, high_bits: u8) {
        let group = local_index / 32;
        let offset = local_index % 32;
        let byte_index = if group < 4 { offset } else { 32 + offset };
        let shift = (group % 4) * 2;
        qh[byte_index] |= high_bits << shift;
    }

    fn f32_to_fixture_f16(value: f32) -> u16 {
        match value {
            0.0 => 0x0000,
            0.5 => 0x3800,
            1.0 => 0x3c00,
            -2.0 => 0xc000,
            _ => {
                let scaled = (value * 16.0).round() / 16.0;
                if scaled == 0.0 {
                    0x0000
                } else {
                    let sign = if scaled.is_sign_negative() { 0x8000 } else { 0 };
                    let abs = scaled.abs();
                    let exponent = abs.log2().floor() as i32;
                    let mantissa = ((abs / 2.0_f32.powi(exponent) - 1.0) * 1024.0).round() as u16;
                    sign | (((exponent + 15) as u16) << 10) | (mantissa & 0x03ff)
                }
            }
        }
    }

    fn replace_ascii(bytes: &mut [u8], from: &[u8], to: &[u8]) {
        assert_eq!(from.len(), to.len());
        let index = bytes
            .windows(from.len())
            .position(|window| window == from)
            .expect("fixture string exists");
        bytes[index..index + from.len()].copy_from_slice(to);
    }

    fn push_string_metadata(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_string(bytes, key);
        push_u32(bytes, 8);
        push_string(bytes, value);
    }

    fn push_string_array_metadata(bytes: &mut Vec<u8>, key: &str, values: &[&str]) {
        push_string(bytes, key);
        push_u32(bytes, 9);
        push_u32(bytes, 8);
        push_u64(bytes, values.len() as u64);
        for value in values {
            push_string(bytes, value);
        }
    }

    fn push_u32_metadata(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_string(bytes, key);
        push_u32(bytes, 4);
        push_u32(bytes, value);
    }

    fn push_f32_metadata(bytes: &mut Vec<u8>, key: &str, value: f32) {
        push_string(bytes, key);
        push_u32(bytes, 6);
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);
        bytes.extend_from_slice(value.as_bytes());
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    trait LlamaWeightsTestExt {
        fn w_q_value_for_test(&self) -> f32;
    }

    impl LlamaWeightsTestExt for LlamaModelWeights {
        fn w_q_value_for_test(&self) -> f32 {
            self.layers[0].w_q.as_slice()[1]
        }
    }
}
