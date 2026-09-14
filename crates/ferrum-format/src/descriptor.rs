use crate::{FormatError, FormatResult, GgmlType, GgufFile, GgufTensorInfo, GgufValue};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct ModelDescriptor {
    pub format_version: u32,
    pub architecture: Architecture,
    pub metadata: ModelMetadata,
    pub tokenizer: TokenizerDescriptor,
    pub tensors: Vec<TensorDescriptor>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen35,
    Mistral,
    Custom(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelMetadata {
    pub name: String,
    pub context_length: usize,
    pub embedding_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub rms_norm_epsilon: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerDescriptor {
    pub kind: TokenizerKind,
    pub vocab_size: usize,
    pub bos_token_id: Option<usize>,
    pub eos_token_id: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerKind {
    Ggml,
    Other(String),
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: TensorDType,
    pub quantization: Option<QuantizationType>,
    pub offset: u64,
    pub byte_length: Option<u64>,
    pub alignment: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    F32,
    F16,
    Quantized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationType {
    Q4_0,
    Q6K,
    Q8_0,
    Ggml(u32),
}

impl ModelDescriptor {
    pub fn from_gguf(gguf: &GgufFile) -> FormatResult<Self> {
        let architecture = architecture_from_metadata(gguf)?;
        let tokenizer = tokenizer_from_metadata(gguf)?;
        let metadata = metadata_from_gguf(gguf, tokenizer.vocab_size)?;
        let alignment = usize::try_from(gguf.alignment)
            .map_err(|_| FormatError::IntegerOverflow("GGUF alignment does not fit usize"))?;
        let tensors = gguf
            .tensors
            .iter()
            .map(|tensor| tensor_descriptor(tensor, alignment))
            .collect::<FormatResult<Vec<_>>>()?;

        Ok(Self {
            format_version: gguf.version,
            architecture,
            metadata,
            tokenizer,
            tensors,
        })
    }
}

impl fmt::Display for Architecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Llama => f.write_str("llama"),
            Self::Qwen2 => f.write_str("qwen2"),
            Self::Qwen35 => f.write_str("qwen35"),
            Self::Mistral => f.write_str("mistral"),
            Self::Custom(value) => f.write_str(value),
        }
    }
}

impl fmt::Display for TokenizerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ggml => f.write_str("ggml"),
            Self::Other(value) => f.write_str(value),
            Self::Unknown => f.write_str("unknown"),
        }
    }
}

impl fmt::Display for TensorDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => f.write_str("F32"),
            Self::F16 => f.write_str("F16"),
            Self::Quantized => f.write_str("quantized"),
        }
    }
}

impl fmt::Display for QuantizationType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Q4_0 => f.write_str("Q4_0"),
            Self::Q6K => f.write_str("Q6_K"),
            Self::Q8_0 => f.write_str("Q8_0"),
            Self::Ggml(value) => write!(f, "GGML_TYPE_{value}"),
        }
    }
}

fn architecture_from_metadata(gguf: &GgufFile) -> FormatResult<Architecture> {
    let architecture = required_string(gguf, "general.architecture")?.to_ascii_lowercase();
    Ok(match architecture.as_str() {
        "llama" => Architecture::Llama,
        "qwen2" => Architecture::Qwen2,
        "qwen35" => Architecture::Qwen35,
        "mistral" => Architecture::Mistral,
        _ => Architecture::Custom(architecture),
    })
}

fn metadata_from_gguf(gguf: &GgufFile, tokenizer_vocab_size: usize) -> FormatResult<ModelMetadata> {
    let architecture_prefix = required_string(gguf, "general.architecture")?.to_ascii_lowercase();
    let name = optional_string(gguf, "general.name")?.unwrap_or_else(|| "unknown".to_owned());
    let context_length = required_usize(gguf, &format!("{architecture_prefix}.context_length"))?;
    let embedding_size = required_usize(gguf, &format!("{architecture_prefix}.embedding_length"))?;
    let intermediate_size =
        required_usize(gguf, &format!("{architecture_prefix}.feed_forward_length"))?;
    let num_layers = required_usize(gguf, &format!("{architecture_prefix}.block_count"))?;
    let num_attention_heads =
        required_usize(gguf, &format!("{architecture_prefix}.attention.head_count"))?;
    let num_kv_heads = optional_usize(
        gguf,
        &format!("{architecture_prefix}.attention.head_count_kv"),
    )?
    .unwrap_or(num_attention_heads);
    let vocab_size = optional_usize(gguf, &format!("{architecture_prefix}.vocab_size"))?
        .unwrap_or(tokenizer_vocab_size);
    let rope_theta =
        optional_f32(gguf, &format!("{architecture_prefix}.rope.freq_base"))?.unwrap_or(10_000.0);
    let rms_norm_epsilon = required_f32(
        gguf,
        &format!("{architecture_prefix}.attention.layer_norm_rms_epsilon"),
    )?;

    Ok(ModelMetadata {
        name,
        context_length,
        embedding_size,
        hidden_size: embedding_size,
        intermediate_size,
        num_layers,
        num_attention_heads,
        num_kv_heads,
        vocab_size,
        rope_theta,
        rms_norm_epsilon,
    })
}

fn tokenizer_from_metadata(gguf: &GgufFile) -> FormatResult<TokenizerDescriptor> {
    let kind = match optional_string(gguf, "tokenizer.ggml.model")? {
        Some(value)
            if value.eq_ignore_ascii_case("llama") || value.eq_ignore_ascii_case("gpt2") =>
        {
            TokenizerKind::Ggml
        }
        Some(value) => TokenizerKind::Other(value),
        None => TokenizerKind::Unknown,
    };
    let vocab_size = tokenizer_vocab_size(gguf)?;

    Ok(TokenizerDescriptor {
        kind,
        vocab_size,
        bos_token_id: optional_usize(gguf, "tokenizer.ggml.bos_token_id")?,
        eos_token_id: optional_usize(gguf, "tokenizer.ggml.eos_token_id")?,
    })
}

fn tokenizer_vocab_size(gguf: &GgufFile) -> FormatResult<usize> {
    let Some(value) = gguf.metadata_value("tokenizer.ggml.tokens") else {
        return optional_usize(gguf, "llama.vocab_size")?.ok_or_else(|| {
            FormatError::InvalidFormat(
                "missing GGUF metadata key: tokenizer.ggml.tokens".to_owned(),
            )
        });
    };

    match value {
        GgufValue::Array { values, .. } => Ok(values.len()),
        other => Err(invalid_metadata_type(
            "tokenizer.ggml.tokens",
            "array",
            other,
        )),
    }
}

fn tensor_descriptor(tensor: &GgufTensorInfo, alignment: usize) -> FormatResult<TensorDescriptor> {
    let shape = tensor
        .shape
        .iter()
        .map(|dim| {
            usize::try_from(*dim)
                .map_err(|_| FormatError::IntegerOverflow("tensor dimension does not fit usize"))
        })
        .collect::<FormatResult<Vec<_>>>()?;
    let (dtype, quantization) = tensor_dtype(tensor.tensor_type);

    Ok(TensorDescriptor {
        name: tensor.name.clone(),
        shape,
        dtype,
        quantization,
        offset: tensor.absolute_offset,
        byte_length: tensor.byte_len,
        alignment,
    })
}

fn tensor_dtype(tensor_type: GgmlType) -> (TensorDType, Option<QuantizationType>) {
    match tensor_type {
        GgmlType::F32 => (TensorDType::F32, None),
        GgmlType::F16 => (TensorDType::F16, None),
        GgmlType::Q4_0 => (TensorDType::Quantized, Some(QuantizationType::Q4_0)),
        GgmlType::Q6K => (TensorDType::Quantized, Some(QuantizationType::Q6K)),
        GgmlType::Q8_0 => (TensorDType::Quantized, Some(QuantizationType::Q8_0)),
        GgmlType::Other(value) => (TensorDType::Quantized, Some(QuantizationType::Ggml(value))),
    }
}

fn required_string(gguf: &GgufFile, key: &str) -> FormatResult<String> {
    optional_string(gguf, key)?.ok_or_else(|| missing_metadata(key))
}

fn optional_string(gguf: &GgufFile, key: &str) -> FormatResult<Option<String>> {
    let Some(value) = gguf.metadata_value(key) else {
        return Ok(None);
    };

    match value {
        GgufValue::String(value) => Ok(Some(value.clone())),
        other => Err(invalid_metadata_type(key, "string", other)),
    }
}

fn required_usize(gguf: &GgufFile, key: &str) -> FormatResult<usize> {
    optional_usize(gguf, key)?.ok_or_else(|| missing_metadata(key))
}

fn optional_usize(gguf: &GgufFile, key: &str) -> FormatResult<Option<usize>> {
    let Some(value) = gguf.metadata_value(key) else {
        return Ok(None);
    };

    let value = match value {
        GgufValue::U8(value) => u64::from(*value),
        GgufValue::U16(value) => u64::from(*value),
        GgufValue::U32(value) => u64::from(*value),
        GgufValue::U64(value) => *value,
        other => return Err(invalid_metadata_type(key, "unsigned integer", other)),
    };

    usize::try_from(value)
        .map(Some)
        .map_err(|_| FormatError::IntegerOverflow("metadata value does not fit usize"))
}

fn required_f32(gguf: &GgufFile, key: &str) -> FormatResult<f32> {
    optional_f32(gguf, key)?.ok_or_else(|| missing_metadata(key))
}

fn optional_f32(gguf: &GgufFile, key: &str) -> FormatResult<Option<f32>> {
    let Some(value) = gguf.metadata_value(key) else {
        return Ok(None);
    };

    match value {
        GgufValue::F32(value) => Ok(Some(*value)),
        other => Err(invalid_metadata_type(key, "f32", other)),
    }
}

fn missing_metadata(key: &str) -> FormatError {
    FormatError::InvalidFormat(format!("missing GGUF metadata key: {key}"))
}

fn invalid_metadata_type(key: &str, expected: &str, actual: &GgufValue) -> FormatError {
    FormatError::InvalidFormat(format!(
        "GGUF metadata key {key} must be {expected}, got {actual:?}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GgufMetadata, GgufValueType};

    #[test]
    fn descriptor_maps_llama_metadata_and_tensors() {
        let gguf = llama_fixture();

        let descriptor = ModelDescriptor::from_gguf(&gguf).unwrap();

        assert_eq!(descriptor.format_version, 3);
        assert_eq!(descriptor.architecture, Architecture::Llama);
        assert_eq!(descriptor.metadata.name, "tiny-llama");
        assert_eq!(descriptor.metadata.context_length, 128);
        assert_eq!(descriptor.metadata.embedding_size, 16);
        assert_eq!(descriptor.metadata.hidden_size, 16);
        assert_eq!(descriptor.metadata.intermediate_size, 32);
        assert_eq!(descriptor.metadata.num_layers, 2);
        assert_eq!(descriptor.metadata.num_attention_heads, 4);
        assert_eq!(descriptor.metadata.num_kv_heads, 2);
        assert_eq!(descriptor.metadata.vocab_size, 3);
        assert_eq!(descriptor.metadata.rope_theta, 10_000.0);
        assert_eq!(descriptor.metadata.rms_norm_epsilon, 1.0e-5);
        assert_eq!(descriptor.tokenizer.kind, TokenizerKind::Ggml);
        assert_eq!(descriptor.tokenizer.bos_token_id, Some(1));
        assert_eq!(descriptor.tokenizer.eos_token_id, Some(2));
        assert_eq!(descriptor.tensors.len(), 2);
        assert_eq!(descriptor.tensors[0].name, "token_embd.weight");
        assert_eq!(descriptor.tensors[0].shape, vec![3, 16]);
        assert_eq!(descriptor.tensors[0].dtype, TensorDType::F16);
        assert_eq!(descriptor.tensors[0].quantization, None);
        assert_eq!(descriptor.tensors[1].dtype, TensorDType::Quantized);
        assert_eq!(
            descriptor.tensors[1].quantization,
            Some(QuantizationType::Q8_0)
        );
        assert_eq!(descriptor.tensors[1].byte_length, Some(272));
    }

    #[test]
    fn descriptor_rejects_missing_architecture() {
        let mut gguf = llama_fixture();
        gguf.metadata
            .retain(|metadata| metadata.key != "general.architecture");

        let error = ModelDescriptor::from_gguf(&gguf).unwrap_err();

        assert!(error.to_string().contains("general.architecture"));
    }

    #[test]
    fn descriptor_maps_qwen35_architecture() {
        let gguf = GgufFile {
            version: 3,
            metadata: vec![string_metadata("general.architecture", "qwen35")],
            tensors: Vec::new(),
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: 1024,
        };

        assert_eq!(
            architecture_from_metadata(&gguf).unwrap(),
            Architecture::Qwen35
        );
        assert_eq!(Architecture::Qwen35.to_string(), "qwen35");
    }

    #[test]
    fn descriptor_maps_q6_k_tensor_dtype() {
        assert_eq!(
            tensor_dtype(GgmlType::Q6K),
            (TensorDType::Quantized, Some(QuantizationType::Q6K))
        );
        assert_eq!(QuantizationType::Q6K.to_string(), "Q6_K");
    }

    fn llama_fixture() -> GgufFile {
        GgufFile {
            version: 3,
            metadata: vec![
                string_metadata("general.architecture", "llama"),
                string_metadata("general.name", "tiny-llama"),
                string_metadata("tokenizer.ggml.model", "llama"),
                array_metadata(
                    "tokenizer.ggml.tokens",
                    GgufValueType::String,
                    vec![
                        GgufValue::String("<unk>".to_owned()),
                        GgufValue::String("<bos>".to_owned()),
                        GgufValue::String("<eos>".to_owned()),
                    ],
                ),
                u32_metadata("tokenizer.ggml.bos_token_id", 1),
                u32_metadata("tokenizer.ggml.eos_token_id", 2),
                u32_metadata("llama.context_length", 128),
                u32_metadata("llama.embedding_length", 16),
                u32_metadata("llama.feed_forward_length", 32),
                u32_metadata("llama.block_count", 2),
                u32_metadata("llama.attention.head_count", 4),
                u32_metadata("llama.attention.head_count_kv", 2),
                f32_metadata("llama.rope.freq_base", 10_000.0),
                f32_metadata("llama.attention.layer_norm_rms_epsilon", 1.0e-5),
            ],
            tensors: vec![
                GgufTensorInfo {
                    name: "token_embd.weight".to_owned(),
                    shape: vec![3, 16],
                    tensor_type: GgmlType::F16,
                    relative_offset: 0,
                    absolute_offset: 1024,
                    byte_len: Some(96),
                },
                GgufTensorInfo {
                    name: "blk.0.attn_q.weight".to_owned(),
                    shape: vec![16, 16],
                    tensor_type: GgmlType::Q8_0,
                    relative_offset: 96,
                    absolute_offset: 1120,
                    byte_len: Some(272),
                },
            ],
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: 2048,
        }
    }

    fn string_metadata(key: &str, value: &str) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::String(value.to_owned()),
        }
    }

    fn u32_metadata(key: &str, value: u32) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::U32(value),
        }
    }

    fn f32_metadata(key: &str, value: f32) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::F32(value),
        }
    }

    fn array_metadata(
        key: &str,
        element_type: GgufValueType,
        values: Vec<GgufValue>,
    ) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::Array {
                element_type,
                values,
            },
        }
    }
}
