use crate::{FormatError, FormatResult};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const SUPPORTED_VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: Vec<GgufMetadata>,
    pub tensors: Vec<GgufTensorInfo>,
    pub alignment: u64,
    pub tensor_data_offset: u64,
    pub file_len: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufMetadata {
    pub key: String,
    pub value: GgufValue,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub tensor_type: GgmlType,
    pub relative_offset: u64,
    pub absolute_offset: u64,
    pub byte_len: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array {
        element_type: GgufValueType,
        values: Vec<GgufValue>,
    },
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q6K,
    Q8_0,
    Other(u32),
}

impl GgufFile {
    pub fn read_path(path: impl AsRef<Path>) -> FormatResult<Self> {
        const READ_CHUNK_BYTES: usize = 1024 * 1024;

        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut bytes = Vec::new();
        let mut chunk = vec![0u8; READ_CHUNK_BYTES];

        loop {
            let read = file.read(&mut chunk)?;
            if read == 0 {
                return Self::read_bytes_with_file_len(&bytes, file_len);
            }

            bytes.extend_from_slice(&chunk[..read]);
            match Self::read_bytes_with_file_len(&bytes, file_len) {
                Ok(gguf) => return Ok(gguf),
                Err(FormatError::UnexpectedEof { .. }) => continue,
                Err(error) => return Err(error),
            }
        }
    }

    pub fn read_bytes(bytes: &[u8]) -> FormatResult<Self> {
        let file_len = u64::try_from(bytes.len())
            .map_err(|_| FormatError::IntegerOverflow("file length does not fit u64"))?;
        Self::read_bytes_with_file_len(bytes, file_len)
    }

    fn read_bytes_with_file_len(bytes: &[u8], file_len: u64) -> FormatResult<Self> {
        let mut reader = Reader::new(bytes);

        let magic = reader.read_array::<4>()?;
        if magic != GGUF_MAGIC {
            return Err(FormatError::InvalidMagic { actual: magic });
        }

        let version = reader.read_u32()?;
        if version != SUPPORTED_VERSION {
            return Err(FormatError::UnsupportedVersion(version));
        }

        let tensor_count = reader.read_u64()?;
        let metadata_count = reader.read_u64()?;
        let metadata_capacity = usize::try_from(metadata_count)
            .map_err(|_| FormatError::IntegerOverflow("metadata count does not fit usize"))?;
        let tensor_capacity = usize::try_from(tensor_count)
            .map_err(|_| FormatError::IntegerOverflow("tensor count does not fit usize"))?;

        let mut metadata = Vec::with_capacity(metadata_capacity);
        for _ in 0..metadata_count {
            metadata.push(read_metadata(&mut reader)?);
        }

        let alignment = metadata_alignment(&metadata)?;
        let mut tensors = Vec::with_capacity(tensor_capacity);
        for _ in 0..tensor_count {
            tensors.push(read_tensor_info(&mut reader)?);
        }

        let tensor_data_offset = align_up(reader.offset_u64()?, alignment)?;

        for tensor in &mut tensors {
            tensor.absolute_offset = tensor_data_offset
                .checked_add(tensor.relative_offset)
                .ok_or(FormatError::IntegerOverflow("tensor absolute offset"))?;

            if let Some(byte_len) = tensor.byte_len {
                let tensor_end = tensor
                    .absolute_offset
                    .checked_add(byte_len)
                    .ok_or(FormatError::IntegerOverflow("tensor byte range"))?;
                if tensor_end > file_len {
                    return Err(FormatError::InvalidFormat(format!(
                        "tensor {} range {}..{} exceeds file length {}",
                        tensor.name, tensor.absolute_offset, tensor_end, file_len
                    )));
                }
            }
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            tensor_data_offset,
            file_len,
        })
    }

    pub fn metadata_value(&self, key: &str) -> Option<&GgufValue> {
        self.metadata
            .iter()
            .find(|metadata| metadata.key == key)
            .map(|metadata| &metadata.value)
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }
}

impl GgufTensorInfo {
    pub fn element_count(&self) -> FormatResult<u64> {
        self.shape.iter().try_fold(1u64, |acc, dim| {
            acc.checked_mul(*dim)
                .ok_or(FormatError::IntegerOverflow("tensor element count"))
        })
    }
}

impl GgmlType {
    fn from_u32(value: u32) -> Self {
        match value {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            14 => Self::Q6K,
            8 => Self::Q8_0,
            other => Self::Other(other),
        }
    }

    fn byte_len(self, element_count: u64) -> FormatResult<Option<u64>> {
        match self {
            Self::F32 => element_count
                .checked_mul(4)
                .map(Some)
                .ok_or(FormatError::IntegerOverflow("tensor byte length")),
            Self::F16 => element_count
                .checked_mul(2)
                .map(Some)
                .ok_or(FormatError::IntegerOverflow("tensor byte length")),
            Self::Q4_0 => ggml_block_byte_len(element_count, 32, 18).map(Some),
            Self::Q6K => ggml_block_byte_len(element_count, 256, 210).map(Some),
            Self::Q8_0 => ggml_block_byte_len(element_count, 32, 34).map(Some),
            Self::Other(_) => Ok(None),
        }
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => f.write_str("F32"),
            Self::F16 => f.write_str("F16"),
            Self::Q4_0 => f.write_str("Q4_0"),
            Self::Q6K => f.write_str("Q6_K"),
            Self::Q8_0 => f.write_str("Q8_0"),
            Self::Other(value) => write!(f, "GGML_TYPE_{value}"),
        }
    }
}

fn ggml_block_byte_len(
    element_count: u64,
    block_size: u64,
    block_byte_size: u64,
) -> FormatResult<u64> {
    let blocks = element_count
        .checked_add(block_size - 1)
        .ok_or(FormatError::IntegerOverflow("quantized tensor block count"))?
        / block_size;
    blocks
        .checked_mul(block_byte_size)
        .ok_or(FormatError::IntegerOverflow("quantized tensor byte length"))
}

impl GgufValueType {
    fn from_u32(value: u32) -> FormatResult<Self> {
        match value {
            0 => Ok(Self::U8),
            1 => Ok(Self::I8),
            2 => Ok(Self::U16),
            3 => Ok(Self::I16),
            4 => Ok(Self::U32),
            5 => Ok(Self::I32),
            6 => Ok(Self::F32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::U64),
            11 => Ok(Self::I64),
            12 => Ok(Self::F64),
            other => Err(FormatError::InvalidValueType(other)),
        }
    }
}

impl fmt::Display for GgufValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::U8(value) => write!(f, "{value}"),
            Self::I8(value) => write!(f, "{value}"),
            Self::U16(value) => write!(f, "{value}"),
            Self::I16(value) => write!(f, "{value}"),
            Self::U32(value) => write!(f, "{value}"),
            Self::I32(value) => write!(f, "{value}"),
            Self::F32(value) => write!(f, "{value}"),
            Self::Bool(value) => write!(f, "{value}"),
            Self::String(value) => f.write_str(value),
            Self::Array { values, .. } => write!(f, "array[{}]", values.len()),
            Self::U64(value) => write!(f, "{value}"),
            Self::I64(value) => write!(f, "{value}"),
            Self::F64(value) => write!(f, "{value}"),
        }
    }
}

fn read_metadata(reader: &mut Reader<'_>) -> FormatResult<GgufMetadata> {
    let key = reader.read_string()?;
    let value_type = GgufValueType::from_u32(reader.read_u32()?)?;
    let value = read_value(reader, value_type)?;

    Ok(GgufMetadata { key, value })
}

fn read_tensor_info(reader: &mut Reader<'_>) -> FormatResult<GgufTensorInfo> {
    let name = reader.read_string()?;
    let dims_len = reader.read_u32()?;
    let dims_capacity = usize::try_from(dims_len)
        .map_err(|_| FormatError::IntegerOverflow("tensor rank does not fit usize"))?;
    let mut shape = Vec::with_capacity(dims_capacity);
    for _ in 0..dims_len {
        let dim = reader.read_u64()?;
        if dim == 0 {
            return Err(FormatError::InvalidFormat(format!(
                "tensor {name} has zero dimension"
            )));
        }
        shape.push(dim);
    }

    if shape.is_empty() {
        return Err(FormatError::InvalidFormat(format!(
            "tensor {name} has rank zero"
        )));
    }

    let tensor_type = GgmlType::from_u32(reader.read_u32()?);
    let relative_offset = reader.read_u64()?;
    let element_count = shape.iter().try_fold(1u64, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or(FormatError::IntegerOverflow("tensor element count"))
    })?;
    let byte_len = tensor_type.byte_len(element_count)?;

    Ok(GgufTensorInfo {
        name,
        shape,
        tensor_type,
        relative_offset,
        absolute_offset: 0,
        byte_len,
    })
}

fn read_value(reader: &mut Reader<'_>, value_type: GgufValueType) -> FormatResult<GgufValue> {
    match value_type {
        GgufValueType::U8 => Ok(GgufValue::U8(reader.read_u8()?)),
        GgufValueType::I8 => Ok(GgufValue::I8(reader.read_i8()?)),
        GgufValueType::U16 => Ok(GgufValue::U16(reader.read_u16()?)),
        GgufValueType::I16 => Ok(GgufValue::I16(reader.read_i16()?)),
        GgufValueType::U32 => Ok(GgufValue::U32(reader.read_u32()?)),
        GgufValueType::I32 => Ok(GgufValue::I32(reader.read_i32()?)),
        GgufValueType::F32 => Ok(GgufValue::F32(reader.read_f32()?)),
        GgufValueType::Bool => Ok(GgufValue::Bool(reader.read_u8()? != 0)),
        GgufValueType::String => Ok(GgufValue::String(reader.read_string()?)),
        GgufValueType::Array => read_array_value(reader),
        GgufValueType::U64 => Ok(GgufValue::U64(reader.read_u64()?)),
        GgufValueType::I64 => Ok(GgufValue::I64(reader.read_i64()?)),
        GgufValueType::F64 => Ok(GgufValue::F64(reader.read_f64()?)),
    }
}

fn read_array_value(reader: &mut Reader<'_>) -> FormatResult<GgufValue> {
    let element_type = GgufValueType::from_u32(reader.read_u32()?)?;
    if element_type == GgufValueType::Array {
        return Err(FormatError::InvalidFormat(
            "nested GGUF metadata arrays are not supported".to_owned(),
        ));
    }

    let len = reader.read_u64()?;
    let capacity = usize::try_from(len)
        .map_err(|_| FormatError::IntegerOverflow("array length does not fit usize"))?;
    let mut values = Vec::with_capacity(capacity);
    for _ in 0..len {
        values.push(read_value(reader, element_type)?);
    }

    Ok(GgufValue::Array {
        element_type,
        values,
    })
}

fn metadata_alignment(metadata: &[GgufMetadata]) -> FormatResult<u64> {
    let Some(value) = metadata
        .iter()
        .find(|metadata| metadata.key == "general.alignment")
        .map(|metadata| &metadata.value)
    else {
        return Ok(DEFAULT_ALIGNMENT);
    };

    let alignment = match value {
        GgufValue::U32(value) => u64::from(*value),
        GgufValue::U64(value) => *value,
        other => {
            return Err(FormatError::InvalidFormat(format!(
                "general.alignment must be u32 or u64, got {other:?}"
            )))
        }
    };

    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(FormatError::InvalidAlignment(alignment));
    }

    Ok(alignment)
}

fn align_up(value: u64, alignment: u64) -> FormatResult<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(FormatError::InvalidAlignment(alignment));
    }

    let mask = alignment - 1;
    value
        .checked_add(mask)
        .map(|value| value & !mask)
        .ok_or(FormatError::IntegerOverflow("align up"))
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn offset_u64(&self) -> FormatResult<u64> {
        u64::try_from(self.offset).map_err(|_| FormatError::IntegerOverflow("reader offset"))
    }

    fn read_array<const N: usize>(&mut self) -> FormatResult<[u8; N]> {
        let bytes = self.read_bytes(N)?;
        let mut out = [0; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    fn read_bytes(&mut self, len: usize) -> FormatResult<&'a [u8]> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(FormatError::IntegerOverflow("reader offset"))?;
        if end > self.bytes.len() {
            return Err(FormatError::UnexpectedEof {
                offset: self.offset,
                needed: len,
                len: self.bytes.len(),
            });
        }

        let bytes = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(bytes)
    }

    fn read_u8(&mut self) -> FormatResult<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_i8(&mut self) -> FormatResult<i8> {
        Ok(i8::from_le_bytes(self.read_array::<1>()?))
    }

    fn read_u16(&mut self) -> FormatResult<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_i16(&mut self) -> FormatResult<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> FormatResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_i32(&mut self) -> FormatResult<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> FormatResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_i64(&mut self) -> FormatResult<i64> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_f32(&mut self) -> FormatResult<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_f64(&mut self) -> FormatResult<f64> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_string(&mut self) -> FormatResult<String> {
        let len = self.read_u64()?;
        let len = usize::try_from(len)
            .map_err(|_| FormatError::IntegerOverflow("string length does not fit usize"))?;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|error| FormatError::InvalidUtf8(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_v3_file_with_f32_tensor() {
        let bytes = fixture_gguf_bytes();
        let gguf = GgufFile::read_bytes(&bytes).unwrap();

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(
            gguf.metadata_value("general.name"),
            Some(&GgufValue::String("tiny".to_owned()))
        );
        assert_eq!(gguf.tensors.len(), 1);

        let tensor = gguf.tensor("token_embd.weight").unwrap();
        assert_eq!(tensor.shape, vec![2, 2]);
        assert_eq!(tensor.tensor_type, GgmlType::F32);
        assert_eq!(tensor.byte_len, Some(16));
        assert_eq!(tensor.absolute_offset, gguf.tensor_data_offset);
    }

    #[test]
    fn read_path_uses_file_length_for_tensor_range_validation() {
        let mut bytes = fixture_gguf_bytes();
        bytes.truncate(bytes.len() - 16);

        let file_len = bytes.len() as u64 + 2 * 1024 * 1024;
        let path = std::env::temp_dir().join(format!(
            "ferrum-gguf-read-path-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(file_len).unwrap();

        let gguf = GgufFile::read_path(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(gguf.file_len, file_len);
        assert_eq!(gguf.tensors[0].byte_len, Some(16));
    }

    #[test]
    fn rejects_tensor_data_past_file_end() {
        let mut bytes = fixture_gguf_bytes();
        bytes.truncate(bytes.len() - 4);

        let err = GgufFile::read_bytes(&bytes).unwrap_err();

        assert!(err.to_string().contains("exceeds file length"));
    }

    #[test]
    fn parses_metadata_arrays() {
        let bytes = fixture_gguf_bytes();
        let gguf = GgufFile::read_bytes(&bytes).unwrap();

        let Some(GgufValue::Array {
            element_type,
            values,
        }) = gguf.metadata_value("tokenizer.ggml.tokens")
        else {
            panic!("expected tokenizer token array");
        };

        assert_eq!(*element_type, GgufValueType::String);
        assert_eq!(values.len(), 2);
        assert_eq!(values[0], GgufValue::String("<bos>".to_owned()));
    }

    #[test]
    fn computes_quantized_tensor_byte_lengths() {
        assert_eq!(GgmlType::from_u32(2), GgmlType::Q4_0);
        assert_eq!(GgmlType::from_u32(8), GgmlType::Q8_0);
        assert_eq!(GgmlType::from_u32(14), GgmlType::Q6K);
        assert_eq!(GgmlType::Q4_0.byte_len(33).unwrap(), Some(36));
        assert_eq!(GgmlType::Q8_0.byte_len(33).unwrap(), Some(68));
        assert_eq!(GgmlType::Q6K.byte_len(257).unwrap(), Some(420));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = fixture_gguf_bytes();
        bytes[0..4].copy_from_slice(b"NOPE");

        let err = GgufFile::read_bytes(&bytes).unwrap_err();

        assert!(matches!(err, FormatError::InvalidMagic { .. }));
    }

    fn fixture_gguf_bytes() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 1);
        push_u64(&mut bytes, 3);

        push_string_metadata(&mut bytes, "general.name", "tiny");
        push_u32_metadata(&mut bytes, "general.alignment", 32);
        push_string_array_metadata(&mut bytes, "tokenizer.ggml.tokens", &["<bos>", "<eos>"]);

        push_string(&mut bytes, "token_embd.weight");
        push_u32(&mut bytes, 2);
        push_u64(&mut bytes, 2);
        push_u64(&mut bytes, 2);
        push_u32(&mut bytes, 0);
        push_u64(&mut bytes, 0);

        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }

        for value in [1.0_f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }

        bytes
    }

    fn push_string_metadata(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_string(bytes, key);
        push_u32(bytes, 8);
        push_string(bytes, value);
    }

    fn push_u32_metadata(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_string(bytes, key);
        push_u32(bytes, 4);
        push_u32(bytes, value);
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
}
