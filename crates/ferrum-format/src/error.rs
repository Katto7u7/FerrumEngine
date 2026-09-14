use std::error::Error;
use std::fmt;
use std::io;

pub type FormatResult<T> = Result<T, FormatError>;

#[derive(Debug)]
pub enum FormatError {
    Io(io::Error),
    InvalidMagic {
        actual: [u8; 4],
    },
    UnsupportedVersion(u32),
    UnexpectedEof {
        offset: usize,
        needed: usize,
        len: usize,
    },
    InvalidUtf8(String),
    InvalidValueType(u32),
    InvalidTensorType(u32),
    InvalidAlignment(u64),
    IntegerOverflow(&'static str),
    InvalidFormat(String),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "io error: {error}"),
            Self::InvalidMagic { actual } => {
                write!(f, "invalid GGUF magic: {actual:?}")
            }
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported GGUF version: {version}")
            }
            Self::UnexpectedEof {
                offset,
                needed,
                len,
            } => write!(
                f,
                "unexpected EOF at offset {offset}: needed {needed} bytes, file has {len}"
            ),
            Self::InvalidUtf8(message) => write!(f, "invalid utf-8: {message}"),
            Self::InvalidValueType(value_type) => {
                write!(f, "invalid GGUF value type: {value_type}")
            }
            Self::InvalidTensorType(tensor_type) => {
                write!(f, "invalid GGML tensor type: {tensor_type}")
            }
            Self::InvalidAlignment(alignment) => write!(f, "invalid GGUF alignment: {alignment}"),
            Self::IntegerOverflow(message) => write!(f, "integer overflow: {message}"),
            Self::InvalidFormat(message) => write!(f, "invalid GGUF format: {message}"),
        }
    }
}

impl Error for FormatError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for FormatError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}
