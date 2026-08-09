use ferrum_kernels_cpu::KernelError;
use std::error::Error;
use std::fmt;

pub type TensorResult<T> = Result<T, TensorError>;

#[derive(Debug)]
pub enum TensorError {
    InvalidShape(String),
    InvalidView(String),
    ShapeMismatch {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    RankMismatch {
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds {
        index: Vec<usize>,
        shape: Vec<usize>,
    },
    NonContiguous,
    Kernel(KernelError),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape(message) => write!(f, "invalid shape: {message}"),
            Self::InvalidView(message) => write!(f, "invalid view: {message}"),
            Self::ShapeMismatch { left, right } => {
                write!(f, "shape mismatch: left={left:?}, right={right:?}")
            }
            Self::RankMismatch { expected, actual } => {
                write!(f, "rank mismatch: expected {expected}, got {actual}")
            }
            Self::IndexOutOfBounds { index, shape } => {
                write!(f, "index out of bounds: index={index:?}, shape={shape:?}")
            }
            Self::NonContiguous => f.write_str("operation requires a contiguous tensor"),
            Self::Kernel(error) => write!(f, "kernel error: {error}"),
        }
    }
}

impl Error for TensorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Kernel(error) => Some(error),
            _ => None,
        }
    }
}

impl From<KernelError> for TensorError {
    fn from(value: KernelError) -> Self {
        Self::Kernel(value)
    }
}
