use ferrum_kernels_cpu::KernelError;
use ferrum_tensor::TensorError;
use std::error::Error;
use std::fmt;

pub type QuantResult<T> = Result<T, QuantError>;

#[derive(Debug)]
pub enum QuantError {
    InvalidBlockSize,
    InvalidScale { index: usize, value: f32 },
    InvalidValueLength { expected: usize, actual: usize },
    InvalidPackedLength { expected: usize, actual: usize },
    InvalidScaleLength { expected: usize, actual: usize },
    IndexOutOfBounds { index: usize, len: usize },
    NonFiniteInput { index: usize, value: f32 },
    ShapeMismatch { left: Vec<usize>, right: Vec<usize> },
    RankMismatch { expected: usize, actual: usize },
    Tensor(TensorError),
    Kernel(KernelError),
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockSize => f.write_str("Q8 block_size must be greater than zero"),
            Self::InvalidScale { index, value } => {
                write!(f, "Q8 scale at index {index} is invalid: {value}")
            }
            Self::InvalidValueLength { expected, actual } => {
                write!(
                    f,
                    "quantized value length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidPackedLength { expected, actual } => {
                write!(
                    f,
                    "packed value length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidScaleLength { expected, actual } => {
                write!(
                    f,
                    "scale length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "index {index} is outside length {len}")
            }
            Self::NonFiniteInput { index, value } => {
                write!(f, "input value at index {index} is not finite: {value}")
            }
            Self::ShapeMismatch { left, right } => {
                write!(f, "shape mismatch: left={left:?}, right={right:?}")
            }
            Self::RankMismatch { expected, actual } => {
                write!(f, "rank mismatch: expected {expected}, got {actual}")
            }
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Kernel(error) => write!(f, "kernel error: {error}"),
        }
    }
}

impl Error for QuantError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            Self::Kernel(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for QuantError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl From<KernelError> for QuantError {
    fn from(value: KernelError) -> Self {
        Self::Kernel(value)
    }
}
