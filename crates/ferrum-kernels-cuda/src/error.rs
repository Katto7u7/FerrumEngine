use ferrum_kernels_cpu::KernelError;
use std::error::Error;
use std::fmt;

pub type CudaResult<T> = Result<T, CudaError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    NotAvailable(String),
    Unsupported(String),
    Driver {
        function: &'static str,
        code: i32,
    },
    LengthMismatch {
        argument: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidDimensions(&'static str),
    InvalidInput(String),
    CpuKernel(String),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvailable(message) => write!(f, "CUDA is not available: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported CUDA operation: {message}"),
            Self::Driver { function, code } => {
                write!(f, "CUDA driver call {function} failed with code {code}")
            }
            Self::LengthMismatch {
                argument,
                expected,
                actual,
            } => write!(
                f,
                "{argument} length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidDimensions(message) => f.write_str(message),
            Self::InvalidInput(message) => f.write_str(message),
            Self::CpuKernel(message) => write!(f, "CPU fallback kernel failed: {message}"),
        }
    }
}

impl Error for CudaError {}

impl From<KernelError> for CudaError {
    fn from(value: KernelError) -> Self {
        Self::CpuKernel(value.to_string())
    }
}
