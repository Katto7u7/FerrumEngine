use ferrum_kernels_cpu::KernelError;
use ferrum_quant::QuantError;
use ferrum_tensor::TensorError;
use ferrum_tokenizer::TokenizerError;
use std::error::Error;
use std::fmt;
use std::io;

pub type ModelResult<T> = Result<T, ModelError>;

#[derive(Debug)]
pub enum ModelError {
    Io(io::Error),
    Format(String),
    MissingField(&'static str),
    MissingTensor(&'static str),
    InvalidTokenId { token_id: usize, vocab_size: usize },
    ContextTooLong { actual: usize, max: usize },
    Kernel(KernelError),
    Quant(QuantError),
    Tensor(TensorError),
    Tokenizer(TokenizerError),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "io error: {error}"),
            Self::Format(message) => write!(f, "model format error: {message}"),
            Self::MissingField(field) => write!(f, "missing model field: {field}"),
            Self::MissingTensor(name) => write!(f, "missing model tensor: {name}"),
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token id {token_id} is outside vocabulary size {vocab_size}"
            ),
            Self::ContextTooLong { actual, max } => {
                write!(f, "context length {actual} exceeds model limit {max}")
            }
            Self::Kernel(error) => write!(f, "kernel error: {error}"),
            Self::Quant(error) => write!(f, "quantization error: {error}"),
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Tokenizer(error) => write!(f, "tokenizer error: {error}"),
        }
    }
}

impl Error for ModelError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Kernel(error) => Some(error),
            Self::Quant(error) => Some(error),
            Self::Tensor(error) => Some(error),
            Self::Tokenizer(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for ModelError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<TensorError> for ModelError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl From<KernelError> for ModelError {
    fn from(value: KernelError) -> Self {
        Self::Kernel(value)
    }
}

impl From<QuantError> for ModelError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

impl From<TokenizerError> for ModelError {
    fn from(value: TokenizerError) -> Self {
        Self::Tokenizer(value)
    }
}
