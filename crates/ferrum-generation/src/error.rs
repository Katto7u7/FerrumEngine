use ferrum_model::ModelError;
use std::error::Error;
use std::fmt;

pub type GenerationResult<T> = Result<T, GenerationError>;

#[derive(Debug)]
pub enum GenerationError {
    Model(ModelError),
    EmptyPrompt,
    EmptyLogits,
    EmptyCandidates,
    InvalidSamplingConfig(String),
    NonFiniteLogit { index: usize, value: f32 },
}

impl fmt::Display for GenerationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(f, "model error: {error}"),
            Self::EmptyPrompt => f.write_str("generation prompt must not be empty"),
            Self::EmptyLogits => f.write_str("model returned no logits"),
            Self::EmptyCandidates => f.write_str("sampling produced no candidates"),
            Self::InvalidSamplingConfig(message) => write!(f, "invalid sampling config: {message}"),
            Self::NonFiniteLogit { index, value } => {
                write!(f, "logit at index {index} is not finite: {value}")
            }
        }
    }
}

impl Error for GenerationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Model(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ModelError> for GenerationError {
    fn from(value: ModelError) -> Self {
        Self::Model(value)
    }
}
