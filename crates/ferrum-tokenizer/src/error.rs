use std::error::Error;
use std::fmt;

pub type TokenizerResult<T> = Result<T, TokenizerError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    EmptyVocab,
    DuplicateToken(String),
    InvalidMerge(String),
    InvalidTokenizer(String),
    UnknownToken(String),
    UnknownTokenId(usize),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVocab => f.write_str("vocabulary must not be empty"),
            Self::DuplicateToken(token) => write!(f, "duplicate token in vocabulary: {token}"),
            Self::InvalidMerge(message) => write!(f, "invalid BPE merge: {message}"),
            Self::InvalidTokenizer(message) => write!(f, "invalid tokenizer: {message}"),
            Self::UnknownToken(token) => write!(f, "unknown token: {token}"),
            Self::UnknownTokenId(token_id) => write!(f, "unknown token id: {token_id}"),
        }
    }
}

impl Error for TokenizerError {}
