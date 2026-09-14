use crate::{TokenizerError, TokenizerResult};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct TinyTokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, usize>,
}

impl TinyTokenizer {
    pub fn new(vocab: Vec<String>) -> TokenizerResult<Self> {
        if vocab.is_empty() {
            return Err(TokenizerError::EmptyVocab);
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (token_id, token) in vocab.iter().enumerate() {
            if token_to_id.insert(token.clone(), token_id).is_some() {
                return Err(TokenizerError::DuplicateToken(token.clone()));
            }
        }

        Ok(Self { vocab, token_to_id })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    pub fn token_id(&self, token: &str) -> TokenizerResult<usize> {
        self.token_to_id
            .get(token)
            .copied()
            .ok_or_else(|| TokenizerError::UnknownToken(token.to_owned()))
    }

    pub fn token(&self, token_id: usize) -> TokenizerResult<&str> {
        self.vocab
            .get(token_id)
            .map(String::as_str)
            .ok_or(TokenizerError::UnknownTokenId(token_id))
    }

    pub fn encode(&self, text: &str) -> TokenizerResult<Vec<usize>> {
        text.split_whitespace()
            .map(|token| self.token_id(token))
            .collect()
    }

    pub fn decode(&self, token_ids: &[usize]) -> TokenizerResult<String> {
        let mut tokens = Vec::with_capacity(token_ids.len());
        for token_id in token_ids {
            tokens.push(self.token(*token_id)?);
        }
        Ok(tokens.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_and_decode_round_trip_known_tokens() {
        let tokenizer = TinyTokenizer::new(vec![
            "<bos>".to_owned(),
            "hello".to_owned(),
            "world".to_owned(),
        ])
        .unwrap();

        let ids = tokenizer.encode("hello world").unwrap();

        assert_eq!(ids, vec![1, 2]);
        assert_eq!(tokenizer.decode(&ids).unwrap(), "hello world");
    }

    #[test]
    fn tokenizer_rejects_duplicate_tokens() {
        let err = TinyTokenizer::new(vec!["hello".to_owned(), "hello".to_owned()]).unwrap_err();

        assert_eq!(err, TokenizerError::DuplicateToken("hello".to_owned()));
    }
}
