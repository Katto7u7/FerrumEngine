use crate::{TokenizerError, TokenizerResult};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, usize>,
    merge_ranks: HashMap<(String, String), usize>,
    unknown_token_id: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct StreamingDecoder {
    vocab: Vec<String>,
    skip_special_tokens: bool,
    decoded: String,
}

impl BpeTokenizer {
    pub fn new(
        vocab: Vec<String>,
        merges: Vec<(String, String)>,
        unknown_token: Option<&str>,
    ) -> TokenizerResult<Self> {
        if vocab.is_empty() {
            return Err(TokenizerError::EmptyVocab);
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (token_id, token) in vocab.iter().enumerate() {
            if token_to_id.insert(token.clone(), token_id).is_some() {
                return Err(TokenizerError::DuplicateToken(token.clone()));
            }
        }

        let known_tokens = token_to_id.keys().cloned().collect::<HashSet<_>>();
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, (left, right)) in merges.into_iter().enumerate() {
            let merged = format!("{left}{right}");
            if !known_tokens.contains(&left) {
                return Err(TokenizerError::InvalidMerge(format!(
                    "left token {left:?} is not in vocabulary"
                )));
            }
            if !known_tokens.contains(&right) {
                return Err(TokenizerError::InvalidMerge(format!(
                    "right token {right:?} is not in vocabulary"
                )));
            }
            if !known_tokens.contains(&merged) {
                return Err(TokenizerError::InvalidMerge(format!(
                    "merged token {merged:?} is not in vocabulary"
                )));
            }
            if merge_ranks
                .insert((left.clone(), right.clone()), rank)
                .is_some()
            {
                return Err(TokenizerError::InvalidMerge(format!(
                    "duplicate merge pair ({left:?}, {right:?})"
                )));
            }
        }

        let unknown_token_id = unknown_token
            .map(|token| {
                token_to_id
                    .get(token)
                    .copied()
                    .ok_or_else(|| TokenizerError::UnknownToken(token.to_owned()))
            })
            .transpose()?;

        Ok(Self {
            vocab,
            token_to_id,
            merge_ranks,
            unknown_token_id,
        })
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
        let mut pieces = text
            .chars()
            .map(|character| character.to_string())
            .collect();
        self.apply_merges(&mut pieces);

        pieces
            .iter()
            .map(|piece| {
                self.token_to_id
                    .get(piece)
                    .copied()
                    .or(self.unknown_token_id)
                    .ok_or_else(|| TokenizerError::UnknownToken(piece.clone()))
            })
            .collect()
    }

    pub fn decode(&self, token_ids: &[usize]) -> TokenizerResult<String> {
        let mut decoder = self.streaming_decoder(false);
        for token_id in token_ids {
            decoder.push(*token_id)?;
        }
        Ok(decoder.finish())
    }

    pub fn streaming_decoder(&self, skip_special_tokens: bool) -> StreamingDecoder {
        StreamingDecoder {
            vocab: self.vocab.clone(),
            skip_special_tokens,
            decoded: String::new(),
        }
    }

    fn apply_merges(&self, pieces: &mut Vec<String>) {
        loop {
            let Some(index) = self.best_merge_index(pieces) else {
                break;
            };
            let merged = format!("{}{}", pieces[index], pieces[index + 1]);
            pieces.splice(index..=index + 1, [merged]);
        }
    }

    fn best_merge_index(&self, pieces: &[String]) -> Option<usize> {
        pieces
            .windows(2)
            .enumerate()
            .filter_map(|(index, pair)| {
                self.merge_ranks
                    .get(&(pair[0].clone(), pair[1].clone()))
                    .map(|rank| (index, *rank))
            })
            .min_by_key(|(_, rank)| *rank)
            .map(|(index, _)| index)
    }
}

impl StreamingDecoder {
    pub fn push(&mut self, token_id: usize) -> TokenizerResult<String> {
        let token = self
            .vocab
            .get(token_id)
            .ok_or(TokenizerError::UnknownTokenId(token_id))?;

        if self.skip_special_tokens && is_special_token(token) {
            return Ok(String::new());
        }

        self.decoded.push_str(token);
        Ok(token.clone())
    }

    pub fn decoded(&self) -> &str {
        &self.decoded
    }

    pub fn finish(self) -> String {
        self.decoded
    }
}

fn is_special_token(token: &str) -> bool {
    token.starts_with('<') && token.ends_with('>') && token.len() > 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_applies_ranked_merges() {
        let tokenizer = fixture_tokenizer();

        let ids = tokenizer.encode("hello world").unwrap();

        assert_eq!(
            ids,
            vec![
                tokenizer.token_id("hello").unwrap(),
                tokenizer.token_id(" world").unwrap()
            ]
        );
        assert_eq!(tokenizer.decode(&ids).unwrap(), "hello world");
    }

    #[test]
    fn streaming_decoder_returns_fragments_and_skips_special_tokens() {
        let tokenizer = fixture_tokenizer();
        let mut decoder = tokenizer.streaming_decoder(true);

        assert_eq!(
            decoder.push(tokenizer.token_id("<bos>").unwrap()).unwrap(),
            ""
        );
        assert_eq!(
            decoder.push(tokenizer.token_id("hello").unwrap()).unwrap(),
            "hello"
        );
        assert_eq!(
            decoder.push(tokenizer.token_id(" world").unwrap()).unwrap(),
            " world"
        );

        assert_eq!(decoder.decoded(), "hello world");
    }

    #[test]
    fn bpe_uses_unknown_token_when_piece_is_missing() {
        let tokenizer = fixture_tokenizer();

        let ids = tokenizer.encode("hello!").unwrap();

        assert_eq!(
            ids.last().copied(),
            Some(tokenizer.token_id("<unk>").unwrap())
        );
    }

    fn fixture_tokenizer() -> BpeTokenizer {
        let vocab = [
            "<unk>", "<bos>", "h", "e", "l", "o", " ", "w", "r", "d", "he", "ll", "hell", "hello",
            " w", " wo", " wor", " worl", " world",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let merges = [
            ("h", "e"),
            ("l", "l"),
            ("he", "ll"),
            ("hell", "o"),
            (" ", "w"),
            (" w", "o"),
            (" wo", "r"),
            (" wor", "l"),
            (" worl", "d"),
        ]
        .into_iter()
        .map(|(left, right)| (left.to_owned(), right.to_owned()))
        .collect();

        BpeTokenizer::new(vocab, merges, Some("<unk>")).unwrap()
    }
}
