use crate::{TokenizerError, TokenizerResult};
use ferrum_format::{GgufFile, GgufValue};
use std::collections::HashMap;

const SENTENCEPIECE_SPACE: &str = "\u{2581}";
const GPT2_SPACE: &str = "\u{0120}";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTokenizer {
    kind: GgufTokenizerKind,
    vocab: Vec<String>,
    token_to_id: HashMap<String, usize>,
    tokens_by_len: Vec<String>,
    unknown_token_id: Option<usize>,
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufTokenizerKind {
    Llama,
    Gpt2,
    Other(String),
    Unknown,
}

impl GgufTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> TokenizerResult<Self> {
        let vocab = read_tokens(gguf)?;
        let kind = read_kind(gguf)?;
        let unknown_token_id =
            optional_token_id(gguf, "tokenizer.ggml.unknown_token_id", vocab.len())?;
        let bos_token_id = optional_token_id(gguf, "tokenizer.ggml.bos_token_id", vocab.len())?;
        let eos_token_id = optional_token_id(gguf, "tokenizer.ggml.eos_token_id", vocab.len())?;

        Self::new(kind, vocab, unknown_token_id, bos_token_id, eos_token_id)
    }

    pub fn new(
        kind: GgufTokenizerKind,
        vocab: Vec<String>,
        unknown_token_id: Option<usize>,
        bos_token_id: Option<usize>,
        eos_token_id: Option<usize>,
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

        for (name, token_id) in [
            ("unknown_token_id", unknown_token_id),
            ("bos_token_id", bos_token_id),
            ("eos_token_id", eos_token_id),
        ] {
            if matches!(token_id, Some(token_id) if token_id >= vocab.len()) {
                return Err(TokenizerError::InvalidTokenizer(format!(
                    "{name} {token_id:?} is outside vocabulary size {}",
                    vocab.len()
                )));
            }
        }

        let mut tokens_by_len = vocab.clone();
        tokens_by_len
            .sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));

        Ok(Self {
            kind,
            vocab,
            token_to_id,
            tokens_by_len,
            unknown_token_id,
            bos_token_id,
            eos_token_id,
        })
    }

    pub fn kind(&self) -> &GgufTokenizerKind {
        &self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    pub fn unknown_token_id(&self) -> Option<usize> {
        self.unknown_token_id
    }

    pub fn bos_token_id(&self) -> Option<usize> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<usize> {
        self.eos_token_id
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
        let normalized = self.normalized_for_encoding(text);
        self.encode_normalized(&normalized)
    }

    pub fn decode(&self, token_ids: &[usize]) -> TokenizerResult<String> {
        self.decode_with_options(token_ids, true)
    }

    pub fn decode_with_special_tokens(&self, token_ids: &[usize]) -> TokenizerResult<String> {
        self.decode_with_options(token_ids, false)
    }

    fn normalized_for_encoding(&self, text: &str) -> String {
        if self.uses_sentencepiece_space() {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                String::new()
            } else {
                format!(
                    "{SENTENCEPIECE_SPACE}{}",
                    trimmed.replace(' ', SENTENCEPIECE_SPACE)
                )
            }
        } else if self.uses_gpt2_space() {
            text.replace(' ', GPT2_SPACE)
        } else {
            text.to_owned()
        }
    }

    fn encode_normalized(&self, text: &str) -> TokenizerResult<Vec<usize>> {
        let mut token_ids = Vec::new();
        let mut offset = 0;

        while offset < text.len() {
            let remaining = &text[offset..];
            if let Some(token) = self
                .tokens_by_len
                .iter()
                .find(|token| !is_special_token(token) && remaining.starts_with(token.as_str()))
            {
                token_ids.push(self.token_id(token)?);
                offset += token.len();
                continue;
            }

            let Some(character) = remaining.chars().next() else {
                break;
            };
            if let Some(unknown_token_id) = self.unknown_token_id {
                token_ids.push(unknown_token_id);
                offset += character.len_utf8();
            } else {
                return Err(TokenizerError::UnknownToken(character.to_string()));
            }
        }

        Ok(token_ids)
    }

    fn decode_with_options(
        &self,
        token_ids: &[usize],
        skip_special_tokens: bool,
    ) -> TokenizerResult<String> {
        let mut decoded = String::new();
        for token_id in token_ids {
            let token = self.token(*token_id)?;
            if skip_special_tokens && is_special_token(token) {
                continue;
            }
            decoded.push_str(&decode_piece(token));
        }

        if decoded.starts_with(' ') {
            decoded.remove(0);
        }

        Ok(decoded)
    }

    fn uses_sentencepiece_space(&self) -> bool {
        matches!(self.kind, GgufTokenizerKind::Llama)
            || self
                .vocab
                .iter()
                .any(|token| token.contains(SENTENCEPIECE_SPACE))
    }

    fn uses_gpt2_space(&self) -> bool {
        matches!(self.kind, GgufTokenizerKind::Gpt2)
            || self.vocab.iter().any(|token| token.contains(GPT2_SPACE))
    }
}

fn read_tokens(gguf: &GgufFile) -> TokenizerResult<Vec<String>> {
    let Some(value) = gguf.metadata_value("tokenizer.ggml.tokens") else {
        return Err(TokenizerError::InvalidTokenizer(
            "missing GGUF metadata key: tokenizer.ggml.tokens".to_owned(),
        ));
    };

    let GgufValue::Array { values, .. } = value else {
        return Err(TokenizerError::InvalidTokenizer(
            "tokenizer.ggml.tokens must be an array".to_owned(),
        ));
    };

    values
        .iter()
        .map(|value| match value {
            GgufValue::String(token) => Ok(token.clone()),
            other => Err(TokenizerError::InvalidTokenizer(format!(
                "tokenizer.ggml.tokens must contain strings, got {other:?}"
            ))),
        })
        .collect()
}

fn read_kind(gguf: &GgufFile) -> TokenizerResult<GgufTokenizerKind> {
    let Some(value) = gguf.metadata_value("tokenizer.ggml.model") else {
        return Ok(GgufTokenizerKind::Unknown);
    };

    let GgufValue::String(model) = value else {
        return Err(TokenizerError::InvalidTokenizer(
            "tokenizer.ggml.model must be a string".to_owned(),
        ));
    };

    Ok(match model.to_ascii_lowercase().as_str() {
        "llama" => GgufTokenizerKind::Llama,
        "gpt2" => GgufTokenizerKind::Gpt2,
        _ => GgufTokenizerKind::Other(model.clone()),
    })
}

fn optional_token_id(
    gguf: &GgufFile,
    key: &'static str,
    vocab_size: usize,
) -> TokenizerResult<Option<usize>> {
    let Some(value) = gguf.metadata_value(key) else {
        return Ok(None);
    };

    let raw = match value {
        GgufValue::U8(value) => u64::from(*value),
        GgufValue::U16(value) => u64::from(*value),
        GgufValue::U32(value) => u64::from(*value),
        GgufValue::U64(value) => *value,
        other => {
            return Err(TokenizerError::InvalidTokenizer(format!(
                "{key} must be an unsigned integer, got {other:?}"
            )))
        }
    };
    let token_id = usize::try_from(raw).map_err(|_| {
        TokenizerError::InvalidTokenizer(format!("{key} value {raw} does not fit usize"))
    })?;

    if token_id >= vocab_size {
        return Err(TokenizerError::InvalidTokenizer(format!(
            "{key} {token_id} is outside vocabulary size {vocab_size}"
        )));
    }

    Ok(Some(token_id))
}

fn decode_piece(token: &str) -> String {
    token
        .replace(SENTENCEPIECE_SPACE, " ")
        .replace(GPT2_SPACE, " ")
}

fn is_special_token(token: &str) -> bool {
    token.starts_with('<') && token.ends_with('>') && token.len() > 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_format::{GgufMetadata, GgufValueType};

    #[test]
    fn gguf_tokenizer_reads_tokens_and_special_ids() {
        let tokenizer = GgufTokenizer::from_gguf(&fixture_gguf()).unwrap();

        assert_eq!(tokenizer.kind(), &GgufTokenizerKind::Llama);
        assert_eq!(tokenizer.vocab_size(), 5);
        assert_eq!(tokenizer.unknown_token_id(), Some(0));
        assert_eq!(tokenizer.bos_token_id(), Some(1));
        assert_eq!(tokenizer.eos_token_id(), Some(2));
        assert_eq!(tokenizer.token(3).unwrap(), "\u{2581}hello");
    }

    #[test]
    fn gguf_tokenizer_encodes_sentencepiece_pieces_by_longest_match() {
        let tokenizer = GgufTokenizer::from_gguf(&fixture_gguf()).unwrap();

        let ids = tokenizer.encode("hello world").unwrap();

        assert_eq!(ids, vec![3, 4]);
    }

    #[test]
    fn gguf_tokenizer_decodes_sentencepiece_space_and_skips_special_tokens() {
        let tokenizer = GgufTokenizer::from_gguf(&fixture_gguf()).unwrap();

        let decoded = tokenizer.decode(&[1, 3, 4, 2]).unwrap();

        assert_eq!(decoded, "hello world");
        assert_eq!(
            tokenizer.decode_with_special_tokens(&[1, 3, 4, 2]).unwrap(),
            "<bos> hello world<eos>"
        );
    }

    #[test]
    fn gguf_tokenizer_uses_unknown_token_for_missing_pieces() {
        let tokenizer = GgufTokenizer::from_gguf(&fixture_gguf()).unwrap();

        let ids = tokenizer.encode("hello!").unwrap();

        assert_eq!(ids, vec![3, 0]);
    }

    #[test]
    fn gguf_tokenizer_rejects_duplicate_tokens() {
        let mut gguf = fixture_gguf();
        let Some(GgufValue::Array { values, .. }) =
            gguf.metadata_value_mut_for_test("tokenizer.ggml.tokens")
        else {
            panic!("expected tokens array");
        };
        values.push(GgufValue::String("<unk>".to_owned()));

        let error = GgufTokenizer::from_gguf(&gguf).unwrap_err();

        assert_eq!(error, TokenizerError::DuplicateToken("<unk>".to_owned()));
    }

    fn fixture_gguf() -> GgufFile {
        GgufFile {
            version: 3,
            metadata: vec![
                string_metadata("tokenizer.ggml.model", "llama"),
                array_metadata(
                    "tokenizer.ggml.tokens",
                    GgufValueType::String,
                    vec![
                        GgufValue::String("<unk>".to_owned()),
                        GgufValue::String("<bos>".to_owned()),
                        GgufValue::String("<eos>".to_owned()),
                        GgufValue::String("\u{2581}hello".to_owned()),
                        GgufValue::String("\u{2581}world".to_owned()),
                    ],
                ),
                u32_metadata("tokenizer.ggml.unknown_token_id", 0),
                u32_metadata("tokenizer.ggml.bos_token_id", 1),
                u32_metadata("tokenizer.ggml.eos_token_id", 2),
            ],
            tensors: Vec::new(),
            alignment: 32,
            tensor_data_offset: 0,
            file_len: 0,
        }
    }

    fn string_metadata(key: &str, value: &str) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::String(value.to_owned()),
        }
    }

    fn u32_metadata(key: &str, value: u32) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::U32(value),
        }
    }

    fn array_metadata(
        key: &str,
        element_type: GgufValueType,
        values: Vec<GgufValue>,
    ) -> GgufMetadata {
        GgufMetadata {
            key: key.to_owned(),
            value: GgufValue::Array {
                element_type,
                values,
            },
        }
    }

    trait GgufFileTestExt {
        fn metadata_value_mut_for_test(&mut self, key: &str) -> Option<&mut GgufValue>;
    }

    impl GgufFileTestExt for GgufFile {
        fn metadata_value_mut_for_test(&mut self, key: &str) -> Option<&mut GgufValue> {
            self.metadata
                .iter_mut()
                .find(|metadata| metadata.key == key)
                .map(|metadata| &mut metadata.value)
        }
    }
}
