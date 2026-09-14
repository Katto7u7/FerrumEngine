use crate::{GenerationError, GenerationResult};
use ferrum_model::{CausalLanguageModel, LlamaModel};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationRequest {
    pub prompt_tokens: Vec<usize>,
    pub max_new_tokens: usize,
    pub eos_token_id: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationOutput {
    pub token_ids: Vec<usize>,
    pub generated_token_ids: Vec<usize>,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    MaxTokens,
    EosToken,
    StopSequence,
}

pub fn generate_greedy<M: CausalLanguageModel>(
    model: &M,
    request: GenerationRequest,
) -> GenerationResult<GenerationOutput> {
    if request.prompt_tokens.is_empty() {
        return Err(GenerationError::EmptyPrompt);
    }

    let mut token_ids = request.prompt_tokens;
    let mut generated_token_ids = Vec::with_capacity(request.max_new_tokens);
    let mut finish_reason = FinishReason::MaxTokens;

    for _ in 0..request.max_new_tokens {
        let logits = model.forward_logits(&token_ids)?;
        let next_token_id = argmax(&logits)?;
        token_ids.push(next_token_id);
        generated_token_ids.push(next_token_id);

        if Some(next_token_id) == request.eos_token_id {
            finish_reason = FinishReason::EosToken;
            break;
        }
    }

    Ok(GenerationOutput {
        token_ids,
        generated_token_ids,
        finish_reason,
    })
}

pub fn generate_greedy_with_kv_cache(
    model: &LlamaModel,
    request: GenerationRequest,
) -> GenerationResult<GenerationOutput> {
    if request.prompt_tokens.is_empty() {
        return Err(GenerationError::EmptyPrompt);
    }

    let mut token_ids = request.prompt_tokens;
    let mut generated_token_ids = Vec::with_capacity(request.max_new_tokens);
    let mut finish_reason = FinishReason::MaxTokens;

    if request.max_new_tokens == 0 {
        return Ok(GenerationOutput {
            token_ids,
            generated_token_ids,
            finish_reason,
        });
    }

    let mut cache = model.create_kv_cache();
    let mut logits = model.prefill(&token_ids, &mut cache)?;

    for step in 0..request.max_new_tokens {
        let next_token_id = argmax(&logits)?;
        token_ids.push(next_token_id);
        generated_token_ids.push(next_token_id);

        if Some(next_token_id) == request.eos_token_id {
            finish_reason = FinishReason::EosToken;
            break;
        }

        if step + 1 < request.max_new_tokens {
            logits = model.decode(next_token_id, &mut cache)?;
        }
    }

    Ok(GenerationOutput {
        token_ids,
        generated_token_ids,
        finish_reason,
    })
}

fn argmax(logits: &[f32]) -> GenerationResult<usize> {
    let mut best = None;

    for (index, value) in logits.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(GenerationError::NonFiniteLogit { index, value });
        }

        match best {
            None => best = Some((index, value)),
            Some((_, best_value)) if value > best_value => best = Some((index, value)),
            Some(_) => {}
        }
    }

    best.map(|(index, _)| index)
        .ok_or(GenerationError::EmptyLogits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_model::{
        LlamaConfig, LlamaLayerWeights, LlamaModel, LlamaModelWeights, TinyModelLoader,
    };
    use ferrum_tensor::{Shape, Tensor};

    const TINY_MODEL: &str = include_str!("../../../tests/fixtures/tiny_v1.ferrum");

    #[test]
    fn greedy_generation_recomputes_context_and_stops_on_eos() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();
        let prompt_tokens = bundle.tokenizer.encode("hello").unwrap();
        let eos_token_id = bundle.tokenizer.token_id("<eos>").unwrap();

        let output = generate_greedy(
            &bundle.model,
            GenerationRequest {
                prompt_tokens,
                max_new_tokens: 3,
                eos_token_id: Some(eos_token_id),
            },
        )
        .unwrap();

        assert_eq!(output.generated_token_ids, vec![2, 3]);
        assert_eq!(output.token_ids, vec![1, 2, 3]);
        assert_eq!(output.finish_reason, FinishReason::EosToken);
    }

    #[test]
    fn greedy_generation_accepts_llama_model() {
        let model = llama_identity_fixture();

        let output = generate_greedy(
            &model,
            GenerationRequest {
                prompt_tokens: vec![1],
                max_new_tokens: 3,
                eos_token_id: Some(3),
            },
        )
        .unwrap();

        assert_eq!(output.generated_token_ids, vec![2, 3]);
        assert_eq!(output.token_ids, vec![1, 2, 3]);
        assert_eq!(output.finish_reason, FinishReason::EosToken);
    }

    #[test]
    fn greedy_generation_with_kv_cache_matches_recompute_path() {
        let model = llama_identity_fixture();
        let request = GenerationRequest {
            prompt_tokens: vec![1],
            max_new_tokens: 3,
            eos_token_id: Some(3),
        };

        let recompute = generate_greedy(&model, request.clone()).unwrap();
        let cached = generate_greedy_with_kv_cache(&model, request).unwrap();

        assert_eq!(cached, recompute);
    }

    fn llama_identity_fixture() -> LlamaModel {
        LlamaModel::new(
            LlamaConfig {
                name: "llama-generation-fixture".to_owned(),
                context_length: 4,
                vocab_size: 4,
                hidden_size: 4,
                intermediate_size: 4,
                num_layers: 2,
                num_attention_heads: 2,
                num_kv_heads: 1,
                rope_theta: 10_000.0,
                rms_norm_epsilon: 0.0,
            },
            LlamaModelWeights {
                token_embedding: tensor(
                    [4, 4],
                    vec![
                        1.0, 0.0, 0.0, 0.0, //
                        0.0, 1.0, 0.0, 0.0, //
                        0.0, 0.0, 1.0, 0.0, //
                        0.0, 0.0, 0.0, 1.0,
                    ],
                ),
                layers: vec![zero_layer(), zero_layer()],
                output_norm_weight: tensor([4], vec![1.0, 1.0, 1.0, 1.0]),
                lm_head: tensor(
                    [4, 4],
                    vec![
                        0.0, 0.5, 0.0, 0.0, //
                        0.0, 0.0, 0.5, 0.0, //
                        0.0, 0.0, 0.0, 0.5, //
                        0.5, 0.0, 0.0, 0.0,
                    ],
                ),
            },
        )
        .unwrap()
    }

    fn zero_layer() -> LlamaLayerWeights {
        LlamaLayerWeights {
            attention_norm_weight: tensor([4], vec![1.0, 1.0, 1.0, 1.0]),
            w_q: zero_tensor([4, 4]),
            w_k: zero_tensor([4, 2]),
            w_v: zero_tensor([4, 2]),
            w_o: zero_tensor([4, 4]),
            mlp_norm_weight: tensor([4], vec![1.0, 1.0, 1.0, 1.0]),
            w_gate: zero_tensor([4, 4]),
            w_up: zero_tensor([4, 4]),
            w_down: zero_tensor([4, 4]),
        }
    }

    fn zero_tensor<const N: usize>(shape: [usize; N]) -> Tensor {
        let len = shape.iter().product();
        tensor(shape, vec![0.0; len])
    }

    fn tensor<const N: usize>(shape: [usize; N], data: Vec<f32>) -> Tensor {
        Tensor::from_vec(Shape::new(shape).unwrap(), data).unwrap()
    }
}
