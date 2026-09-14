use crate::greedy::{FinishReason, GenerationOutput};
use crate::{GenerationError, GenerationResult};
use ferrum_model::{CausalLanguageModel, LlamaModel, QuantizedLlamaModel};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingRequest {
    pub prompt_tokens: Vec<usize>,
    pub max_new_tokens: usize,
    pub eos_token_ids: Vec<usize>,
    pub stop_token_sequences: Vec<Vec<usize>>,
    pub sampling: SamplingConfig,
}

#[derive(Debug, Clone)]
struct Candidate {
    token_id: usize,
    logit: f32,
    probability: f32,
}

#[derive(Debug, Clone)]
struct LcgRng {
    state: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            seed: 0x5eed,
        }
    }
}

impl SamplingRequest {
    pub fn greedy(prompt_tokens: Vec<usize>, max_new_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            max_new_tokens,
            eos_token_ids: Vec::new(),
            stop_token_sequences: Vec::new(),
            sampling: SamplingConfig {
                temperature: 0.0,
                ..SamplingConfig::default()
            },
        }
    }
}

pub fn generate_sampled<M: CausalLanguageModel>(
    model: &M,
    request: SamplingRequest,
) -> GenerationResult<GenerationOutput> {
    validate_request(&request)?;

    let mut token_ids = request.prompt_tokens;
    let mut generated_token_ids = Vec::with_capacity(request.max_new_tokens);
    let mut rng = LcgRng::new(request.sampling.seed);
    let mut finish_reason = FinishReason::MaxTokens;

    for _ in 0..request.max_new_tokens {
        let logits = model.forward_logits(&token_ids)?;
        let next_token_id = sample_next_token(&logits, &token_ids, &request.sampling, &mut rng)?;
        token_ids.push(next_token_id);
        generated_token_ids.push(next_token_id);

        if request.eos_token_ids.contains(&next_token_id) {
            finish_reason = FinishReason::EosToken;
            break;
        }

        if matches_stop_sequence(&token_ids, &request.stop_token_sequences) {
            finish_reason = FinishReason::StopSequence;
            break;
        }
    }

    Ok(GenerationOutput {
        token_ids,
        generated_token_ids,
        finish_reason,
    })
}

pub fn generate_sampled_with_kv_cache(
    model: &LlamaModel,
    request: SamplingRequest,
) -> GenerationResult<GenerationOutput> {
    generate_sampled_with_kv_cache_and_threads(model, request, 1)
}

pub fn generate_sampled_with_kv_cache_and_threads(
    model: &LlamaModel,
    request: SamplingRequest,
    thread_count: usize,
) -> GenerationResult<GenerationOutput> {
    validate_request(&request)?;

    let mut token_ids = request.prompt_tokens;
    let mut generated_token_ids = Vec::with_capacity(request.max_new_tokens);
    let mut finish_reason = FinishReason::MaxTokens;
    let mut rng = LcgRng::new(request.sampling.seed);

    if request.max_new_tokens == 0 {
        return Ok(GenerationOutput {
            token_ids,
            generated_token_ids,
            finish_reason,
        });
    }

    let mut cache = model.create_kv_cache();
    let mut logits = model.prefill_with_threads(&token_ids, &mut cache, thread_count)?;

    for step in 0..request.max_new_tokens {
        let next_token_id = sample_next_token(&logits, &token_ids, &request.sampling, &mut rng)?;
        token_ids.push(next_token_id);
        generated_token_ids.push(next_token_id);

        if request.eos_token_ids.contains(&next_token_id) {
            finish_reason = FinishReason::EosToken;
            break;
        }

        if matches_stop_sequence(&token_ids, &request.stop_token_sequences) {
            finish_reason = FinishReason::StopSequence;
            break;
        }

        if step + 1 < request.max_new_tokens {
            logits = model.decode_with_threads(next_token_id, &mut cache, thread_count)?;
        }
    }

    Ok(GenerationOutput {
        token_ids,
        generated_token_ids,
        finish_reason,
    })
}

pub fn generate_sampled_quantized_with_kv_cache(
    model: &QuantizedLlamaModel,
    request: SamplingRequest,
) -> GenerationResult<GenerationOutput> {
    generate_sampled_quantized_with_kv_cache_and_threads(model, request, 1)
}

pub fn generate_sampled_quantized_with_kv_cache_and_threads(
    model: &QuantizedLlamaModel,
    request: SamplingRequest,
    thread_count: usize,
) -> GenerationResult<GenerationOutput> {
    validate_request(&request)?;

    let mut token_ids = request.prompt_tokens;
    let mut generated_token_ids = Vec::with_capacity(request.max_new_tokens);
    let mut finish_reason = FinishReason::MaxTokens;
    let mut rng = LcgRng::new(request.sampling.seed);

    if request.max_new_tokens == 0 {
        return Ok(GenerationOutput {
            token_ids,
            generated_token_ids,
            finish_reason,
        });
    }

    let mut cache = model.create_kv_cache();
    let mut logits = model.prefill_with_threads(&token_ids, &mut cache, thread_count)?;

    for step in 0..request.max_new_tokens {
        let next_token_id = sample_next_token(&logits, &token_ids, &request.sampling, &mut rng)?;
        token_ids.push(next_token_id);
        generated_token_ids.push(next_token_id);

        if request.eos_token_ids.contains(&next_token_id) {
            finish_reason = FinishReason::EosToken;
            break;
        }

        if matches_stop_sequence(&token_ids, &request.stop_token_sequences) {
            finish_reason = FinishReason::StopSequence;
            break;
        }

        if step + 1 < request.max_new_tokens {
            logits = model.decode_with_threads(next_token_id, &mut cache, thread_count)?;
        }
    }

    Ok(GenerationOutput {
        token_ids,
        generated_token_ids,
        finish_reason,
    })
}

fn sample_next_token(
    logits: &[f32],
    context_tokens: &[usize],
    config: &SamplingConfig,
    rng: &mut LcgRng,
) -> GenerationResult<usize> {
    validate_sampling_config(config)?;

    if logits.is_empty() {
        return Err(GenerationError::EmptyLogits);
    }

    let repeated_tokens = context_tokens.iter().copied().collect::<HashSet<_>>();
    let mut candidates = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(token_id, logit)| {
            if !logit.is_finite() {
                return Err(GenerationError::NonFiniteLogit {
                    index: token_id,
                    value: logit,
                });
            }

            Ok(Candidate {
                token_id,
                logit: apply_repetition_penalty(
                    logit,
                    repeated_tokens.contains(&token_id),
                    config.repetition_penalty.unwrap_or(1.0),
                ),
                probability: 0.0,
            })
        })
        .collect::<GenerationResult<Vec<_>>>()?;

    candidates.sort_by(|left, right| {
        right
            .logit
            .total_cmp(&left.logit)
            .then_with(|| left.token_id.cmp(&right.token_id))
    });

    if let Some(top_k) = config.top_k {
        candidates.truncate(top_k.min(candidates.len()));
    }

    if candidates.is_empty() {
        return Err(GenerationError::EmptyCandidates);
    }

    if config.temperature == 0.0 {
        return Ok(candidates[0].token_id);
    }

    apply_softmax(&mut candidates, config.temperature)?;

    if let Some(top_p) = config.top_p {
        truncate_top_p(&mut candidates, top_p);
    }

    draw_candidate(&candidates, rng)
}

fn validate_request(request: &SamplingRequest) -> GenerationResult<()> {
    if request.prompt_tokens.is_empty() {
        return Err(GenerationError::EmptyPrompt);
    }
    validate_sampling_config(&request.sampling)
}

fn validate_sampling_config(config: &SamplingConfig) -> GenerationResult<()> {
    if config.temperature < 0.0 || !config.temperature.is_finite() {
        return Err(GenerationError::InvalidSamplingConfig(
            "temperature must be finite and non-negative".to_owned(),
        ));
    }

    if matches!(config.top_k, Some(0)) {
        return Err(GenerationError::InvalidSamplingConfig(
            "top_k must be greater than zero".to_owned(),
        ));
    }

    if let Some(top_p) = config.top_p {
        if top_p <= 0.0 || top_p > 1.0 || !top_p.is_finite() {
            return Err(GenerationError::InvalidSamplingConfig(
                "top_p must be finite and within (0, 1]".to_owned(),
            ));
        }
    }

    if let Some(repetition_penalty) = config.repetition_penalty {
        if repetition_penalty < 1.0 || !repetition_penalty.is_finite() {
            return Err(GenerationError::InvalidSamplingConfig(
                "repetition_penalty must be finite and at least 1.0".to_owned(),
            ));
        }
    }

    Ok(())
}

fn apply_repetition_penalty(logit: f32, repeated: bool, penalty: f32) -> f32 {
    if !repeated || penalty == 1.0 {
        logit
    } else if logit > 0.0 {
        logit / penalty
    } else {
        logit * penalty
    }
}

fn apply_softmax(candidates: &mut [Candidate], temperature: f32) -> GenerationResult<()> {
    let max = candidates
        .iter()
        .map(|candidate| candidate.logit / temperature)
        .fold(f32::NEG_INFINITY, f32::max);

    let mut sum = 0.0;
    for candidate in candidates.iter_mut() {
        candidate.probability = (candidate.logit / temperature - max).exp();
        sum += candidate.probability;
    }

    if sum == 0.0 || !sum.is_finite() {
        return Err(GenerationError::EmptyCandidates);
    }

    for candidate in candidates.iter_mut() {
        candidate.probability /= sum;
    }

    candidates.sort_by(|left, right| {
        right
            .probability
            .total_cmp(&left.probability)
            .then_with(|| left.token_id.cmp(&right.token_id))
    });

    Ok(())
}

fn truncate_top_p(candidates: &mut Vec<Candidate>, top_p: f32) {
    let mut cumulative = 0.0;
    let mut keep = 0;

    for candidate in candidates.iter() {
        cumulative += candidate.probability;
        keep += 1;
        if cumulative >= top_p {
            break;
        }
    }

    candidates.truncate(keep.max(1));

    let sum = candidates
        .iter()
        .map(|candidate| candidate.probability)
        .sum::<f32>();
    if sum > 0.0 {
        for candidate in candidates.iter_mut() {
            candidate.probability /= sum;
        }
    }
}

fn draw_candidate(candidates: &[Candidate], rng: &mut LcgRng) -> GenerationResult<usize> {
    if candidates.is_empty() {
        return Err(GenerationError::EmptyCandidates);
    }

    let draw = rng.next_unit_f32();
    let mut cumulative = 0.0;
    for candidate in candidates {
        cumulative += candidate.probability;
        if draw <= cumulative {
            return Ok(candidate.token_id);
        }
    }

    Ok(candidates[candidates.len() - 1].token_id)
}

fn matches_stop_sequence(token_ids: &[usize], stop_sequences: &[Vec<usize>]) -> bool {
    stop_sequences.iter().any(|stop_sequence| {
        !stop_sequence.is_empty()
            && token_ids.len() >= stop_sequence.len()
            && token_ids[token_ids.len() - stop_sequence.len()..] == stop_sequence[..]
    })
}

impl LcgRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }

    fn next_unit_f32(&mut self) -> f32 {
        let value = self.next_u64() >> 40;
        value as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_model::{ModelResult, TinyModelLoader};

    const TINY_MODEL: &str = include_str!("../../../tests/fixtures/tiny_v1.ferrum");

    struct StaticModel {
        logits_by_position: Vec<Vec<f32>>,
    }

    impl CausalLanguageModel for StaticModel {
        fn vocab_size(&self) -> usize {
            self.logits_by_position[0].len()
        }

        fn forward_logits(&self, token_ids: &[usize]) -> ModelResult<Vec<f32>> {
            Ok(self.logits_by_position[token_ids.len() - 1].clone())
        }
    }

    #[test]
    fn temperature_zero_selects_argmax_after_repetition_penalty() {
        let mut rng = LcgRng::new(7);
        let config = SamplingConfig {
            temperature: 0.0,
            repetition_penalty: Some(4.0),
            ..SamplingConfig::default()
        };

        let token_id = sample_next_token(&[0.0, 8.0, 3.0], &[1], &config, &mut rng).unwrap();

        assert_eq!(token_id, 2);
    }

    #[test]
    fn top_k_limits_candidate_set() {
        let mut rng = LcgRng::new(1);
        let config = SamplingConfig {
            temperature: 1.0,
            top_k: Some(1),
            seed: 1,
            ..SamplingConfig::default()
        };

        let token_id = sample_next_token(&[0.0, 1.0, 3.0], &[], &config, &mut rng).unwrap();

        assert_eq!(token_id, 2);
    }

    #[test]
    fn sampled_generation_stops_on_token_sequence() {
        let model = StaticModel {
            logits_by_position: vec![
                vec![0.0, 3.0, 2.0, 0.0],
                vec![0.0, 0.0, 4.0, 0.0],
                vec![0.0, 0.0, 0.0, 5.0],
            ],
        };

        let output = generate_sampled(
            &model,
            SamplingRequest {
                prompt_tokens: vec![0],
                max_new_tokens: 3,
                eos_token_ids: Vec::new(),
                stop_token_sequences: vec![vec![1, 2]],
                sampling: SamplingConfig {
                    temperature: 0.0,
                    ..SamplingConfig::default()
                },
            },
        )
        .unwrap();

        assert_eq!(output.generated_token_ids, vec![1, 2]);
        assert_eq!(output.finish_reason, FinishReason::StopSequence);
    }

    #[test]
    fn sampled_generation_can_match_greedy_tiny_fixture() {
        let bundle = TinyModelLoader::load_str(TINY_MODEL).unwrap();
        let prompt_tokens = bundle.tokenizer.encode("hello").unwrap();
        let eos_token_id = bundle.tokenizer.token_id("<eos>").unwrap();

        let output = generate_sampled(
            &bundle.model,
            SamplingRequest {
                prompt_tokens,
                max_new_tokens: 3,
                eos_token_ids: vec![eos_token_id],
                stop_token_sequences: Vec::new(),
                sampling: SamplingConfig {
                    temperature: 0.0,
                    ..SamplingConfig::default()
                },
            },
        )
        .unwrap();

        assert_eq!(output.generated_token_ids, vec![2, 3]);
        assert_eq!(output.finish_reason, FinishReason::EosToken);
    }
}
