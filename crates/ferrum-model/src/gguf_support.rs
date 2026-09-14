use crate::Qwen35Plan;
use ferrum_format::{Architecture, GgufFile, ModelDescriptor};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufExecutionSupport {
    pub architecture: Architecture,
    pub runnable: bool,
    pub runtime: Option<GgufRuntimeKind>,
    pub features: Vec<String>,
    pub blockers: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufRuntimeKind {
    Llama,
}

impl GgufExecutionSupport {
    pub fn analyze(gguf: &GgufFile, descriptor: &ModelDescriptor) -> Self {
        match &descriptor.architecture {
            Architecture::Llama => analyze_llama(gguf, descriptor),
            Architecture::Qwen35 => analyze_qwen35(gguf, descriptor),
            Architecture::Qwen2 => unsupported_family(
                descriptor,
                "qwen2 loader/forward is not implemented yet",
                ["Qwen attention layout and q/k norm support must be mapped"],
            ),
            Architecture::Mistral => unsupported_family(
                descriptor,
                "mistral loader/forward is not implemented yet",
                ["Mistral sliding-window attention and tensor contract must be mapped"],
            ),
            Architecture::Custom(_) => unsupported_family(
                descriptor,
                "custom architecture loader/forward is not implemented yet",
                ["Add an architecture adapter before running generation/profile"],
            ),
        }
    }

    pub fn status_label(&self) -> &'static str {
        if self.runnable {
            "runnable"
        } else {
            "blocked"
        }
    }
}

impl std::fmt::Display for GgufRuntimeKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Llama => f.write_str("llama"),
        }
    }
}

fn analyze_llama(gguf: &GgufFile, descriptor: &ModelDescriptor) -> GgufExecutionSupport {
    let names = tensor_names(gguf);
    let mut blockers = Vec::new();

    let hidden = descriptor.metadata.hidden_size;
    let intermediate = descriptor.metadata.intermediate_size;
    let vocab = descriptor.metadata.vocab_size;
    let head_dim = hidden / descriptor.metadata.num_attention_heads;
    let kv_width = descriptor.metadata.num_kv_heads * head_dim;

    check_tensor(&names, &mut blockers, "token_embd.weight");
    check_tensor(&names, &mut blockers, "output_norm.weight");
    for layer_index in 0..descriptor.metadata.num_layers {
        let prefix = format!("blk.{layer_index}");
        for suffix in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            check_tensor(&names, &mut blockers, &format!("{prefix}.{suffix}"));
        }
    }

    if hidden == 0 || intermediate == 0 || vocab == 0 || kv_width == 0 {
        blockers.push("descriptor has zero-sized Llama dimensions".to_owned());
    }

    GgufExecutionSupport {
        architecture: descriptor.architecture.clone(),
        runnable: blockers.is_empty(),
        runtime: blockers.is_empty().then_some(GgufRuntimeKind::Llama),
        features: vec![
            "split attention q/k/v tensors".to_owned(),
            "SwiGLU MLP".to_owned(),
            "RoPE attention".to_owned(),
        ],
        blockers,
        notes: vec![
            "current low-memory path supports Llama GGUF with Q4_0/Q6_K/Q8_0/F16/F32 tensors"
                .to_owned(),
        ],
    }
}

fn analyze_qwen35(gguf: &GgufFile, descriptor: &ModelDescriptor) -> GgufExecutionSupport {
    let plan = Qwen35Plan::from_gguf(gguf, descriptor);

    let mut features = Vec::new();
    if plan.fused_attention_layers() > 0 {
        features.push(format!(
            "{} fused attention qkv layers",
            plan.fused_attention_layers()
        ));
    }
    if plan.split_attention_layers() > 0 {
        features.push(format!(
            "{} split attention q/k/v layers",
            plan.split_attention_layers()
        ));
    }
    if plan.hybrid_ssm_layers() > 0 {
        features.push(format!("{} SSM/hybrid layers", plan.hybrid_ssm_layers()));
    }
    if plan.full_attention_layers() > 0 {
        features.push(format!(
            "{} full-attention layers",
            plan.full_attention_layers()
        ));
    }
    if plan.nextn_layers() > 0 {
        features.push("next-token-prediction auxiliary layers".to_owned());
    }

    let missing_tensors = plan.missing_tensors();
    let mut blockers = vec![
        "Qwen35 generation runtime remains experimental until cache decode is validated against reference logits"
            .to_owned(),
        "Qwen35 linear-attention/SSM forward needs reference-logit validation before being runnable"
            .to_owned(),
        "Qwen35 MRoPE section handling needs logits validation against a reference runtime"
            .to_owned(),
    ];
    if plan.nextn_layers() > 0 {
        blockers.push("nextn/MTP tensors must be ignored safely or implemented".to_owned());
    }
    if !missing_tensors.is_empty() {
        blockers.push(format!(
            "Qwen35 planner found {} missing required tensors",
            missing_tensors.len()
        ));
    }

    let mut notes = vec![
        plan.summary(),
        plan.metadata_summary(),
        "Qwen35 inventory, guarded split full-attention forward, hybrid linear-attention forward, raw GGUF Q4_0/Q8_0/Q6_K layer linear kernels, prefix-scoped recurrent/KV caches, base-layer dispatcher, output_norm, file-backed embeddings, chunked/candidate/cached/bootstrapped lm-head top logits, qwen35-forward reference-logit CSV import/export validation, and experimental greedy qwen35-generate exist; validated real generation remains blocked"
            .to_owned(),
        "this GGUF can be inspected, but generation/profile requires a Qwen35 runtime adapter"
            .to_owned(),
    ];
    if !plan.layout_warnings.is_empty() {
        notes.push(format!(
            "Qwen35 planner warnings: {}",
            plan.layout_warnings.join("; ")
        ));
    }
    if !missing_tensors.is_empty() {
        notes.push(format!(
            "Qwen35 missing tensors: {}",
            missing_tensors.join("; ")
        ));
    }

    GgufExecutionSupport {
        architecture: descriptor.architecture.clone(),
        runnable: false,
        runtime: None,
        features,
        blockers,
        notes,
    }
}

fn unsupported_family<const N: usize>(
    descriptor: &ModelDescriptor,
    blocker: &str,
    notes: [&str; N],
) -> GgufExecutionSupport {
    GgufExecutionSupport {
        architecture: descriptor.architecture.clone(),
        runnable: false,
        runtime: None,
        features: Vec::new(),
        blockers: vec![blocker.to_owned()],
        notes: notes.into_iter().map(str::to_owned).collect(),
    }
}

fn tensor_names(gguf: &GgufFile) -> HashSet<&str> {
    gguf.tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect()
}

fn check_tensor(names: &HashSet<&str>, blockers: &mut Vec<String>, name: &str) {
    if !names.contains(name) {
        blockers.push(format!("missing required tensor: {name}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_format::{GgmlType, GgufTensorInfo};

    #[test]
    fn qwen35_analysis_reports_hybrid_blockers() {
        let gguf = GgufFile {
            version: 3,
            metadata: Vec::new(),
            tensors: vec![
                tensor("token_embd.weight"),
                tensor("blk.0.attn_qkv.weight"),
                tensor("blk.0.attn_gate.weight"),
                tensor("blk.0.ssm_out.weight"),
                tensor("blk.0.attn_q_norm.weight"),
                tensor("blk.64.nextn.hnorm.weight"),
            ],
            alignment: 32,
            tensor_data_offset: 1024,
            file_len: 2048,
        };
        let descriptor = ModelDescriptor {
            format_version: 3,
            architecture: Architecture::Qwen35,
            metadata: metadata_with_layers(65),
            tokenizer: ferrum_format::TokenizerDescriptor {
                kind: ferrum_format::TokenizerKind::Ggml,
                vocab_size: 8,
                bos_token_id: Some(1),
                eos_token_id: Some(2),
            },
            tensors: Vec::new(),
        };

        let support = GgufExecutionSupport::analyze(&gguf, &descriptor);

        assert!(!support.runnable);
        assert!(support
            .features
            .iter()
            .any(|feature| feature.contains("SSM")));
        assert!(support
            .blockers
            .iter()
            .any(|blocker| blocker.contains("generation runtime")));
        assert!(support
            .blockers
            .iter()
            .any(|blocker| blocker.contains("nextn")));
    }

    fn tensor(name: &str) -> GgufTensorInfo {
        GgufTensorInfo {
            name: name.to_owned(),
            shape: vec![1],
            tensor_type: GgmlType::F32,
            relative_offset: 0,
            absolute_offset: 1024,
            byte_len: Some(4),
        }
    }

    fn metadata_with_layers(num_layers: usize) -> ferrum_format::ModelMetadata {
        ferrum_format::ModelMetadata {
            name: "test".to_owned(),
            context_length: 8,
            embedding_size: 4,
            hidden_size: 4,
            intermediate_size: 8,
            num_layers,
            num_attention_heads: 2,
            num_kv_heads: 1,
            vocab_size: 8,
            rope_theta: 10_000.0,
            rms_norm_epsilon: 1.0e-5,
        }
    }
}
