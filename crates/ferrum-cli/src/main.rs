use ferrum_format::{Architecture, FormatError, GgmlType, GgufFile, ModelDescriptor};
use ferrum_generation::{
    generate_sampled, generate_sampled_quantized_with_kv_cache_and_threads,
    generate_sampled_with_kv_cache_and_threads, FinishReason, SamplingConfig, SamplingRequest,
};
use ferrum_kernels_cuda::CudaRuntime;
use ferrum_model::{
    CausalLanguageModel, GgufExecutionSupport, LlamaGgufLoader, LlamaModel, ModelError,
    QuantizedLlamaModel, QuantizedTinyTransformer, Qwen35ChunkedLogits, Qwen35GgufLoader,
    Qwen35Inventory, Qwen35OutputProjectionIndex, Qwen35OutputProjectionIndexConfig,
    Qwen35OutputProjectionIndexQ8Values, Qwen35OutputRowCache, Qwen35ProjectionFeatureSelection,
    Qwen35ProjectionFeatureSpan, Qwen35ProjectionIndexValueQuantization, Qwen35TopLogitsConfig,
    TinyModelLoader, TinyTransformer, TinyWeightQuantization,
};
use ferrum_quant::{Q4Tensor, Q8Tensor, QuantError, DEFAULT_Q4_BLOCK_SIZE, DEFAULT_Q8_BLOCK_SIZE};
use ferrum_tensor::Tensor;
use ferrum_tokenizer::{GgufTokenizer, TinyTokenizer, TokenizerError};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::error::Error;
use std::fmt;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> CliResult<()> {
    let command = CliCommand::parse(env::args().skip(1))?;

    match command {
        CliCommand::Run(options) => run_generation(options),
        CliCommand::Inspect(options) => run_inspect(options),
        CliCommand::LlamaForward(options) => run_llama_forward(options),
        CliCommand::Qwen35Embed(options) => run_qwen35_embed(options),
        CliCommand::Qwen35LmHead(options) => run_qwen35_lm_head(options),
        CliCommand::Qwen35LmIndex(options) => run_qwen35_lm_index(options),
        CliCommand::Qwen35IndexValidate(options) => run_qwen35_index_validate(options),
        CliCommand::Qwen35IndexSweep(options) => run_qwen35_index_sweep(options),
        CliCommand::Qwen35IndexSelect(options) => run_qwen35_index_select(options),
        CliCommand::Qwen35Forward(options) => run_qwen35_forward(options),
        CliCommand::Qwen35Generate(options) => run_qwen35_generate(options),
        CliCommand::Q8Report(options) => run_q8_report(options),
        CliCommand::Q4Report(options) => run_q4_report(options),
        CliCommand::CudaInfo => run_cuda_info(),
    }
}

fn run_generation(options: RunOptions) -> CliResult<()> {
    if is_gguf_model_path(&options.model_path) {
        run_llama_gguf_generation(options)
    } else {
        run_tiny_generation(options)
    }
}

fn run_tiny_generation(options: RunOptions) -> CliResult<()> {
    let bundle = TinyModelLoader::load_path(&options.model_path)?;
    if let Some(quantization) = options.quantization {
        let block_size = options
            .quant_block_size
            .unwrap_or_else(|| quantization.default_block_size());
        let quantized = bundle.quantize(quantization, block_size)?;
        return run_tiny_model_generation(
            TinyGenerationModel::Quantized(&quantized.model, options.thread_count),
            &quantized.tokenizer,
            quantized.model.config().name.as_str(),
            &options,
        );
    }

    run_tiny_model_generation(
        TinyGenerationModel::F32(&bundle.model, options.thread_count),
        &bundle.tokenizer,
        bundle.model.config().name.as_str(),
        &options,
    )
}

fn run_tiny_model_generation(
    model: TinyGenerationModel<'_>,
    tokenizer: &TinyTokenizer,
    model_name: &str,
    options: &RunOptions,
) -> CliResult<()> {
    if options.interactive {
        run_interactive(model, tokenizer, model_name, options)
    } else {
        let prompt = options.prompt.as_deref().ok_or(CliError::MissingPrompt)?;
        let output = generate_text(model, tokenizer, prompt, options)?;
        println!("{output}");
        Ok(())
    }
}

fn run_llama_gguf_generation(options: RunOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    ensure_gguf_runtime_support(&gguf)?;
    let tokenizer = GgufTokenizer::from_gguf(&gguf)?;

    if let Some(quantization) = options.quantization {
        let block_size = options
            .quant_block_size
            .unwrap_or_else(|| quantization.default_block_size());
        let quantized =
            LlamaGgufLoader::load_quantized_path(&options.model_path, quantization, block_size)?;
        return run_llama_gguf_model_generation(
            LlamaGenerationModel::Quantized(&quantized, options.thread_count),
            &tokenizer,
            &options,
        );
    }

    let model = LlamaGgufLoader::load_path(&options.model_path)?;
    run_llama_gguf_model_generation(
        LlamaGenerationModel::F32(&model, options.thread_count),
        &tokenizer,
        &options,
    )
}

fn run_llama_gguf_model_generation(
    model: LlamaGenerationModel<'_>,
    tokenizer: &GgufTokenizer,
    options: &RunOptions,
) -> CliResult<()> {
    if options.interactive {
        run_llama_gguf_interactive(model, tokenizer, options)
    } else {
        let prompt = options.prompt.as_deref().ok_or(CliError::MissingPrompt)?;
        let output = generate_gguf_text(model, tokenizer, prompt, options)?;
        println!("{output}");
        Ok(())
    }
}

fn run_inspect(options: InspectOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;

    println!("format: GGUF");
    println!("version: {}", gguf.version);
    println!("file_bytes: {}", gguf.file_len);
    println!("alignment: {}", gguf.alignment);
    println!("tensor_data_offset: {}", gguf.tensor_data_offset);
    println!("metadata_count: {}", gguf.metadata.len());
    println!("tensor_count: {}", gguf.tensors.len());
    let tensor_payload_bytes = gguf_tensor_payload_bytes(&gguf);
    let tensor_f32_equivalent_bytes = gguf_tensor_f32_equivalent_bytes(&gguf)?;
    println!("tensor_payload_bytes: {tensor_payload_bytes}");
    println!(
        "tensor_payload_mb: {:.3}",
        bytes_to_mib(tensor_payload_bytes)
    );
    println!("tensor_f32_equivalent_bytes: {tensor_f32_equivalent_bytes}");
    println!(
        "tensor_f32_equivalent_mb: {:.3}",
        bytes_to_mib(tensor_f32_equivalent_bytes)
    );

    if options.show_metadata {
        println!();
        println!("metadata:");
        for metadata in &gguf.metadata {
            println!("  {} = {}", metadata.key, metadata.value);
        }
    }

    println!();
    println!("tensors:");
    for tensor in &gguf.tensors {
        let byte_len = tensor
            .byte_len
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        println!(
            "  {} {:?} {} offset={} bytes={}",
            tensor.name, tensor.shape, tensor.tensor_type, tensor.absolute_offset, byte_len
        );
    }

    println!();
    match ModelDescriptor::from_gguf(&gguf) {
        Ok(descriptor) => {
            print_model_descriptor(&descriptor);
            println!();
            print_execution_support(&GgufExecutionSupport::analyze(&gguf, &descriptor));
            if descriptor.architecture == Architecture::Qwen35 {
                println!();
                match Qwen35GgufLoader::load_inventory_from_gguf(
                    &options.model_path,
                    &gguf,
                    descriptor.clone(),
                ) {
                    Ok(inventory) => print_qwen35_inventory(&inventory),
                    Err(error) => println!("qwen35_inventory: unavailable ({error})"),
                }
            }
        }
        Err(error) => println!("descriptor: unavailable ({error})"),
    }

    Ok(())
}

fn gguf_tensor_payload_bytes(gguf: &GgufFile) -> u128 {
    gguf.tensors
        .iter()
        .filter_map(|tensor| tensor.byte_len)
        .map(u128::from)
        .sum()
}

fn gguf_tensor_f32_equivalent_bytes(gguf: &GgufFile) -> CliResult<u128> {
    gguf.tensors.iter().try_fold(0u128, |total, tensor| {
        let elements = tensor.element_count()?;
        Ok(total + u128::from(elements) * 4)
    })
}

fn bytes_to_mib(bytes: u128) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn print_model_descriptor(descriptor: &ModelDescriptor) {
    println!("descriptor:");
    println!("  architecture: {}", descriptor.architecture);
    println!("  model: {}", descriptor.metadata.name);
    println!("  context_length: {}", descriptor.metadata.context_length);
    println!("  hidden_size: {}", descriptor.metadata.hidden_size);
    println!(
        "  intermediate_size: {}",
        descriptor.metadata.intermediate_size
    );
    println!("  layers: {}", descriptor.metadata.num_layers);
    println!(
        "  attention_heads: {}",
        descriptor.metadata.num_attention_heads
    );
    println!("  kv_heads: {}", descriptor.metadata.num_kv_heads);
    println!("  vocab_size: {}", descriptor.metadata.vocab_size);
    println!("  tokenizer: {}", descriptor.tokenizer.kind);
    println!("  descriptor_tensors: {}", descriptor.tensors.len());
}

fn print_execution_support(support: &GgufExecutionSupport) {
    println!("execution_support:");
    println!("  status: {}", support.status_label());
    println!("  architecture: {}", support.architecture);
    let runtime = support
        .runtime
        .map(|runtime| runtime.to_string())
        .unwrap_or_else(|| "none".to_owned());
    println!("  runtime: {runtime}");

    if !support.features.is_empty() {
        println!("  detected_features:");
        for feature in &support.features {
            println!("    - {feature}");
        }
    }

    if !support.blockers.is_empty() {
        println!("  blockers:");
        for blocker in &support.blockers {
            println!("    - {blocker}");
        }
    }

    if !support.notes.is_empty() {
        println!("  notes:");
        for note in &support.notes {
            println!("    - {note}");
        }
    }
}

fn print_qwen35_inventory(inventory: &Qwen35Inventory) {
    println!("qwen35_inventory:");
    println!("  file_backed: true");
    println!("  resident_bytes: {}", inventory.resident_bytes());
    println!("  referenced_tensors: {}", inventory.tensor_count());
    println!(
        "  referenced_payload_bytes: {}",
        inventory.file_backed_payload_bytes()
    );
    match inventory.estimated_recurrent_cache_bytes() {
        Ok(bytes) => println!("  estimated_recurrent_cache_bytes: {bytes}"),
        Err(error) => println!("  estimated_recurrent_cache_bytes: unavailable ({error})"),
    }
    match inventory.estimated_full_attention_cache_bytes(1) {
        Ok(bytes) => println!("  estimated_full_attention_cache_bytes_per_token: {bytes}"),
        Err(error) => {
            println!("  estimated_full_attention_cache_bytes_per_token: unavailable ({error})")
        }
    }
    match inventory.estimated_runtime_cache_bytes(1) {
        Ok(bytes) => println!("  estimated_runtime_cache_bytes_for_one_token: {bytes}"),
        Err(error) => {
            println!("  estimated_runtime_cache_bytes_for_one_token: unavailable ({error})")
        }
    }
    match inventory.token_embedding_matrix_shape() {
        Ok((vocab_size, hidden_size)) => {
            println!("  token_embedding_internal_shape: [{vocab_size}, {hidden_size}]");
            if vocab_size > 0 {
                match inventory.token_embedding_lookup_read_bytes(&[0]) {
                    Ok(bytes) => println!("  token_embedding_read_bytes_per_token: {bytes}"),
                    Err(error) => {
                        println!("  token_embedding_read_bytes_per_token: unavailable ({error})")
                    }
                }
            }
        }
        Err(error) => println!("  token_embedding_internal_shape: unavailable ({error})"),
    }
    match inventory.output_projection_matrix_shape() {
        Ok((vocab_size, hidden_size)) => {
            println!("  output_projection_internal_shape: [{vocab_size}, {hidden_size}]");
            match inventory.output_projection_read_bytes() {
                Ok(bytes) => println!("  output_projection_read_bytes_full_vocab: {bytes}"),
                Err(error) => {
                    println!("  output_projection_read_bytes_full_vocab: unavailable ({error})")
                }
            }
        }
        Err(error) => println!("  output_projection_internal_shape: unavailable ({error})"),
    }
    println!("  layers: {}", inventory.layers.len());
    println!("  base_layers: {}", inventory.plan.base_layer_count);
    println!(
        "  hybrid_ssm_layers: {}",
        inventory.plan.hybrid_ssm_layers()
    );
    println!(
        "  full_attention_layers: {}",
        inventory.plan.full_attention_layers()
    );
    println!(
        "  fused_attention_layers: {}",
        inventory.plan.fused_attention_layers()
    );
    println!(
        "  split_attention_layers: {}",
        inventory.plan.split_attention_layers()
    );
    println!("  nextn_layers: {}", inventory.plan.nextn_layers());
    if let Some(layer_index) = inventory.layers.iter().position(|layer| {
        layer.kind == ferrum_model::Qwen35LayerKind::HybridSsmAttention
            && layer.attention_layout == Some(ferrum_model::Qwen35AttentionLayout::FusedQkv)
    }) {
        println!("  first_hybrid_layer: {layer_index}");
        match inventory.linear_attention_layer_shape_plan(layer_index) {
            Ok(plan) => {
                println!("  linear_attention_shape:");
                println!("    conv_kernel: {}", plan.conv_kernel);
                println!("    state_size: {}", plan.state_size);
                println!("    group_count: {}", plan.group_count);
                println!("    time_step_rank: {}", plan.time_step_rank);
                println!("    inner_size: {}", plan.inner_size);
                println!("    key_width: {}", plan.key_width);
                println!("    value_head_dim: {}", plan.value_head_dim);
                println!("    value_width: {}", plan.value_width);
                println!("    conv_width: {}", plan.conv_width);
            }
            Err(error) => println!("  linear_attention_shape: unavailable ({error})"),
        }
    }
}

fn run_llama_forward(options: LlamaForwardOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    ensure_gguf_runtime_support(&gguf)?;
    let token_ids = options.resolve_token_ids(&gguf)?;
    let model = LlamaGgufLoader::load_path(&options.model_path)?;
    let logits = model.forward_logits_with_threads(&token_ids, options.thread_count)?;
    let top = top_logits(&logits, options.top);

    println!("model: {}", model.config().name);
    println!("backend: CPU scalar");
    println!("tokens: {:?}", token_ids);
    println!("logits_count: {}", logits.len());
    println!("top_logits:");
    for (token_id, logit) in top {
        println!("  token_id={token_id} logit={logit:.6}");
    }

    Ok(())
}

fn run_qwen35_embed(options: Qwen35EmbedOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    let descriptor = ModelDescriptor::from_gguf(&gguf)?;
    let token_ids = options.resolve_token_ids(&gguf)?;
    let inventory =
        Qwen35GgufLoader::load_inventory_from_gguf(&options.model_path, &gguf, descriptor)?;
    let (vocab_size, hidden_size) = inventory.token_embedding_matrix_shape()?;
    let read_bytes = inventory.token_embedding_lookup_read_bytes(&token_ids)?;
    let embeddings = inventory.embed_tokens(&token_ids)?;

    println!("model: {}", inventory.descriptor.metadata.name);
    println!("architecture: {}", inventory.descriptor.architecture);
    println!("tokens: {:?}", token_ids);
    println!(
        "token_embedding_tensor: {} {:?} {}",
        inventory.token_embedding.name,
        inventory.token_embedding.shape,
        inventory.token_embedding.tensor_type
    );
    println!("token_embedding_internal_shape: [{vocab_size}, {hidden_size}]");
    println!("disk_read_bytes: {read_bytes}");
    println!(
        "resident_embedding_bytes: {}",
        std::mem::size_of_val(embeddings.as_slice())
    );
    println!("embedding_shape: {:?}", embeddings.shape().dims());
    println!("embedding_checksum: {:016x}", tensor_checksum(&embeddings));

    if options.preview > 0 {
        let preview = embeddings
            .as_slice()
            .iter()
            .take(options.preview)
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>();
        println!("embedding_preview: [{}]", preview.join(", "));
    }

    Ok(())
}

fn run_qwen35_lm_head(options: Qwen35LmHeadOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    let descriptor = ModelDescriptor::from_gguf(&gguf)?;
    let token_ids = options.resolve_token_ids(&gguf)?;
    let inventory =
        Qwen35GgufLoader::load_inventory_from_gguf(&options.model_path, &gguf, descriptor)?;
    let embeddings = inventory.embed_tokens(&token_ids)?;
    let logits = inventory.top_output_logits_from_hidden_with_row_limit(
        &embeddings,
        options.top,
        options.chunk_rows,
        options.limit_rows,
    )?;
    let (vocab_size, hidden_size) = inventory.output_projection_matrix_shape()?;

    println!("model: {}", inventory.descriptor.metadata.name);
    println!("architecture: {}", inventory.descriptor.architecture);
    println!("tokens: {:?}", token_ids);
    println!("hidden_source: token_embedding_last_row");
    println!(
        "output_tensor: {} {}",
        logits.tensor_name, logits.tensor_type
    );
    println!("output_internal_shape: [{vocab_size}, {hidden_size}]");
    println!("processed_rows: {}", logits.processed_rows);
    println!("disk_read_bytes: {}", logits.disk_read_bytes);
    println!("max_raw_chunk_bytes: {}", logits.max_raw_chunk_bytes);
    println!(
        "max_decoded_chunk_bytes: {}",
        logits.max_decoded_chunk_bytes
    );
    println!("top_logits:");
    for top in &logits.top_logits {
        println!("  token_id={} logit={:.6}", top.token_id, top.logit);
    }

    Ok(())
}

fn run_qwen35_lm_index(options: Qwen35LmIndexOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    let descriptor = ModelDescriptor::from_gguf(&gguf)?;
    let inventory =
        Qwen35GgufLoader::load_inventory_from_gguf(&options.model_path, &gguf, descriptor)?;
    let index = inventory.build_output_projection_index(Qwen35OutputProjectionIndexConfig {
        feature_count: options.feature_count,
        chunk_rows: options.chunk_rows,
        row_limit: options.limit_rows,
        feature_selection: options.feature_selection,
        value_quantization: options.value_quantization,
    })?;
    write_qwen35_lm_index(&options.output_path, &index)?;

    println!("model: {}", inventory.descriptor.metadata.name);
    println!("architecture: {}", inventory.descriptor.architecture);
    println!("output_index_path: {}", options.output_path.display());
    println!("output_tensor: {}", index.tensor_name);
    println!("vocab_size: {}", index.vocab_size);
    println!("indexed_rows: {}", index.processed_rows);
    println!("hidden_size: {}", index.hidden_size);
    println!("feature_count: {}", index.feature_count());
    println!(
        "feature_selection: {}",
        feature_selection_name(options.feature_selection)
    );
    println!(
        "index_quantization: {}",
        index_value_quantization_name(index.value_quantization())
    );
    println!("resident_index_bytes: {}", index.resident_bytes());
    println!("source_lm_head_read_bytes: {}", index.disk_read_bytes);
    println!("max_raw_chunk_bytes: {}", index.max_raw_chunk_bytes);
    println!("max_decoded_chunk_bytes: {}", index.max_decoded_chunk_bytes);

    Ok(())
}

fn run_qwen35_index_validate(options: Qwen35IndexValidateOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    let descriptor = ModelDescriptor::from_gguf(&gguf)?;
    let token_ids = options.resolve_token_ids(&gguf)?;
    let inventory =
        Qwen35GgufLoader::load_inventory_from_gguf(&options.model_path, &gguf, descriptor)?;
    if options.layer_prefix > inventory.plan.base_layer_count {
        return Err(CliError::InvalidValue {
            flag: "--layer-prefix",
            value: options.layer_prefix.to_string(),
            message: format!(
                "must be <= base layer count {}",
                inventory.plan.base_layer_count
            ),
        });
    }

    let index = read_qwen35_lm_index(&options.candidate_index_path)?;
    let (vocab_size, hidden_size) = inventory.output_projection_matrix_shape()?;
    ensure_qwen35_candidate_index_matches_output(&index, vocab_size, hidden_size)?;

    let context_capacity = options.context_capacity.unwrap_or(token_ids.len().max(1));
    if context_capacity == 0 || context_capacity < token_ids.len() {
        return Err(CliError::InvalidValue {
            flag: "--context-capacity",
            value: context_capacity.to_string(),
            message: format!("must be >= token count {}", token_ids.len()),
        });
    }

    let estimated_cache_bytes = inventory
        .estimated_runtime_cache_bytes_for_prefix(options.layer_prefix, context_capacity)?;
    let mut cache = inventory
        .new_recurrent_cache_prefix_with_full_attention(options.layer_prefix, context_capacity)?;
    let hidden = inventory.forward_tokens_to_hidden_prefix_with_cache(
        &token_ids,
        options.thread_count,
        &mut cache,
        options.layer_prefix,
    )?;
    let normalized = inventory.normalize_output_hidden(&hidden)?;
    let exact = inventory.top_output_logits_from_hidden_with_row_limit(
        &normalized,
        options.top,
        options.chunk_rows,
        options.limit_rows,
    )?;
    let candidate_counts = options.resolved_index_candidate_counts();
    let (candidate_cache, validations) = qwen35_validate_index_candidate_counts(
        &inventory,
        &index,
        &normalized,
        &exact,
        &candidate_counts,
        options.top,
    )?;
    let primary_validation = validations
        .last()
        .expect("validated candidate counts must not be empty");

    println!("model: {}", inventory.descriptor.metadata.name);
    println!("architecture: {}", inventory.descriptor.architecture);
    println!("tokens: {:?}", token_ids);
    println!("layer_prefix: {}", options.layer_prefix);
    println!("context_capacity: {context_capacity}");
    println!("estimated_cache_bytes: {estimated_cache_bytes}");
    println!("allocated_cache_bytes: {}", cache.allocated_bytes());
    println!(
        "candidate_index_path: {}",
        options.candidate_index_path.display()
    );
    println!("candidate_index_rows: {}", index.processed_rows);
    println!("candidate_index_features: {}", index.feature_count());
    println!(
        "candidate_index_quantization: {}",
        index_value_quantization_name(index.value_quantization())
    );
    println!("candidate_index_resident_bytes: {}", index.resident_bytes());
    println!(
        "index_candidate_count: {}",
        primary_validation.index_candidate_count
    );
    if validations.len() > 1 {
        println!(
            "index_candidate_counts: {}",
            format_usize_list(
                validations
                    .iter()
                    .map(|validation| validation.index_candidate_count)
            )
        );
    }
    println!("exact_processed_rows: {}", exact.processed_rows);
    println!("exact_lm_head_read_bytes: {}", exact.disk_read_bytes);
    println!(
        "verified_lm_head_read_bytes: {}",
        candidate_cache.disk_read_bytes()
    );
    println!("verified_candidate_cache_rows: {}", candidate_cache.len());
    println!("recovered_top1: {}", primary_validation.recovered_top1);
    println!(
        "recovered_exact_top_count: {}",
        primary_validation.recovered_exact_top_count
    );
    println!("exact_top_logits:");
    for top in &exact.top_logits {
        println!("  token_id={} logit={:.6}", top.token_id, top.logit);
    }
    println!("verified_candidate_top_logits:");
    for top in &primary_validation.verified.top_logits {
        println!("  token_id={} logit={:.6}", top.token_id, top.logit);
    }
    if validations.len() > 1 {
        println!("candidate_sweep:");
        for validation in &validations {
            let (verified_top1_token_id, verified_top1_logit) = validation
                .verified
                .top_logits
                .first()
                .map(|top| (top.token_id.to_string(), format!("{:.6}", top.logit)))
                .unwrap_or_else(|| ("none".to_owned(), "none".to_owned()));
            println!(
                "  index_candidates={} effective_candidates={} recovered_top1={} recovered_exact_top_count={} verified_top1_token_id={} verified_top1_logit={}",
                validation.index_candidate_count,
                validation.effective_candidate_count,
                validation.recovered_top1,
                validation.recovered_exact_top_count,
                verified_top1_token_id,
                verified_top1_logit
            );
        }
    }

    Ok(())
}

fn run_qwen35_index_sweep(options: Qwen35IndexSweepOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    let descriptor = ModelDescriptor::from_gguf(&gguf)?;
    let inputs = options.resolve_inputs(&gguf)?;
    let inventory =
        Qwen35GgufLoader::load_inventory_from_gguf(&options.model_path, &gguf, descriptor)?;
    if options.layer_prefix > inventory.plan.base_layer_count {
        return Err(CliError::InvalidValue {
            flag: "--layer-prefix",
            value: options.layer_prefix.to_string(),
            message: format!(
                "must be <= base layer count {}",
                inventory.plan.base_layer_count
            ),
        });
    }

    let (vocab_size, hidden_size) = inventory.output_projection_matrix_shape()?;
    let mut indexes = Vec::with_capacity(options.candidate_index_paths.len());
    for path in &options.candidate_index_paths {
        let index = read_qwen35_lm_index(path)?;
        ensure_qwen35_candidate_index_matches_output(&index, vocab_size, hidden_size)?;
        indexes.push(Qwen35IndexSweepLoadedIndex {
            path: path.clone(),
            index,
        });
    }

    let mut csv = String::from(
        "input_index,input_kind,input_label,input_token_ids,prompt_tokens,candidate_index_path,candidate_index_rows,candidate_index_features,candidate_index_quantization,candidate_index_resident_bytes,index_candidates,effective_candidates,exact_processed_rows,exact_lm_head_read_bytes,estimated_verified_lm_head_read_bytes,sweep_verified_lm_head_read_bytes,verified_candidate_cache_rows,recovered_top1,recovered_exact_top_count,exact_top1_token_id,exact_top1_logit,verified_top1_token_id,verified_top1_logit,layer_prefix,context_capacity,estimated_cache_bytes,allocated_cache_bytes\n",
    );

    for (input_index, input) in inputs.iter().enumerate() {
        let context_capacity = options
            .context_capacity
            .unwrap_or(input.token_ids.len().max(1));
        if context_capacity < input.token_ids.len() {
            return Err(CliError::InvalidValue {
                flag: "--context-capacity",
                value: context_capacity.to_string(),
                message: format!("must be >= token count {}", input.token_ids.len()),
            });
        }

        let estimated_cache_bytes = inventory
            .estimated_runtime_cache_bytes_for_prefix(options.layer_prefix, context_capacity)?;
        let mut cache = inventory.new_recurrent_cache_prefix_with_full_attention(
            options.layer_prefix,
            context_capacity,
        )?;
        let hidden = inventory.forward_tokens_to_hidden_prefix_with_cache(
            &input.token_ids,
            options.thread_count,
            &mut cache,
            options.layer_prefix,
        )?;
        let normalized = inventory.normalize_output_hidden(&hidden)?;
        let exact = inventory.top_output_logits_from_hidden_with_row_limit(
            &normalized,
            options.top,
            options.chunk_rows,
            options.limit_rows,
        )?;
        let allocated_cache_bytes = cache.allocated_bytes();

        for loaded_index in &indexes {
            let (candidate_cache, validations) = qwen35_validate_index_candidate_counts(
                &inventory,
                &loaded_index.index,
                &normalized,
                &exact,
                &options.index_candidate_counts,
                options.top,
            )?;

            for validation in &validations {
                append_qwen35_index_sweep_csv_row(
                    &mut csv,
                    Qwen35IndexSweepCsvRow {
                        input_index,
                        input,
                        index_path: &loaded_index.path,
                        index: &loaded_index.index,
                        exact: &exact,
                        validation,
                        candidate_cache: &candidate_cache,
                        layer_prefix: options.layer_prefix,
                        context_capacity,
                        estimated_cache_bytes,
                        allocated_cache_bytes,
                    },
                );
            }
        }
    }

    if let Some(path) = &options.output_path {
        std::fs::write(path, csv)?;
        println!("wrote_qwen35_index_sweep: {}", path.display());
    } else {
        print!("{csv}");
    }

    Ok(())
}

fn run_qwen35_index_select(options: Qwen35IndexSelectOptions) -> CliResult<()> {
    let records = read_qwen35_index_sweep_csv(&options.sweep_path)?;
    let mut summaries = summarize_qwen35_index_sweep_records(&records)?;
    summaries.sort_by(compare_qwen35_index_profile_summaries);
    let recommendation = summaries
        .iter()
        .filter(|summary| {
            summary.top1_rate >= options.min_top1_rate
                && options
                    .max_index_bytes
                    .is_none_or(|max| summary.candidate_index_resident_bytes <= max)
                && options
                    .max_verify_bytes
                    .is_none_or(|max| summary.estimated_verified_lm_head_read_bytes <= max)
        })
        .min_by(|left, right| compare_qwen35_index_profile_cost(left, right));

    println!("sweep_csv: {}", options.sweep_path.display());
    println!(
        "input_count: {}",
        summaries.first().map_or(0, |s| s.total_inputs)
    );
    println!("record_count: {}", records.len());
    println!("profile_count: {}", summaries.len());
    println!("min_top1_rate: {:.3}", options.min_top1_rate);
    if let Some(max_index_bytes) = options.max_index_bytes {
        println!("max_index_bytes: {max_index_bytes}");
    }
    if let Some(max_verify_bytes) = options.max_verify_bytes {
        println!("max_verify_bytes: {max_verify_bytes}");
    }

    if let Some(summary) = recommendation {
        println!("recommended:");
        print_qwen35_index_profile_summary(summary, "  ");
    } else {
        println!("recommended: none");
        if let Some(best_available) = summaries.first() {
            println!("best_available:");
            print_qwen35_index_profile_summary(best_available, "  ");
        }
    }

    println!("profiles:");
    for summary in summaries.iter().take(options.show_count) {
        print_qwen35_index_profile_summary(summary, "  ");
    }

    Ok(())
}

fn run_qwen35_forward(options: Qwen35ForwardOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    let descriptor = ModelDescriptor::from_gguf(&gguf)?;
    let token_ids = options.resolve_token_ids(&gguf)?;
    let inventory =
        Qwen35GgufLoader::load_inventory_from_gguf(&options.model_path, &gguf, descriptor)?;
    if options.layer_prefix > inventory.plan.base_layer_count {
        return Err(CliError::InvalidValue {
            flag: "--layer-prefix",
            value: options.layer_prefix.to_string(),
            message: format!(
                "must be <= base layer count {}",
                inventory.plan.base_layer_count
            ),
        });
    }

    let context_capacity = options.context_capacity.unwrap_or(token_ids.len().max(1));
    if context_capacity == 0 || context_capacity < token_ids.len() {
        return Err(CliError::InvalidValue {
            flag: "--context-capacity",
            value: context_capacity.to_string(),
            message: format!("must be >= token count {}", token_ids.len()),
        });
    }

    let estimated_cache_bytes = inventory
        .estimated_runtime_cache_bytes_for_prefix(options.layer_prefix, context_capacity)?;
    let mut cache = inventory
        .new_recurrent_cache_prefix_with_full_attention(options.layer_prefix, context_capacity)?;
    let hidden = inventory.forward_tokens_to_hidden_prefix_with_cache(
        &token_ids,
        options.thread_count,
        &mut cache,
        options.layer_prefix,
    )?;
    let normalized = inventory.normalize_output_hidden(&hidden)?;
    let logits = inventory.top_output_logits_from_hidden_with_row_limit(
        &normalized,
        options.top,
        options.chunk_rows,
        options.limit_rows,
    )?;
    let (vocab_size, hidden_size) = inventory.output_projection_matrix_shape()?;

    println!("model: {}", inventory.descriptor.metadata.name);
    println!("architecture: {}", inventory.descriptor.architecture);
    println!("tokens: {:?}", token_ids);
    println!("layer_prefix: {}", options.layer_prefix);
    println!("base_layers: {}", inventory.plan.base_layer_count);
    println!("context_capacity: {context_capacity}");
    println!("thread_count: {}", options.thread_count);
    println!("estimated_cache_bytes: {estimated_cache_bytes}");
    println!("allocated_cache_bytes: {}", cache.allocated_bytes());
    println!("hidden_shape: {:?}", hidden.shape().dims());
    println!("hidden_checksum: {:016x}", tensor_checksum(&hidden));
    println!(
        "normalized_hidden_checksum: {:016x}",
        tensor_checksum(&normalized)
    );
    println!(
        "output_tensor: {} {}",
        logits.tensor_name, logits.tensor_type
    );
    println!("output_internal_shape: [{vocab_size}, {hidden_size}]");
    println!("processed_rows: {}", logits.processed_rows);
    println!("disk_read_bytes: {}", logits.disk_read_bytes);
    println!("max_raw_chunk_bytes: {}", logits.max_raw_chunk_bytes);
    println!(
        "max_decoded_chunk_bytes: {}",
        logits.max_decoded_chunk_bytes
    );
    println!("top_logits:");
    for top in &logits.top_logits {
        println!("  token_id={} logit={:.6}", top.token_id, top.logit);
    }
    if let Some(path) = &options.write_logits_path {
        write_qwen35_reference_logits(path, &logits)?;
        println!("wrote_reference_logits: {}", path.display());
    }
    let expected_logits = options.load_expected_logits()?;
    if !expected_logits.is_empty() {
        validate_qwen35_reference_logits(&logits, &expected_logits, options.reference_tolerance)?;
    }

    Ok(())
}

fn run_qwen35_generate(options: Qwen35GenerateOptions) -> CliResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    let tokenizer = GgufTokenizer::from_gguf(&gguf)?;
    let descriptor = ModelDescriptor::from_gguf(&gguf)?;
    let mut context_tokens = options.resolve_token_ids(&gguf)?;
    let prompt_token_count = context_tokens.len();
    let inventory =
        Qwen35GgufLoader::load_inventory_from_gguf(&options.model_path, &gguf, descriptor)?;

    if options.layer_prefix > inventory.plan.base_layer_count {
        return Err(CliError::InvalidValue {
            flag: "--layer-prefix",
            value: options.layer_prefix.to_string(),
            message: format!(
                "must be <= base layer count {}",
                inventory.plan.base_layer_count
            ),
        });
    }

    let requested_capacity = prompt_token_count
        .checked_add(options.max_new_tokens)
        .ok_or_else(|| CliError::InvalidValue {
            flag: "--max-new-tokens",
            value: options.max_new_tokens.to_string(),
            message: "context capacity overflow".to_owned(),
        })?
        .max(1);
    let context_capacity = options.context_capacity.unwrap_or(requested_capacity);
    if context_capacity < requested_capacity {
        return Err(CliError::InvalidValue {
            flag: "--context-capacity",
            value: context_capacity.to_string(),
            message: format!("must be >= prompt tokens + max_new_tokens ({requested_capacity})"),
        });
    }

    let estimated_cache_bytes = inventory
        .estimated_runtime_cache_bytes_for_prefix(options.layer_prefix, context_capacity)?;
    let mut cache = inventory
        .new_recurrent_cache_prefix_with_full_attention(options.layer_prefix, context_capacity)?;
    let eos_token_id = tokenizer.eos_token_id();
    let mut generated_token_ids = Vec::new();
    let mut generated_text = String::new();
    let mut input_tokens = context_tokens.clone();
    let candidate_index = options
        .candidate_index_path
        .as_ref()
        .map(|path| read_qwen35_lm_index(path))
        .transpose()?;
    if let Some(index) = &candidate_index {
        let (vocab_size, hidden_size) = inventory.output_projection_matrix_shape()?;
        if index.hidden_size != hidden_size {
            return Err(CliError::InvalidValue {
                flag: "--candidate-index",
                value: index.hidden_size.to_string(),
                message: format!("index hidden size must match model hidden size {hidden_size}"),
            });
        }
        if index.processed_rows > vocab_size {
            return Err(CliError::InvalidValue {
                flag: "--candidate-index",
                value: index.processed_rows.to_string(),
                message: format!("index rows must be <= model vocab size {vocab_size}"),
            });
        }
    }
    let candidate_index_resident_bytes = candidate_index
        .as_ref()
        .map(Qwen35OutputProjectionIndex::resident_bytes)
        .unwrap_or(0);
    let mut output_row_cache = None;
    let mut bootstrap_candidate_token_ids = Vec::new();
    let mut pending_first_logits = None;
    let mut total_lm_head_read_bytes = 0usize;
    if let Some(candidate_token_ids) = &options.candidate_token_ids {
        let cache = inventory.cache_output_rows(candidate_token_ids)?;
        total_lm_head_read_bytes =
            checked_add_lm_head_read_bytes(total_lm_head_read_bytes, cache.disk_read_bytes())?;
        output_row_cache = Some(cache);
    } else if let Some(bootstrap_candidate_count) = options.bootstrap_candidate_count {
        let hidden = inventory.forward_tokens_to_hidden_prefix_with_cache(
            &input_tokens,
            options.thread_count,
            &mut cache,
            options.layer_prefix,
        )?;
        let normalized = inventory.normalize_output_hidden(&hidden)?;
        let bootstrap_logits = inventory.top_output_logits_from_hidden_with_row_limit(
            &normalized,
            bootstrap_candidate_count,
            options.chunk_rows,
            options.limit_rows,
        )?;
        bootstrap_candidate_token_ids = bootstrap_logits
            .top_logits
            .iter()
            .map(|top| top.token_id)
            .collect::<Vec<_>>();
        let cache = inventory.cache_output_rows(&bootstrap_candidate_token_ids)?;
        total_lm_head_read_bytes =
            checked_add_lm_head_read_bytes(total_lm_head_read_bytes, cache.disk_read_bytes())?;
        output_row_cache = Some(cache);
        pending_first_logits = Some(bootstrap_logits);
    }
    let candidate_lm_head_cache_bytes = output_row_cache
        .as_ref()
        .map(Qwen35OutputRowCache::resident_bytes)
        .unwrap_or(0);
    let mut finish_reason = "max_new_tokens";

    for step in 0..options.max_new_tokens {
        let logits = if let Some(logits) = pending_first_logits.take() {
            logits
        } else if let Some(candidate_cache) = &output_row_cache {
            let hidden = inventory.forward_tokens_to_hidden_prefix_with_cache(
                &input_tokens,
                options.thread_count,
                &mut cache,
                options.layer_prefix,
            )?;
            let normalized = inventory.normalize_output_hidden(&hidden)?;
            candidate_cache.top_logits_from_hidden(&normalized, 1)?
        } else if let Some(index) = &candidate_index {
            let hidden = inventory.forward_tokens_to_hidden_prefix_with_cache(
                &input_tokens,
                options.thread_count,
                &mut cache,
                options.layer_prefix,
            )?;
            let normalized = inventory.normalize_output_hidden(&hidden)?;
            let approximate =
                index.top_logits_from_hidden(&normalized, options.index_candidate_count)?;
            let candidate_token_ids = approximate
                .top_logits
                .iter()
                .map(|top| top.token_id)
                .collect::<Vec<_>>();
            inventory.top_output_logits_from_hidden_for_token_ids(
                &normalized,
                &candidate_token_ids,
                1,
            )?
        } else {
            inventory.forward_tokens_to_top_logits_prefix_with_cache_and_row_limit(
                &input_tokens,
                &mut cache,
                Qwen35TopLogitsConfig {
                    thread_count: options.thread_count,
                    layer_count: options.layer_prefix,
                    top: 1,
                    chunk_rows: options.chunk_rows,
                    row_limit: options.limit_rows,
                },
            )?
        };
        total_lm_head_read_bytes =
            checked_add_lm_head_read_bytes(total_lm_head_read_bytes, logits.disk_read_bytes)?;
        let Some(next) = logits.top_logits.first() else {
            return Err(CliError::InvalidValue {
                flag: "--top",
                value: "1".to_owned(),
                message: "Qwen35 generation produced no logits".to_owned(),
            });
        };
        let next_token_id = next.token_id;
        generated_token_ids.push(next_token_id);
        context_tokens.push(next_token_id);
        input_tokens.clear();
        input_tokens.push(next_token_id);

        if Some(next_token_id) == eos_token_id {
            finish_reason = "eos_token";
            break;
        }

        let token_text = tokenizer.decode(&[next_token_id])?;
        generated_text.push_str(&token_text);
        println!(
            "step={step} token_id={next_token_id} logit={:.6} text={token_text:?}",
            next.logit
        );
    }

    println!("model: {}", inventory.descriptor.metadata.name);
    println!("architecture: {}", inventory.descriptor.architecture);
    println!("mode: experimental_qwen35_greedy");
    println!(
        "partial_vocab: {}",
        options.limit_rows.is_some()
            || options.candidate_token_ids.is_some()
            || options.bootstrap_candidate_count.is_some()
            || options.candidate_index_path.is_some()
    );
    if let Some(candidate_token_ids) = &options.candidate_token_ids {
        println!("candidate_tokens: {:?}", candidate_token_ids);
    }
    if let Some(bootstrap_candidate_count) = options.bootstrap_candidate_count {
        println!("bootstrap_candidate_count: {bootstrap_candidate_count}");
        println!(
            "bootstrap_candidate_tokens: {:?}",
            bootstrap_candidate_token_ids
        );
    }
    if output_row_cache.is_some() {
        println!("candidate_lm_head_cache_bytes: {candidate_lm_head_cache_bytes}");
    }
    if let Some(path) = &options.candidate_index_path {
        let index = candidate_index
            .as_ref()
            .expect("candidate index path must load a candidate index");
        println!("candidate_index_path: {}", path.display());
        println!("candidate_index_rows: {}", index.processed_rows);
        println!("candidate_index_features: {}", index.feature_count());
        println!(
            "candidate_index_quantization: {}",
            index_value_quantization_name(index.value_quantization())
        );
        println!("candidate_index_resident_bytes: {candidate_index_resident_bytes}");
        println!("index_candidate_count: {}", options.index_candidate_count);
    }
    println!("prompt_tokens: {prompt_token_count}");
    println!("generated_tokens: {:?}", generated_token_ids);
    println!("final_seq_len: {}", context_tokens.len());
    println!("finish_reason: {finish_reason}");
    println!("layer_prefix: {}", options.layer_prefix);
    println!("context_capacity: {context_capacity}");
    println!("estimated_cache_bytes: {estimated_cache_bytes}");
    println!("allocated_cache_bytes: {}", cache.allocated_bytes());
    println!("total_lm_head_read_bytes: {total_lm_head_read_bytes}");
    println!("generated_text: {generated_text}");

    Ok(())
}

fn ensure_gguf_runtime_support(gguf: &GgufFile) -> CliResult<()> {
    let descriptor = ModelDescriptor::from_gguf(gguf)?;
    let support = GgufExecutionSupport::analyze(gguf, &descriptor);
    if support.runnable {
        Ok(())
    } else {
        Err(CliError::UnsupportedGgufRuntime {
            architecture: support.architecture.to_string(),
            blockers: support.blockers,
        })
    }
}

fn run_q8_report(options: Q8ReportOptions) -> CliResult<()> {
    let bundle = TinyModelLoader::load_path(&options.model_path)?;
    let weights = bundle.model.weights();

    println!("model: {}", bundle.model.config().name);
    println!("block_size: {}", options.block_size);
    println!("tensor,elements,f32_bytes,q8_bytes,compression_ratio,mse,max_abs_error");

    print_q8_report(
        "token_embedding",
        &weights.token_embedding,
        options.block_size,
    )?;
    print_q8_report(
        "attention_norm_weight",
        &weights.attention_norm_weight,
        options.block_size,
    )?;
    print_q8_report("w_q", &weights.w_q, options.block_size)?;
    print_q8_report("w_k", &weights.w_k, options.block_size)?;
    print_q8_report("w_v", &weights.w_v, options.block_size)?;
    print_q8_report("w_o", &weights.w_o, options.block_size)?;
    print_q8_report(
        "mlp_norm_weight",
        &weights.mlp_norm_weight,
        options.block_size,
    )?;
    print_q8_report("w_gate", &weights.w_gate, options.block_size)?;
    print_q8_report("w_up", &weights.w_up, options.block_size)?;
    print_q8_report("w_down", &weights.w_down, options.block_size)?;
    print_q8_report("lm_head", &weights.lm_head, options.block_size)?;

    Ok(())
}

fn run_q4_report(options: Q4ReportOptions) -> CliResult<()> {
    let bundle = TinyModelLoader::load_path(&options.model_path)?;
    let weights = bundle.model.weights();

    println!("model: {}", bundle.model.config().name);
    println!("block_size: {}", options.block_size);
    println!("tensor,elements,f32_bytes,q4_bytes,compression_ratio,mse,max_abs_error");

    print_q4_report(
        "token_embedding",
        &weights.token_embedding,
        options.block_size,
    )?;
    print_q4_report(
        "attention_norm_weight",
        &weights.attention_norm_weight,
        options.block_size,
    )?;
    print_q4_report("w_q", &weights.w_q, options.block_size)?;
    print_q4_report("w_k", &weights.w_k, options.block_size)?;
    print_q4_report("w_v", &weights.w_v, options.block_size)?;
    print_q4_report("w_o", &weights.w_o, options.block_size)?;
    print_q4_report(
        "mlp_norm_weight",
        &weights.mlp_norm_weight,
        options.block_size,
    )?;
    print_q4_report("w_gate", &weights.w_gate, options.block_size)?;
    print_q4_report("w_up", &weights.w_up, options.block_size)?;
    print_q4_report("w_down", &weights.w_down, options.block_size)?;
    print_q4_report("lm_head", &weights.lm_head, options.block_size)?;

    Ok(())
}

fn run_cuda_info() -> CliResult<()> {
    match CudaRuntime::detect() {
        Ok(runtime) => {
            println!("cuda: available");
            println!("device_count: {}", runtime.device_count());
            for device in runtime.devices() {
                let memory = device
                    .total_memory_bytes
                    .map(|bytes| bytes.to_string())
                    .unwrap_or_else(|| "unknown".to_owned());
                let compute = device.compute_capability.as_deref().unwrap_or("unknown");
                println!(
                    "device {}: {} memory_bytes={} compute_capability={}",
                    device.index, device.name, memory, compute
                );
            }
        }
        Err(error) => {
            println!("cuda: unavailable");
            println!("reason: {error}");
        }
    }

    Ok(())
}

fn print_q8_report(name: &str, tensor: &Tensor, block_size: usize) -> CliResult<()> {
    let q8 = Q8Tensor::quantize(tensor, block_size)?;
    let report = q8.quality_report(tensor)?;

    println!(
        "{},{},{},{},{:.4},{:.8},{:.8}",
        name,
        report.elements,
        report.f32_bytes,
        report.q8_bytes,
        report.compression_ratio,
        report.mean_squared_error,
        report.max_abs_error
    );

    Ok(())
}

fn print_q4_report(name: &str, tensor: &Tensor, block_size: usize) -> CliResult<()> {
    let q4 = Q4Tensor::quantize(tensor, block_size)?;
    let report = q4.quality_report(tensor)?;

    println!(
        "{},{},{},{},{:.4},{:.8},{:.8}",
        name,
        report.elements,
        report.f32_bytes,
        report.q4_bytes,
        report.compression_ratio,
        report.mean_squared_error,
        report.max_abs_error
    );

    Ok(())
}

fn run_interactive(
    model: TinyGenerationModel<'_>,
    tokenizer: &TinyTokenizer,
    model_name: &str,
    options: &RunOptions,
) -> CliResult<()> {
    let stdin = io::stdin();
    let mut stdin = stdin.lock();
    let mut stdout = io::stdout();
    let mut prompt = String::new();

    println!("Modelo cargado: {model_name}");
    println!("Backend: CPU scalar");
    println!("Escribe un prompt por linea. Linea vacia para salir.");

    loop {
        print!("> ");
        stdout.flush()?;

        prompt.clear();
        let bytes_read = stdin.read_line(&mut prompt)?;
        if bytes_read == 0 {
            break;
        }

        if prompt.trim().is_empty() {
            break;
        }

        let output = generate_text(model, tokenizer, prompt.trim(), options)?;
        println!("{output}");
    }

    Ok(())
}

fn run_llama_gguf_interactive(
    model: LlamaGenerationModel<'_>,
    tokenizer: &GgufTokenizer,
    options: &RunOptions,
) -> CliResult<()> {
    let stdin = io::stdin();
    let mut stdin = stdin.lock();
    let mut stdout = io::stdout();
    let mut prompt = String::new();

    println!("Modelo cargado: {}", options.model_path.display());
    println!("Backend: CPU scalar");
    println!("Escribe un prompt por linea. Linea vacia para salir.");

    loop {
        print!("> ");
        stdout.flush()?;

        prompt.clear();
        let bytes_read = stdin.read_line(&mut prompt)?;
        if bytes_read == 0 {
            break;
        }

        if prompt.trim().is_empty() {
            break;
        }

        let output = generate_gguf_text(model, tokenizer, prompt.trim(), options)?;
        println!("{output}");
    }

    Ok(())
}

fn generate_text(
    model: TinyGenerationModel<'_>,
    tokenizer: &TinyTokenizer,
    prompt: &str,
    options: &RunOptions,
) -> CliResult<String> {
    let prompt_tokens = tokenizer.encode(prompt)?;
    let eos_token_id = tokenizer.token_id("<eos>").ok();
    let eos_token_ids = eos_token_id.iter().copied().collect::<Vec<_>>();

    let output = generate_sampled(
        &model,
        SamplingRequest {
            prompt_tokens,
            max_new_tokens: options.max_new_tokens,
            eos_token_ids,
            stop_token_sequences: options
                .stop_texts
                .iter()
                .map(|stop_text| tokenizer.encode(stop_text))
                .collect::<Result<Vec<_>, _>>()?,
            sampling: sampling_config(options),
        },
    )?;

    let visible_tokens = output
        .generated_token_ids
        .iter()
        .copied()
        .filter(|token_id| Some(*token_id) != eos_token_id)
        .collect::<Vec<_>>();
    let generated = tokenizer.decode(&visible_tokens)?;

    Ok(match output.finish_reason {
        FinishReason::MaxTokens => generated,
        FinishReason::EosToken | FinishReason::StopSequence => generated,
    })
}

fn generate_gguf_text(
    model: LlamaGenerationModel<'_>,
    tokenizer: &GgufTokenizer,
    prompt: &str,
    options: &RunOptions,
) -> CliResult<String> {
    let mut prompt_tokens = tokenizer.encode(prompt)?;
    add_bos_if_requested(&mut prompt_tokens, tokenizer, options.add_bos)?;
    let eos_token_id = tokenizer.eos_token_id();
    let eos_token_ids = eos_token_id.iter().copied().collect::<Vec<_>>();
    let stop_token_sequences = options
        .stop_texts
        .iter()
        .map(|stop_text| tokenizer.encode(stop_text))
        .collect::<Result<Vec<_>, _>>()?;

    let request = SamplingRequest {
        prompt_tokens,
        max_new_tokens: options.max_new_tokens,
        eos_token_ids,
        stop_token_sequences,
        sampling: sampling_config(options),
    };
    let output = match model {
        LlamaGenerationModel::F32(model, thread_count) => {
            generate_sampled_with_kv_cache_and_threads(model, request, thread_count)?
        }
        LlamaGenerationModel::Quantized(model, thread_count) => {
            generate_sampled_quantized_with_kv_cache_and_threads(model, request, thread_count)?
        }
    };

    let visible_tokens = output
        .generated_token_ids
        .iter()
        .copied()
        .filter(|token_id| Some(*token_id) != eos_token_id)
        .collect::<Vec<_>>();
    let generated = tokenizer.decode(&visible_tokens)?;

    Ok(match output.finish_reason {
        FinishReason::MaxTokens => generated,
        FinishReason::EosToken | FinishReason::StopSequence => generated,
    })
}

fn add_bos_if_requested(
    token_ids: &mut Vec<usize>,
    tokenizer: &GgufTokenizer,
    add_bos: bool,
) -> CliResult<()> {
    if add_bos {
        let bos_token_id = tokenizer
            .bos_token_id()
            .ok_or_else(|| CliError::InvalidValue {
                flag: "--add-bos",
                value: "true".to_owned(),
                message: "GGUF tokenizer has no tokenizer.ggml.bos_token_id".to_owned(),
            })?;
        token_ids.insert(0, bos_token_id);
    }

    Ok(())
}

fn sampling_config(options: &RunOptions) -> SamplingConfig {
    SamplingConfig {
        temperature: options.temperature,
        top_k: options.top_k,
        top_p: options.top_p,
        repetition_penalty: options.repetition_penalty,
        seed: options.seed,
    }
}

fn is_gguf_model_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

#[derive(Debug, Clone, Copy)]
enum TinyGenerationModel<'a> {
    F32(&'a TinyTransformer, usize),
    Quantized(&'a QuantizedTinyTransformer, usize),
}

#[derive(Debug, Clone, Copy)]
enum LlamaGenerationModel<'a> {
    F32(&'a LlamaModel, usize),
    Quantized(&'a QuantizedLlamaModel, usize),
}

impl CausalLanguageModel for TinyGenerationModel<'_> {
    fn vocab_size(&self) -> usize {
        match self {
            Self::F32(model, _) => model.vocab_size(),
            Self::Quantized(model, _) => model.vocab_size(),
        }
    }

    fn forward_logits(&self, token_ids: &[usize]) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::F32(model, thread_count) => {
                model.forward_logits_with_threads(token_ids, *thread_count)
            }
            Self::Quantized(model, thread_count) => {
                model.forward_logits_with_threads(token_ids, *thread_count)
            }
        }
    }
}

impl CausalLanguageModel for LlamaGenerationModel<'_> {
    fn vocab_size(&self) -> usize {
        match self {
            Self::F32(model, _) => model.vocab_size(),
            Self::Quantized(model, _) => model.vocab_size(),
        }
    }

    fn forward_logits(&self, token_ids: &[usize]) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::F32(model, thread_count) => {
                model.forward_logits_with_threads(token_ids, *thread_count)
            }
            Self::Quantized(model, thread_count) => {
                model.forward_logits_with_threads(token_ids, *thread_count)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum CliCommand {
    Run(RunOptions),
    Inspect(InspectOptions),
    LlamaForward(LlamaForwardOptions),
    Qwen35Embed(Qwen35EmbedOptions),
    Qwen35LmHead(Qwen35LmHeadOptions),
    Qwen35LmIndex(Qwen35LmIndexOptions),
    Qwen35IndexValidate(Qwen35IndexValidateOptions),
    Qwen35IndexSweep(Qwen35IndexSweepOptions),
    Qwen35IndexSelect(Qwen35IndexSelectOptions),
    Qwen35Forward(Qwen35ForwardOptions),
    Qwen35Generate(Qwen35GenerateOptions),
    Q8Report(Q8ReportOptions),
    Q4Report(Q4ReportOptions),
    CudaInfo,
}

#[derive(Debug, Clone)]
struct RunOptions {
    model_path: PathBuf,
    prompt: Option<String>,
    max_new_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: u64,
    stop_texts: Vec<String>,
    interactive: bool,
    add_bos: bool,
    quantization: Option<TinyWeightQuantization>,
    quant_block_size: Option<usize>,
    thread_count: usize,
}

#[derive(Debug, Clone)]
struct InspectOptions {
    model_path: PathBuf,
    show_metadata: bool,
}

#[derive(Debug, Clone)]
struct LlamaForwardOptions {
    model_path: PathBuf,
    token_ids: Option<Vec<usize>>,
    prompt: Option<String>,
    add_bos: bool,
    top: usize,
    thread_count: usize,
}

#[derive(Debug, Clone)]
struct Qwen35EmbedOptions {
    model_path: PathBuf,
    token_ids: Option<Vec<usize>>,
    prompt: Option<String>,
    add_bos: bool,
    preview: usize,
}

#[derive(Debug, Clone)]
struct Qwen35LmHeadOptions {
    model_path: PathBuf,
    token_ids: Option<Vec<usize>>,
    prompt: Option<String>,
    add_bos: bool,
    top: usize,
    chunk_rows: usize,
    limit_rows: Option<usize>,
}

#[derive(Debug, Clone)]
struct Qwen35LmIndexOptions {
    model_path: PathBuf,
    output_path: PathBuf,
    feature_count: usize,
    feature_selection: Qwen35ProjectionFeatureSelection,
    value_quantization: Qwen35ProjectionIndexValueQuantization,
    chunk_rows: usize,
    limit_rows: Option<usize>,
}

#[derive(Debug, Clone)]
struct Qwen35IndexValidateOptions {
    model_path: PathBuf,
    candidate_index_path: PathBuf,
    token_ids: Option<Vec<usize>>,
    prompt: Option<String>,
    add_bos: bool,
    top: usize,
    index_candidate_count: usize,
    index_candidate_counts: Option<Vec<usize>>,
    chunk_rows: usize,
    limit_rows: Option<usize>,
    layer_prefix: usize,
    context_capacity: Option<usize>,
    thread_count: usize,
}

#[derive(Debug, Clone)]
struct Qwen35IndexSweepOptions {
    model_path: PathBuf,
    candidate_index_paths: Vec<PathBuf>,
    token_id_sets: Vec<Vec<usize>>,
    prompts: Vec<String>,
    prompt_file_paths: Vec<PathBuf>,
    add_bos: bool,
    top: usize,
    index_candidate_counts: Vec<usize>,
    chunk_rows: usize,
    limit_rows: Option<usize>,
    layer_prefix: usize,
    context_capacity: Option<usize>,
    thread_count: usize,
    output_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct Qwen35IndexSelectOptions {
    sweep_path: PathBuf,
    min_top1_rate: f32,
    max_index_bytes: Option<usize>,
    max_verify_bytes: Option<usize>,
    show_count: usize,
}

#[derive(Debug, Clone)]
struct Qwen35ForwardOptions {
    model_path: PathBuf,
    token_ids: Option<Vec<usize>>,
    prompt: Option<String>,
    add_bos: bool,
    top: usize,
    chunk_rows: usize,
    limit_rows: Option<usize>,
    layer_prefix: usize,
    context_capacity: Option<usize>,
    thread_count: usize,
    expected_logits: Vec<ReferenceLogit>,
    expected_logits_file: Option<PathBuf>,
    reference_tolerance: f32,
    write_logits_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct Qwen35GenerateOptions {
    model_path: PathBuf,
    token_ids: Option<Vec<usize>>,
    prompt: Option<String>,
    add_bos: bool,
    max_new_tokens: usize,
    chunk_rows: usize,
    limit_rows: Option<usize>,
    candidate_token_ids: Option<Vec<usize>>,
    bootstrap_candidate_count: Option<usize>,
    candidate_index_path: Option<PathBuf>,
    index_candidate_count: usize,
    layer_prefix: usize,
    context_capacity: Option<usize>,
    thread_count: usize,
}

#[derive(Debug, Clone)]
struct Qwen35IndexCandidateValidation {
    index_candidate_count: usize,
    effective_candidate_count: usize,
    recovered_top1: bool,
    recovered_exact_top_count: usize,
    verified: Qwen35ChunkedLogits,
}

#[derive(Debug, Clone)]
struct Qwen35IndexSweepLoadedIndex {
    path: PathBuf,
    index: Qwen35OutputProjectionIndex,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Qwen35IndexSweepInput {
    kind: Qwen35IndexSweepInputKind,
    label: String,
    token_ids: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen35IndexSweepInputKind {
    Tokens,
    Prompt,
}

#[derive(Debug, Clone, Copy)]
struct Qwen35IndexSweepCsvRow<'a> {
    input_index: usize,
    input: &'a Qwen35IndexSweepInput,
    index_path: &'a Path,
    index: &'a Qwen35OutputProjectionIndex,
    exact: &'a Qwen35ChunkedLogits,
    validation: &'a Qwen35IndexCandidateValidation,
    candidate_cache: &'a Qwen35OutputRowCache,
    layer_prefix: usize,
    context_capacity: usize,
    estimated_cache_bytes: usize,
    allocated_cache_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Qwen35IndexProfileKey {
    candidate_index_path: String,
    index_candidates: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct Qwen35IndexSweepRecord {
    input_index: usize,
    candidate_index_path: String,
    candidate_index_rows: usize,
    candidate_index_features: usize,
    candidate_index_quantization: String,
    candidate_index_resident_bytes: usize,
    index_candidates: usize,
    effective_candidates: usize,
    exact_lm_head_read_bytes: usize,
    estimated_verified_lm_head_read_bytes: usize,
    recovered_top1: bool,
    recovered_exact_top_count: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct Qwen35IndexProfileSummary {
    key: Qwen35IndexProfileKey,
    candidate_index_rows: usize,
    candidate_index_features: usize,
    candidate_index_quantization: String,
    candidate_index_resident_bytes: usize,
    effective_candidates: usize,
    estimated_verified_lm_head_read_bytes: usize,
    exact_lm_head_read_bytes: usize,
    covered_inputs: usize,
    recovered_top1_inputs: usize,
    total_inputs: usize,
    top1_rate: f32,
    recovered_exact_top_count_total: usize,
    recovered_exact_top_count_avg: f32,
}

#[derive(Debug, Clone)]
struct Qwen35IndexProfileAccumulator {
    key: Qwen35IndexProfileKey,
    candidate_index_rows: usize,
    candidate_index_features: usize,
    candidate_index_quantization: String,
    candidate_index_resident_bytes: usize,
    effective_candidates: usize,
    estimated_verified_lm_head_read_bytes: usize,
    exact_lm_head_read_bytes: usize,
    covered_input_indices: BTreeSet<usize>,
    recovered_top1_input_indices: BTreeSet<usize>,
    recovered_exact_top_count_total: usize,
    record_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ReferenceLogit {
    token_id: usize,
    logit: f32,
}

#[derive(Debug, Clone)]
struct Q8ReportOptions {
    model_path: PathBuf,
    block_size: usize,
}

#[derive(Debug, Clone)]
struct Q4ReportOptions {
    model_path: PathBuf,
    block_size: usize,
}

impl CliCommand {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let command = args.next().ok_or(CliError::Usage)?;

        match command.as_str() {
            "run" => Ok(Self::Run(RunOptions::parse(args)?)),
            "inspect" => Ok(Self::Inspect(InspectOptions::parse(args)?)),
            "llama-forward" => Ok(Self::LlamaForward(LlamaForwardOptions::parse(args)?)),
            "qwen35-embed" => Ok(Self::Qwen35Embed(Qwen35EmbedOptions::parse(args)?)),
            "qwen35-lm-head" => Ok(Self::Qwen35LmHead(Qwen35LmHeadOptions::parse(args)?)),
            "qwen35-lm-index" => Ok(Self::Qwen35LmIndex(Qwen35LmIndexOptions::parse(args)?)),
            "qwen35-index-validate" => Ok(Self::Qwen35IndexValidate(
                Qwen35IndexValidateOptions::parse(args)?,
            )),
            "qwen35-index-sweep" => Ok(Self::Qwen35IndexSweep(Qwen35IndexSweepOptions::parse(
                args,
            )?)),
            "qwen35-index-select" => Ok(Self::Qwen35IndexSelect(Qwen35IndexSelectOptions::parse(
                args,
            )?)),
            "qwen35-forward" => Ok(Self::Qwen35Forward(Qwen35ForwardOptions::parse(args)?)),
            "qwen35-generate" => Ok(Self::Qwen35Generate(Qwen35GenerateOptions::parse(args)?)),
            "q8-report" => Ok(Self::Q8Report(Q8ReportOptions::parse(args)?)),
            "q4-report" => Ok(Self::Q4Report(Q4ReportOptions::parse(args)?)),
            "cuda-info" => Ok(Self::CudaInfo),
            "--help" | "-h" => Err(CliError::Usage),
            _ => Err(CliError::Usage),
        }
    }
}

impl RunOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            prompt: None,
            max_new_tokens: 32,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            seed: 0x5eed,
            stop_texts: Vec::new(),
            interactive: false,
            add_bos: false,
            quantization: None,
            quant_block_size: None,
            thread_count: 1,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--prompt" => options.prompt = Some(next_value(&mut args, "--prompt")?),
                "--max-new-tokens" => {
                    options.max_new_tokens = parse_next(&mut args, "--max-new-tokens")?
                }
                "--temperature" => options.temperature = parse_next(&mut args, "--temperature")?,
                "--top-k" => options.top_k = Some(parse_next(&mut args, "--top-k")?),
                "--top-p" => options.top_p = Some(parse_next(&mut args, "--top-p")?),
                "--repetition-penalty" => {
                    options.repetition_penalty =
                        Some(parse_next(&mut args, "--repetition-penalty")?)
                }
                "--seed" => options.seed = parse_next(&mut args, "--seed")?,
                "--stop" => options.stop_texts.push(next_value(&mut args, "--stop")?),
                "--interactive" => options.interactive = true,
                "--add-bos" => options.add_bos = true,
                "--quantization" => {
                    options.quantization = Some(parse_tiny_quantization(&next_value(
                        &mut args,
                        "--quantization",
                    )?)?)
                }
                "--quant-block-size" => {
                    options.quant_block_size = Some(parse_next(&mut args, "--quant-block-size")?)
                }
                "--threads" => options.thread_count = parse_next(&mut args, "--threads")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.prompt.is_none() && !options.interactive {
            return Err(CliError::MissingPrompt);
        }

        if matches!(options.quant_block_size, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--quant-block-size",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.thread_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--threads",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }
}

impl InspectOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            show_metadata: false,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--metadata" => options.show_metadata = true,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        Ok(options)
    }
}

impl LlamaForwardOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            token_ids: None,
            prompt: None,
            add_bos: false,
            top: 8,
            thread_count: 1,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--tokens" => {
                    options.token_ids = Some(parse_token_ids(&next_value(&mut args, "--tokens")?)?)
                }
                "--prompt" => options.prompt = Some(next_value(&mut args, "--prompt")?),
                "--add-bos" => options.add_bos = true,
                "--top" => options.top = parse_next(&mut args, "--top")?,
                "--threads" => options.thread_count = parse_next(&mut args, "--threads")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.token_ids.is_none() && options.prompt.is_none() {
            return Err(CliError::MissingTokens);
        }

        if options.token_ids.is_some() && options.prompt.is_some() {
            return Err(CliError::InvalidValue {
                flag: "--tokens/--prompt",
                value: "both".to_owned(),
                message: "provide either --tokens or --prompt, not both".to_owned(),
            });
        }

        if options.top == 0 {
            return Err(CliError::InvalidValue {
                flag: "--top",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.thread_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--threads",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }

    fn resolve_token_ids(&self, gguf: &GgufFile) -> CliResult<Vec<usize>> {
        if let Some(token_ids) = &self.token_ids {
            return Ok(token_ids.clone());
        }

        let prompt = self.prompt.as_deref().ok_or(CliError::MissingTokens)?;
        let tokenizer = GgufTokenizer::from_gguf(gguf)?;
        let mut token_ids = tokenizer.encode(prompt)?;
        add_bos_if_requested(&mut token_ids, &tokenizer, self.add_bos)?;

        Ok(token_ids)
    }
}

impl Qwen35EmbedOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            token_ids: None,
            prompt: None,
            add_bos: false,
            preview: 8,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--tokens" => {
                    options.token_ids = Some(parse_token_ids(&next_value(&mut args, "--tokens")?)?)
                }
                "--prompt" => options.prompt = Some(next_value(&mut args, "--prompt")?),
                "--add-bos" => options.add_bos = true,
                "--preview" => options.preview = parse_next(&mut args, "--preview")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.token_ids.is_none() && options.prompt.is_none() {
            return Err(CliError::MissingTokens);
        }

        if options.token_ids.is_some() && options.prompt.is_some() {
            return Err(CliError::InvalidValue {
                flag: "--tokens/--prompt",
                value: "both".to_owned(),
                message: "provide either --tokens or --prompt, not both".to_owned(),
            });
        }

        Ok(options)
    }

    fn resolve_token_ids(&self, gguf: &GgufFile) -> CliResult<Vec<usize>> {
        if let Some(token_ids) = &self.token_ids {
            return Ok(token_ids.clone());
        }

        let prompt = self.prompt.as_deref().ok_or(CliError::MissingTokens)?;
        let tokenizer = GgufTokenizer::from_gguf(gguf)?;
        let mut token_ids = tokenizer.encode(prompt)?;
        add_bos_if_requested(&mut token_ids, &tokenizer, self.add_bos)?;

        Ok(token_ids)
    }
}

impl Qwen35LmHeadOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            token_ids: None,
            prompt: None,
            add_bos: false,
            top: 8,
            chunk_rows: 256,
            limit_rows: None,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--tokens" => {
                    options.token_ids = Some(parse_token_ids(&next_value(&mut args, "--tokens")?)?)
                }
                "--prompt" => options.prompt = Some(next_value(&mut args, "--prompt")?),
                "--add-bos" => options.add_bos = true,
                "--top" => options.top = parse_next(&mut args, "--top")?,
                "--chunk-rows" => options.chunk_rows = parse_next(&mut args, "--chunk-rows")?,
                "--limit-rows" => options.limit_rows = Some(parse_next(&mut args, "--limit-rows")?),
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.token_ids.is_none() && options.prompt.is_none() {
            return Err(CliError::MissingTokens);
        }

        if options.token_ids.is_some() && options.prompt.is_some() {
            return Err(CliError::InvalidValue {
                flag: "--tokens/--prompt",
                value: "both".to_owned(),
                message: "provide either --tokens or --prompt, not both".to_owned(),
            });
        }

        if options.top == 0 {
            return Err(CliError::InvalidValue {
                flag: "--top",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.chunk_rows == 0 {
            return Err(CliError::InvalidValue {
                flag: "--chunk-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if matches!(options.limit_rows, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--limit-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }

    fn resolve_token_ids(&self, gguf: &GgufFile) -> CliResult<Vec<usize>> {
        if let Some(token_ids) = &self.token_ids {
            return Ok(token_ids.clone());
        }

        let prompt = self.prompt.as_deref().ok_or(CliError::MissingTokens)?;
        let tokenizer = GgufTokenizer::from_gguf(gguf)?;
        let mut token_ids = tokenizer.encode(prompt)?;
        add_bos_if_requested(&mut token_ids, &tokenizer, self.add_bos)?;

        Ok(token_ids)
    }
}

impl Qwen35LmIndexOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            output_path: PathBuf::new(),
            feature_count: 64,
            feature_selection: Qwen35ProjectionFeatureSelection::ColumnNorm,
            value_quantization: Qwen35ProjectionIndexValueQuantization::Q8,
            chunk_rows: 128,
            limit_rows: Some(8192),
        };
        let mut saw_limit_rows = false;
        let mut saw_full_vocab = false;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--out" => options.output_path = PathBuf::from(next_value(&mut args, "--out")?),
                "--features" => options.feature_count = parse_next(&mut args, "--features")?,
                "--feature-selection" => {
                    options.feature_selection =
                        parse_feature_selection(&next_value(&mut args, "--feature-selection")?)?
                }
                "--index-quantization" => {
                    options.value_quantization = parse_index_value_quantization(&next_value(
                        &mut args,
                        "--index-quantization",
                    )?)?
                }
                "--chunk-rows" => options.chunk_rows = parse_next(&mut args, "--chunk-rows")?,
                "--limit-rows" => {
                    if saw_full_vocab {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_limit_rows = true;
                    options.limit_rows = Some(parse_next(&mut args, "--limit-rows")?);
                }
                "--full-vocab" => {
                    if saw_limit_rows {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_full_vocab = true;
                    options.limit_rows = None;
                }
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }
        if options.output_path.as_os_str().is_empty() {
            return Err(CliError::InvalidValue {
                flag: "--out",
                value: String::new(),
                message: "output path is required".to_owned(),
            });
        }
        if options.feature_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--features",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if options.chunk_rows == 0 {
            return Err(CliError::InvalidValue {
                flag: "--chunk-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if matches!(options.limit_rows, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--limit-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }
}

impl Qwen35IndexValidateOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            candidate_index_path: PathBuf::new(),
            token_ids: None,
            prompt: None,
            add_bos: false,
            top: 8,
            index_candidate_count: 8,
            index_candidate_counts: None,
            chunk_rows: 256,
            limit_rows: Some(1024),
            layer_prefix: 0,
            context_capacity: None,
            thread_count: 1,
        };
        let mut saw_limit_rows = false;
        let mut saw_full_vocab = false;
        let mut saw_index_candidates = false;
        let mut saw_index_candidates_list = false;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--candidate-index" => {
                    options.candidate_index_path =
                        PathBuf::from(next_value(&mut args, "--candidate-index")?)
                }
                "--tokens" => {
                    options.token_ids = Some(parse_token_ids(&next_value(&mut args, "--tokens")?)?)
                }
                "--prompt" => options.prompt = Some(next_value(&mut args, "--prompt")?),
                "--add-bos" => options.add_bos = true,
                "--top" => options.top = parse_next(&mut args, "--top")?,
                "--index-candidates" => {
                    if saw_index_candidates_list {
                        return Err(CliError::InvalidValue {
                            flag: "--index-candidates/--index-candidates-list",
                            value: "both".to_owned(),
                            message: "provide either a single candidate count or a sweep list"
                                .to_owned(),
                        });
                    }
                    saw_index_candidates = true;
                    options.index_candidate_count = parse_next(&mut args, "--index-candidates")?
                }
                "--index-candidates-list" => {
                    if saw_index_candidates {
                        return Err(CliError::InvalidValue {
                            flag: "--index-candidates/--index-candidates-list",
                            value: "both".to_owned(),
                            message: "provide either a single candidate count or a sweep list"
                                .to_owned(),
                        });
                    }
                    saw_index_candidates_list = true;
                    options.index_candidate_counts = Some(parse_usize_list(
                        &next_value(&mut args, "--index-candidates-list")?,
                        "--index-candidates-list",
                    )?);
                }
                "--chunk-rows" => options.chunk_rows = parse_next(&mut args, "--chunk-rows")?,
                "--limit-rows" => {
                    if saw_full_vocab {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_limit_rows = true;
                    options.limit_rows = Some(parse_next(&mut args, "--limit-rows")?);
                }
                "--full-vocab" => {
                    if saw_limit_rows {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_full_vocab = true;
                    options.limit_rows = None;
                }
                "--layer-prefix" => options.layer_prefix = parse_next(&mut args, "--layer-prefix")?,
                "--context-capacity" => {
                    options.context_capacity = Some(parse_next(&mut args, "--context-capacity")?)
                }
                "--threads" => options.thread_count = parse_next(&mut args, "--threads")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }
        if options.candidate_index_path.as_os_str().is_empty() {
            return Err(CliError::InvalidValue {
                flag: "--candidate-index",
                value: String::new(),
                message: "candidate index path is required".to_owned(),
            });
        }
        if options.token_ids.is_none() && options.prompt.is_none() {
            return Err(CliError::MissingTokens);
        }
        if options.token_ids.is_some() && options.prompt.is_some() {
            return Err(CliError::InvalidValue {
                flag: "--tokens/--prompt",
                value: "both".to_owned(),
                message: "provide either --tokens or --prompt, not both".to_owned(),
            });
        }
        if options.top == 0 {
            return Err(CliError::InvalidValue {
                flag: "--top",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if options.index_candidate_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--index-candidates",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if let Some(counts) = &mut options.index_candidate_counts {
            if counts.contains(&0) {
                return Err(CliError::InvalidValue {
                    flag: "--index-candidates-list",
                    value: "0".to_owned(),
                    message: "all counts must be greater than zero".to_owned(),
                });
            }
            counts.sort_unstable();
            counts.dedup();
        }
        if options.chunk_rows == 0 {
            return Err(CliError::InvalidValue {
                flag: "--chunk-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if matches!(options.limit_rows, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--limit-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if matches!(options.context_capacity, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--context-capacity",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if options.thread_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--threads",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }

    fn resolved_index_candidate_counts(&self) -> Vec<usize> {
        self.index_candidate_counts
            .clone()
            .unwrap_or_else(|| vec![self.index_candidate_count])
    }

    fn resolve_token_ids(&self, gguf: &GgufFile) -> CliResult<Vec<usize>> {
        if let Some(token_ids) = &self.token_ids {
            return Ok(token_ids.clone());
        }

        let prompt = self.prompt.as_deref().ok_or(CliError::MissingTokens)?;
        let tokenizer = GgufTokenizer::from_gguf(gguf)?;
        let mut token_ids = tokenizer.encode(prompt)?;
        add_bos_if_requested(&mut token_ids, &tokenizer, self.add_bos)?;

        Ok(token_ids)
    }
}

impl Qwen35IndexSweepOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            candidate_index_paths: Vec::new(),
            token_id_sets: Vec::new(),
            prompts: Vec::new(),
            prompt_file_paths: Vec::new(),
            add_bos: false,
            top: 8,
            index_candidate_counts: vec![8, 16, 32, 64, 128, 256, 512],
            chunk_rows: 256,
            limit_rows: Some(1024),
            layer_prefix: 0,
            context_capacity: None,
            thread_count: 1,
            output_path: None,
        };
        let mut saw_limit_rows = false;
        let mut saw_full_vocab = false;
        let mut saw_index_candidates = false;
        let mut index_candidate_counts_flag = "--index-candidates-list";

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--candidate-index" => options
                    .candidate_index_paths
                    .push(PathBuf::from(next_value(&mut args, "--candidate-index")?)),
                "--tokens" => {
                    options
                        .token_id_sets
                        .push(parse_token_ids(&next_value(&mut args, "--tokens")?)?);
                }
                "--prompt" => options.prompts.push(next_value(&mut args, "--prompt")?),
                "--prompts-file" => options
                    .prompt_file_paths
                    .push(PathBuf::from(next_value(&mut args, "--prompts-file")?)),
                "--add-bos" => options.add_bos = true,
                "--top" => options.top = parse_next(&mut args, "--top")?,
                "--index-candidates" => {
                    if saw_index_candidates {
                        return Err(CliError::InvalidValue {
                            flag: "--index-candidates/--index-candidates-list",
                            value: "multiple".to_owned(),
                            message: "provide only one candidate count configuration".to_owned(),
                        });
                    }
                    saw_index_candidates = true;
                    index_candidate_counts_flag = "--index-candidates";
                    options.index_candidate_counts =
                        vec![parse_next(&mut args, "--index-candidates")?];
                }
                "--index-candidates-list" => {
                    if saw_index_candidates {
                        return Err(CliError::InvalidValue {
                            flag: "--index-candidates/--index-candidates-list",
                            value: "multiple".to_owned(),
                            message: "provide only one candidate count configuration".to_owned(),
                        });
                    }
                    saw_index_candidates = true;
                    index_candidate_counts_flag = "--index-candidates-list";
                    options.index_candidate_counts = parse_usize_list(
                        &next_value(&mut args, "--index-candidates-list")?,
                        "--index-candidates-list",
                    )?;
                }
                "--chunk-rows" => options.chunk_rows = parse_next(&mut args, "--chunk-rows")?,
                "--limit-rows" => {
                    if saw_full_vocab {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_limit_rows = true;
                    options.limit_rows = Some(parse_next(&mut args, "--limit-rows")?);
                }
                "--full-vocab" => {
                    if saw_limit_rows {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_full_vocab = true;
                    options.limit_rows = None;
                }
                "--layer-prefix" => options.layer_prefix = parse_next(&mut args, "--layer-prefix")?,
                "--context-capacity" => {
                    options.context_capacity = Some(parse_next(&mut args, "--context-capacity")?)
                }
                "--threads" => options.thread_count = parse_next(&mut args, "--threads")?,
                "--out" => {
                    options.output_path = Some(PathBuf::from(next_value(&mut args, "--out")?))
                }
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }
        if options.candidate_index_paths.is_empty() {
            return Err(CliError::InvalidValue {
                flag: "--candidate-index",
                value: String::new(),
                message: "at least one candidate index path is required".to_owned(),
            });
        }
        if options.token_id_sets.is_empty()
            && options.prompts.is_empty()
            && options.prompt_file_paths.is_empty()
        {
            return Err(CliError::MissingTokens);
        }
        if options.top == 0 {
            return Err(CliError::InvalidValue {
                flag: "--top",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        normalize_index_candidate_counts(
            &mut options.index_candidate_counts,
            index_candidate_counts_flag,
        )?;
        if options.chunk_rows == 0 {
            return Err(CliError::InvalidValue {
                flag: "--chunk-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if matches!(options.limit_rows, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--limit-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if matches!(options.context_capacity, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--context-capacity",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if options.thread_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--threads",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }

    fn resolve_inputs(&self, gguf: &GgufFile) -> CliResult<Vec<Qwen35IndexSweepInput>> {
        let mut inputs = Vec::new();
        for token_ids in &self.token_id_sets {
            inputs.push(Qwen35IndexSweepInput {
                kind: Qwen35IndexSweepInputKind::Tokens,
                label: format_usize_list(token_ids.iter().copied()),
                token_ids: token_ids.clone(),
            });
        }

        let mut prompts = self.prompts.clone();
        for path in &self.prompt_file_paths {
            prompts.extend(read_prompt_lines(path)?);
        }
        if !prompts.is_empty() {
            let tokenizer = GgufTokenizer::from_gguf(gguf)?;
            for prompt in prompts {
                let mut token_ids = tokenizer.encode(&prompt)?;
                add_bos_if_requested(&mut token_ids, &tokenizer, self.add_bos)?;
                if token_ids.is_empty() {
                    return Err(CliError::InvalidValue {
                        flag: "--prompt",
                        value: prompt,
                        message: "prompt produced no token ids".to_owned(),
                    });
                }
                inputs.push(Qwen35IndexSweepInput {
                    kind: Qwen35IndexSweepInputKind::Prompt,
                    label: prompt,
                    token_ids,
                });
            }
        }

        if inputs.is_empty() {
            return Err(CliError::MissingTokens);
        }

        Ok(inputs)
    }
}

impl Qwen35IndexSelectOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            sweep_path: PathBuf::new(),
            min_top1_rate: 1.0,
            max_index_bytes: None,
            max_verify_bytes: None,
            show_count: 8,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--sweep" => options.sweep_path = PathBuf::from(next_value(&mut args, "--sweep")?),
                "--min-top1-rate" => {
                    options.min_top1_rate = parse_next(&mut args, "--min-top1-rate")?
                }
                "--max-index-bytes" => {
                    options.max_index_bytes = Some(parse_next(&mut args, "--max-index-bytes")?)
                }
                "--max-verify-bytes" => {
                    options.max_verify_bytes = Some(parse_next(&mut args, "--max-verify-bytes")?)
                }
                "--show" => options.show_count = parse_next(&mut args, "--show")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.sweep_path.as_os_str().is_empty() {
            return Err(CliError::InvalidValue {
                flag: "--sweep",
                value: String::new(),
                message: "sweep CSV path is required".to_owned(),
            });
        }
        if !options.min_top1_rate.is_finite() || !(0.0..=1.0).contains(&options.min_top1_rate) {
            return Err(CliError::InvalidValue {
                flag: "--min-top1-rate",
                value: options.min_top1_rate.to_string(),
                message: "must be a finite value between 0.0 and 1.0".to_owned(),
            });
        }
        if matches!(options.max_index_bytes, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--max-index-bytes",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if matches!(options.max_verify_bytes, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--max-verify-bytes",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }
        if options.show_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--show",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }
}

impl Qwen35ForwardOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            token_ids: None,
            prompt: None,
            add_bos: false,
            top: 8,
            chunk_rows: 256,
            limit_rows: Some(1024),
            layer_prefix: 0,
            context_capacity: None,
            thread_count: 1,
            expected_logits: Vec::new(),
            expected_logits_file: None,
            reference_tolerance: 1.0e-3,
            write_logits_path: None,
        };
        let mut saw_limit_rows = false;
        let mut saw_full_vocab = false;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--tokens" => {
                    options.token_ids = Some(parse_token_ids(&next_value(&mut args, "--tokens")?)?)
                }
                "--prompt" => options.prompt = Some(next_value(&mut args, "--prompt")?),
                "--add-bos" => options.add_bos = true,
                "--top" => options.top = parse_next(&mut args, "--top")?,
                "--chunk-rows" => options.chunk_rows = parse_next(&mut args, "--chunk-rows")?,
                "--limit-rows" => {
                    if saw_full_vocab {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_limit_rows = true;
                    options.limit_rows = Some(parse_next(&mut args, "--limit-rows")?);
                }
                "--full-vocab" => {
                    if saw_limit_rows {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab",
                            value: "both".to_owned(),
                            message: "provide either --limit-rows or --full-vocab, not both"
                                .to_owned(),
                        });
                    }
                    saw_full_vocab = true;
                    options.limit_rows = None;
                }
                "--layer-prefix" => options.layer_prefix = parse_next(&mut args, "--layer-prefix")?,
                "--context-capacity" => {
                    options.context_capacity = Some(parse_next(&mut args, "--context-capacity")?)
                }
                "--threads" => options.thread_count = parse_next(&mut args, "--threads")?,
                "--expect-logit" => {
                    options
                        .expected_logits
                        .push(parse_reference_logit(&next_value(
                            &mut args,
                            "--expect-logit",
                        )?)?);
                }
                "--expect-logits-file" => {
                    options.expected_logits_file = Some(PathBuf::from(next_value(
                        &mut args,
                        "--expect-logits-file",
                    )?));
                }
                "--reference-tolerance" => {
                    options.reference_tolerance = parse_next(&mut args, "--reference-tolerance")?
                }
                "--write-logits" => {
                    options.write_logits_path =
                        Some(PathBuf::from(next_value(&mut args, "--write-logits")?));
                }
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.token_ids.is_none() && options.prompt.is_none() {
            return Err(CliError::MissingTokens);
        }

        if options.token_ids.is_some() && options.prompt.is_some() {
            return Err(CliError::InvalidValue {
                flag: "--tokens/--prompt",
                value: "both".to_owned(),
                message: "provide either --tokens or --prompt, not both".to_owned(),
            });
        }

        if options.top == 0 {
            return Err(CliError::InvalidValue {
                flag: "--top",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.chunk_rows == 0 {
            return Err(CliError::InvalidValue {
                flag: "--chunk-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if matches!(options.limit_rows, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--limit-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if matches!(options.context_capacity, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--context-capacity",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.thread_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--threads",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if !options.reference_tolerance.is_finite() || options.reference_tolerance < 0.0 {
            return Err(CliError::InvalidValue {
                flag: "--reference-tolerance",
                value: options.reference_tolerance.to_string(),
                message: "must be finite and non-negative".to_owned(),
            });
        }

        Ok(options)
    }

    fn load_expected_logits(&self) -> CliResult<Vec<ReferenceLogit>> {
        let mut expected_logits = self.expected_logits.clone();
        if let Some(path) = &self.expected_logits_file {
            let file_logits = read_reference_logits_file(path)?;
            println!("reference_logits_file: {}", path.display());
            expected_logits.extend(file_logits);
        }

        Ok(expected_logits)
    }

    fn resolve_token_ids(&self, gguf: &GgufFile) -> CliResult<Vec<usize>> {
        if let Some(token_ids) = &self.token_ids {
            return Ok(token_ids.clone());
        }

        let prompt = self.prompt.as_deref().ok_or(CliError::MissingTokens)?;
        let tokenizer = GgufTokenizer::from_gguf(gguf)?;
        let mut token_ids = tokenizer.encode(prompt)?;
        add_bos_if_requested(&mut token_ids, &tokenizer, self.add_bos)?;

        Ok(token_ids)
    }
}

impl Qwen35GenerateOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            token_ids: None,
            prompt: None,
            add_bos: false,
            max_new_tokens: 1,
            chunk_rows: 256,
            limit_rows: Some(1024),
            candidate_token_ids: None,
            bootstrap_candidate_count: None,
            candidate_index_path: None,
            index_candidate_count: 512,
            layer_prefix: 0,
            context_capacity: None,
            thread_count: 1,
        };
        let mut saw_limit_rows = false;
        let mut saw_full_vocab = false;
        let mut saw_candidate_tokens = false;
        let mut saw_bootstrap_candidates = false;
        let mut saw_candidate_index = false;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--tokens" => {
                    options.token_ids = Some(parse_token_ids(&next_value(&mut args, "--tokens")?)?)
                }
                "--prompt" => options.prompt = Some(next_value(&mut args, "--prompt")?),
                "--add-bos" => options.add_bos = true,
                "--max-new-tokens" => {
                    options.max_new_tokens = parse_next(&mut args, "--max-new-tokens")?
                }
                "--chunk-rows" => options.chunk_rows = parse_next(&mut args, "--chunk-rows")?,
                "--limit-rows" => {
                    if saw_full_vocab || saw_candidate_tokens || saw_candidate_index {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab/--candidate-tokens/--candidate-index",
                            value: "multiple".to_owned(),
                            message: "provide only one vocab selection mode".to_owned(),
                        });
                    }
                    saw_limit_rows = true;
                    options.limit_rows = Some(parse_next(&mut args, "--limit-rows")?);
                }
                "--full-vocab" => {
                    if saw_limit_rows || saw_candidate_tokens || saw_candidate_index {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab/--candidate-tokens/--candidate-index",
                            value: "multiple".to_owned(),
                            message: "provide only one vocab selection mode".to_owned(),
                        });
                    }
                    saw_full_vocab = true;
                    options.limit_rows = None;
                }
                "--candidate-tokens" => {
                    if saw_limit_rows || saw_full_vocab || saw_candidate_index {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab/--candidate-tokens/--candidate-index",
                            value: "multiple".to_owned(),
                            message: "provide only one vocab selection mode".to_owned(),
                        });
                    }
                    if saw_bootstrap_candidates {
                        return Err(CliError::InvalidValue {
                            flag: "--candidate-tokens/--bootstrap-candidates/--candidate-index",
                            value: "both".to_owned(),
                            message:
                                "provide explicit candidates, bootstrap candidates, or a candidate index"
                                    .to_owned(),
                        });
                    }
                    saw_candidate_tokens = true;
                    options.limit_rows = None;
                    options.candidate_token_ids = Some(parse_token_ids(&next_value(
                        &mut args,
                        "--candidate-tokens",
                    )?)?);
                }
                "--bootstrap-candidates" => {
                    if saw_candidate_tokens || saw_candidate_index {
                        return Err(CliError::InvalidValue {
                            flag: "--candidate-tokens/--bootstrap-candidates/--candidate-index",
                            value: "both".to_owned(),
                            message:
                                "provide explicit candidates, bootstrap candidates, or a candidate index"
                                    .to_owned(),
                        });
                    }
                    saw_bootstrap_candidates = true;
                    options.bootstrap_candidate_count =
                        Some(parse_next(&mut args, "--bootstrap-candidates")?);
                }
                "--candidate-index" => {
                    if saw_limit_rows
                        || saw_full_vocab
                        || saw_candidate_tokens
                        || saw_bootstrap_candidates
                    {
                        return Err(CliError::InvalidValue {
                            flag: "--limit-rows/--full-vocab/--candidate-tokens/--bootstrap-candidates/--candidate-index",
                            value: "multiple".to_owned(),
                            message: "provide only one vocab selection mode".to_owned(),
                        });
                    }
                    saw_candidate_index = true;
                    options.limit_rows = None;
                    options.candidate_index_path =
                        Some(PathBuf::from(next_value(&mut args, "--candidate-index")?));
                }
                "--index-candidates" => {
                    options.index_candidate_count = parse_next(&mut args, "--index-candidates")?
                }
                "--layer-prefix" => options.layer_prefix = parse_next(&mut args, "--layer-prefix")?,
                "--context-capacity" => {
                    options.context_capacity = Some(parse_next(&mut args, "--context-capacity")?)
                }
                "--threads" => options.thread_count = parse_next(&mut args, "--threads")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.token_ids.is_none() && options.prompt.is_none() {
            return Err(CliError::MissingTokens);
        }

        if options.token_ids.is_some() && options.prompt.is_some() {
            return Err(CliError::InvalidValue {
                flag: "--tokens/--prompt",
                value: "both".to_owned(),
                message: "provide either --tokens or --prompt, not both".to_owned(),
            });
        }

        if options.max_new_tokens == 0 {
            return Err(CliError::InvalidValue {
                flag: "--max-new-tokens",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.chunk_rows == 0 {
            return Err(CliError::InvalidValue {
                flag: "--chunk-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if matches!(options.limit_rows, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--limit-rows",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if matches!(options.bootstrap_candidate_count, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--bootstrap-candidates",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.index_candidate_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--index-candidates",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if matches!(options.context_capacity, Some(0)) {
            return Err(CliError::InvalidValue {
                flag: "--context-capacity",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if options.thread_count == 0 {
            return Err(CliError::InvalidValue {
                flag: "--threads",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }

    fn resolve_token_ids(&self, gguf: &GgufFile) -> CliResult<Vec<usize>> {
        if let Some(token_ids) = &self.token_ids {
            return Ok(token_ids.clone());
        }

        let prompt = self.prompt.as_deref().ok_or(CliError::MissingTokens)?;
        let tokenizer = GgufTokenizer::from_gguf(gguf)?;
        let mut token_ids = tokenizer.encode(prompt)?;
        add_bos_if_requested(&mut token_ids, &tokenizer, self.add_bos)?;

        Ok(token_ids)
    }
}

impl Q8ReportOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            block_size: DEFAULT_Q8_BLOCK_SIZE,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--block-size" => options.block_size = parse_next(&mut args, "--block-size")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.block_size == 0 {
            return Err(CliError::InvalidValue {
                flag: "--block-size",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }
}

impl Q4ReportOptions {
    fn parse(args: impl Iterator<Item = String>) -> CliResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            block_size: DEFAULT_Q4_BLOCK_SIZE,
        };

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => options.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--block-size" => options.block_size = parse_next(&mut args, "--block-size")?,
                "--help" | "-h" => return Err(CliError::Usage),
                other => return Err(CliError::UnknownArgument(other.to_owned())),
            }
        }

        if options.model_path.as_os_str().is_empty() {
            return Err(CliError::MissingModel);
        }

        if options.block_size == 0 {
            return Err(CliError::InvalidValue {
                flag: "--block-size",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        Ok(options)
    }
}

fn next_value(
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    flag: &'static str,
) -> CliResult<String> {
    args.next().ok_or(CliError::MissingValue(flag))
}

fn parse_next<T>(
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    flag: &'static str,
) -> CliResult<T>
where
    T: std::str::FromStr,
    T::Err: fmt::Display,
{
    let value = next_value(args, flag)?;
    value.parse::<T>().map_err(|error| CliError::InvalidValue {
        flag,
        value,
        message: error.to_string(),
    })
}

fn normalize_index_candidate_counts(counts: &mut Vec<usize>, flag: &'static str) -> CliResult<()> {
    if counts.is_empty() {
        return Err(CliError::InvalidValue {
            flag,
            value: String::new(),
            message: "must contain at least one candidate count".to_owned(),
        });
    }
    if counts.contains(&0) {
        return Err(CliError::InvalidValue {
            flag,
            value: "0".to_owned(),
            message: "all counts must be greater than zero".to_owned(),
        });
    }
    counts.sort_unstable();
    counts.dedup();

    Ok(())
}

fn parse_usize_list(value: &str, flag: &'static str) -> CliResult<Vec<usize>> {
    if value.trim().is_empty() {
        return Err(CliError::InvalidValue {
            flag,
            value: value.to_owned(),
            message: "must contain at least one value".to_owned(),
        });
    }

    value
        .split(',')
        .map(str::trim)
        .map(|part| {
            if part.is_empty() {
                return Err(CliError::InvalidValue {
                    flag,
                    value: value.to_owned(),
                    message: "empty value".to_owned(),
                });
            }

            part.parse::<usize>()
                .map_err(|error| CliError::InvalidValue {
                    flag,
                    value: value.to_owned(),
                    message: error.to_string(),
                })
        })
        .collect()
}

fn parse_token_ids(value: &str) -> CliResult<Vec<usize>> {
    parse_usize_list(value, "--tokens")
}

fn read_prompt_lines(path: &Path) -> CliResult<Vec<String>> {
    let contents = std::fs::read_to_string(path)?;
    let prompts = contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if prompts.is_empty() {
        return Err(CliError::InvalidValue {
            flag: "--prompts-file",
            value: path.display().to_string(),
            message: "must contain at least one non-empty prompt".to_owned(),
        });
    }

    Ok(prompts)
}

fn parse_reference_logit(value: &str) -> CliResult<ReferenceLogit> {
    let Some((token_id, logit)) = value.split_once('=') else {
        return Err(CliError::InvalidValue {
            flag: "--expect-logit",
            value: value.to_owned(),
            message: "expected TOKEN_ID=LOGIT".to_owned(),
        });
    };
    if token_id.trim().is_empty() || logit.trim().is_empty() || logit.contains('=') {
        return Err(CliError::InvalidValue {
            flag: "--expect-logit",
            value: value.to_owned(),
            message: "expected TOKEN_ID=LOGIT".to_owned(),
        });
    }

    let token_id = token_id
        .trim()
        .parse::<usize>()
        .map_err(|error| CliError::InvalidValue {
            flag: "--expect-logit",
            value: value.to_owned(),
            message: error.to_string(),
        })?;
    let logit = logit
        .trim()
        .parse::<f32>()
        .map_err(|error| CliError::InvalidValue {
            flag: "--expect-logit",
            value: value.to_owned(),
            message: error.to_string(),
        })?;
    if !logit.is_finite() {
        return Err(CliError::InvalidValue {
            flag: "--expect-logit",
            value: value.to_owned(),
            message: "logit must be finite".to_owned(),
        });
    }

    Ok(ReferenceLogit { token_id, logit })
}

fn read_reference_logits_file(path: &Path) -> CliResult<Vec<ReferenceLogit>> {
    let contents = std::fs::read_to_string(path)?;
    parse_reference_logits_csv(&contents, "--expect-logits-file")
}

fn parse_reference_logits_csv(value: &str, flag: &'static str) -> CliResult<Vec<ReferenceLogit>> {
    let mut logits = Vec::new();
    for (line_index, raw_line) in value.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let columns = line.split(',').map(str::trim).collect::<Vec<_>>();
        if columns.len() == 2
            && columns[0].eq_ignore_ascii_case("token_id")
            && columns[1].eq_ignore_ascii_case("logit")
        {
            continue;
        }
        if columns.len() != 2 || columns[0].is_empty() || columns[1].is_empty() {
            return Err(CliError::InvalidValue {
                flag,
                value: raw_line.to_owned(),
                message: format!("line {} must be token_id,logit", line_index + 1),
            });
        }

        let token_id = columns[0]
            .parse::<usize>()
            .map_err(|error| CliError::InvalidValue {
                flag,
                value: raw_line.to_owned(),
                message: format!("line {} token id: {error}", line_index + 1),
            })?;
        let logit = columns[1]
            .parse::<f32>()
            .map_err(|error| CliError::InvalidValue {
                flag,
                value: raw_line.to_owned(),
                message: format!("line {} logit: {error}", line_index + 1),
            })?;
        if !logit.is_finite() {
            return Err(CliError::InvalidValue {
                flag,
                value: raw_line.to_owned(),
                message: format!("line {} logit must be finite", line_index + 1),
            });
        }

        logits.push(ReferenceLogit { token_id, logit });
    }

    if logits.is_empty() {
        return Err(CliError::InvalidValue {
            flag,
            value: "<empty>".to_owned(),
            message: "must contain at least one reference logit".to_owned(),
        });
    }

    Ok(logits)
}

fn write_qwen35_reference_logits(path: &Path, logits: &Qwen35ChunkedLogits) -> CliResult<()> {
    let mut contents = String::from("# ferrum qwen35 reference logits\n");
    contents.push_str("token_id,logit\n");
    for top in &logits.top_logits {
        contents.push_str(&format!("{},{:.9}\n", top.token_id, top.logit));
    }
    std::fs::write(path, contents)?;

    Ok(())
}

const QWEN35_LM_INDEX_MAGIC_V1: &[u8] = b"FERRUM_QWEN35_LM_INDEX_V1\n";
const QWEN35_LM_INDEX_MAGIC_V2: &[u8] = b"FERRUM_QWEN35_LM_INDEX_V2\n";
const QWEN35_LM_INDEX_MAGIC_V3: &[u8] = b"FERRUM_QWEN35_LM_INDEX_V3\n";
const QWEN35_LM_INDEX_QUANTIZATION_F32: u64 = 0;
const QWEN35_LM_INDEX_QUANTIZATION_Q8: u64 = 1;

fn write_qwen35_lm_index(path: &Path, index: &Qwen35OutputProjectionIndex) -> CliResult<()> {
    let mut file = std::fs::File::create(path)?;
    let quantization = index.value_quantization();
    if quantization == Qwen35ProjectionIndexValueQuantization::Q8 {
        file.write_all(QWEN35_LM_INDEX_MAGIC_V3)?;
    } else {
        file.write_all(QWEN35_LM_INDEX_MAGIC_V2)?;
    }
    write_u64(&mut file, index.vocab_size as u64)?;
    write_u64(&mut file, index.hidden_size as u64)?;
    write_u64(&mut file, index.processed_rows as u64)?;
    write_u64(&mut file, index.feature_spans.len() as u64)?;
    if quantization == Qwen35ProjectionIndexValueQuantization::Q8 {
        write_u64(&mut file, QWEN35_LM_INDEX_QUANTIZATION_Q8)?;
    }
    for span in &index.feature_spans {
        write_u64(&mut file, span.start as u64)?;
        write_u64(&mut file, span.end as u64)?;
    }
    if let Some(q8_values) = &index.q8_values {
        for scale in &q8_values.scales {
            file.write_all(&scale.to_le_bytes())?;
        }
        for value in &q8_values.values {
            file.write_all(&value.to_le_bytes())?;
        }
    } else {
        for value in &index.values {
            file.write_all(&value.to_le_bytes())?;
        }
    }

    Ok(())
}

fn read_qwen35_lm_index(path: &Path) -> CliResult<Qwen35OutputProjectionIndex> {
    let mut file = std::fs::File::open(path)?;
    let mut magic = vec![0u8; QWEN35_LM_INDEX_MAGIC_V3.len()];
    file.read_exact(&mut magic)?;
    if magic != QWEN35_LM_INDEX_MAGIC_V1
        && magic != QWEN35_LM_INDEX_MAGIC_V2
        && magic != QWEN35_LM_INDEX_MAGIC_V3
    {
        return Err(CliError::InvalidValue {
            flag: "--candidate-index",
            value: path.display().to_string(),
            message: "unsupported Qwen35 lm index format".to_owned(),
        });
    }

    let vocab_size = usize_from_u64(read_u64(&mut file)?, "--candidate-index")?;
    let hidden_size = usize_from_u64(read_u64(&mut file)?, "--candidate-index")?;
    let processed_rows = usize_from_u64(read_u64(&mut file)?, "--candidate-index")?;
    let feature_count = usize_from_u64(read_u64(&mut file)?, "--candidate-index")?;
    let quantization = if magic == QWEN35_LM_INDEX_MAGIC_V3 {
        match read_u64(&mut file)? {
            QWEN35_LM_INDEX_QUANTIZATION_F32 => Qwen35ProjectionIndexValueQuantization::F32,
            QWEN35_LM_INDEX_QUANTIZATION_Q8 => Qwen35ProjectionIndexValueQuantization::Q8,
            other => {
                return Err(CliError::InvalidValue {
                    flag: "--candidate-index",
                    value: other.to_string(),
                    message: "unsupported Qwen35 lm index quantization".to_owned(),
                })
            }
        }
    } else {
        Qwen35ProjectionIndexValueQuantization::F32
    };
    let (feature_dims, feature_spans) = if magic == QWEN35_LM_INDEX_MAGIC_V1 {
        let mut feature_dims = Vec::with_capacity(feature_count);
        for _ in 0..feature_count {
            feature_dims.push(usize_from_u64(read_u64(&mut file)?, "--candidate-index")?);
        }
        let mut feature_spans = Vec::with_capacity(feature_count);
        for dim in &feature_dims {
            let end = dim.checked_add(1).ok_or_else(|| CliError::InvalidValue {
                flag: "--candidate-index",
                value: path.display().to_string(),
                message: "index feature span overflow".to_owned(),
            })?;
            feature_spans.push(Qwen35ProjectionFeatureSpan { start: *dim, end });
        }
        (feature_dims, feature_spans)
    } else {
        let mut feature_spans = Vec::with_capacity(feature_count);
        for _ in 0..feature_count {
            feature_spans.push(Qwen35ProjectionFeatureSpan {
                start: usize_from_u64(read_u64(&mut file)?, "--candidate-index")?,
                end: usize_from_u64(read_u64(&mut file)?, "--candidate-index")?,
            });
        }
        let feature_dims = feature_spans
            .iter()
            .map(|span| span.start)
            .collect::<Vec<_>>();
        (feature_dims, feature_spans)
    };

    let value_count =
        processed_rows
            .checked_mul(feature_count)
            .ok_or_else(|| CliError::InvalidValue {
                flag: "--candidate-index",
                value: path.display().to_string(),
                message: "index value count overflow".to_owned(),
            })?;
    let byte_count = value_count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| CliError::InvalidValue {
            flag: "--candidate-index",
            value: path.display().to_string(),
            message: "index byte count overflow".to_owned(),
        })?;
    match quantization {
        Qwen35ProjectionIndexValueQuantization::F32 => {
            let mut bytes = vec![0u8; byte_count];
            file.read_exact(&mut bytes)?;
            let values = bytes
                .chunks_exact(std::mem::size_of::<f32>())
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>();

            Ok(Qwen35OutputProjectionIndex::from_parts_with_spans(
                "output.weight".to_owned(),
                GgmlType::F32,
                vocab_size,
                hidden_size,
                processed_rows,
                feature_dims,
                feature_spans,
                values,
                0,
                0,
                0,
            )?)
        }
        Qwen35ProjectionIndexValueQuantization::Q8 => {
            let mut scale_bytes = vec![0u8; processed_rows * std::mem::size_of::<f32>()];
            file.read_exact(&mut scale_bytes)?;
            let scales = scale_bytes
                .chunks_exact(std::mem::size_of::<f32>())
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>();
            let mut value_bytes = vec![0u8; value_count];
            file.read_exact(&mut value_bytes)?;
            let values = value_bytes
                .into_iter()
                .map(|value| i8::from_le_bytes([value]))
                .collect::<Vec<_>>();

            Ok(Qwen35OutputProjectionIndex::from_q8_parts_with_spans(
                "output.weight".to_owned(),
                GgmlType::F32,
                vocab_size,
                hidden_size,
                processed_rows,
                feature_dims,
                feature_spans,
                Qwen35OutputProjectionIndexQ8Values { values, scales },
                0,
                0,
                0,
            )?)
        }
    }
}

fn write_u64(writer: &mut impl Write, value: u64) -> CliResult<()> {
    writer.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn read_u64(reader: &mut impl Read) -> CliResult<u64> {
    let mut bytes = [0u8; std::mem::size_of::<u64>()];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn usize_from_u64(value: u64, flag: &'static str) -> CliResult<usize> {
    usize::try_from(value).map_err(|error| CliError::InvalidValue {
        flag,
        value: value.to_string(),
        message: error.to_string(),
    })
}

fn checked_add_lm_head_read_bytes(current: usize, next: usize) -> CliResult<usize> {
    current
        .checked_add(next)
        .ok_or_else(|| CliError::InvalidValue {
            flag: "--max-new-tokens",
            value: next.to_string(),
            message: "lm-head read byte counter overflow".to_owned(),
        })
}

fn parse_tiny_quantization(value: &str) -> CliResult<TinyWeightQuantization> {
    match value {
        "q8" | "q8_0" => Ok(TinyWeightQuantization::Q8),
        "q4" | "q4_0" => Ok(TinyWeightQuantization::Q4),
        other => Err(CliError::InvalidValue {
            flag: "--quantization",
            value: other.to_owned(),
            message: "expected q8 or q4".to_owned(),
        }),
    }
}

fn parse_feature_selection(value: &str) -> CliResult<Qwen35ProjectionFeatureSelection> {
    match value {
        "spaced" => Ok(Qwen35ProjectionFeatureSelection::Spaced),
        "norm" | "column-norm" | "column_norm" => Ok(Qwen35ProjectionFeatureSelection::ColumnNorm),
        "block-mean" | "block_mean" | "mean" => Ok(Qwen35ProjectionFeatureSelection::BlockMean),
        other => Err(CliError::InvalidValue {
            flag: "--feature-selection",
            value: other.to_owned(),
            message: "expected spaced, norm, or block-mean".to_owned(),
        }),
    }
}

fn parse_index_value_quantization(
    value: &str,
) -> CliResult<Qwen35ProjectionIndexValueQuantization> {
    match value {
        "f32" | "float32" => Ok(Qwen35ProjectionIndexValueQuantization::F32),
        "q8" | "int8" => Ok(Qwen35ProjectionIndexValueQuantization::Q8),
        other => Err(CliError::InvalidValue {
            flag: "--index-quantization",
            value: other.to_owned(),
            message: "expected f32 or q8".to_owned(),
        }),
    }
}

fn feature_selection_name(value: Qwen35ProjectionFeatureSelection) -> &'static str {
    match value {
        Qwen35ProjectionFeatureSelection::Spaced => "spaced",
        Qwen35ProjectionFeatureSelection::ColumnNorm => "norm",
        Qwen35ProjectionFeatureSelection::BlockMean => "block-mean",
    }
}

fn index_value_quantization_name(value: Qwen35ProjectionIndexValueQuantization) -> &'static str {
    match value {
        Qwen35ProjectionIndexValueQuantization::F32 => "f32",
        Qwen35ProjectionIndexValueQuantization::Q8 => "q8",
    }
}

fn qwen35_validate_index_candidate_counts(
    inventory: &Qwen35Inventory,
    index: &Qwen35OutputProjectionIndex,
    normalized: &Tensor,
    exact: &Qwen35ChunkedLogits,
    candidate_counts: &[usize],
    top: usize,
) -> CliResult<(Qwen35OutputRowCache, Vec<Qwen35IndexCandidateValidation>)> {
    let max_index_candidate_count =
        candidate_counts
            .last()
            .copied()
            .ok_or_else(|| CliError::InvalidValue {
                flag: "--index-candidates-list",
                value: String::new(),
                message: "must contain at least one candidate count".to_owned(),
            })?;
    let approximate = index.top_logits_from_hidden(normalized, max_index_candidate_count)?;
    let candidate_token_ids = approximate
        .top_logits
        .iter()
        .map(|top| top.token_id)
        .collect::<Vec<_>>();
    let candidate_cache = inventory.cache_output_rows(&candidate_token_ids)?;
    let mut validations = Vec::with_capacity(candidate_counts.len());
    for index_candidate_count in candidate_counts {
        let effective_candidate_count = (*index_candidate_count).min(candidate_token_ids.len());
        let scoped_candidate_token_ids = &candidate_token_ids[..effective_candidate_count];
        let verified = candidate_cache.top_logits_from_hidden_for_token_ids(
            normalized,
            scoped_candidate_token_ids,
            top.min(scoped_candidate_token_ids.len()),
        )?;
        validations.push(Qwen35IndexCandidateValidation {
            index_candidate_count: *index_candidate_count,
            effective_candidate_count,
            recovered_top1: recovered_top1(exact, &verified),
            recovered_exact_top_count: recovered_exact_top_count(exact, scoped_candidate_token_ids),
            verified,
        });
    }

    Ok((candidate_cache, validations))
}

fn ensure_qwen35_candidate_index_matches_output(
    index: &Qwen35OutputProjectionIndex,
    vocab_size: usize,
    hidden_size: usize,
) -> CliResult<()> {
    if index.hidden_size != hidden_size {
        return Err(CliError::InvalidValue {
            flag: "--candidate-index",
            value: index.hidden_size.to_string(),
            message: format!("index hidden size must match model hidden size {hidden_size}"),
        });
    }
    if index.processed_rows > vocab_size {
        return Err(CliError::InvalidValue {
            flag: "--candidate-index",
            value: index.processed_rows.to_string(),
            message: format!("index rows must be <= model vocab size {vocab_size}"),
        });
    }

    Ok(())
}

fn append_qwen35_index_sweep_csv_row(csv: &mut String, row: Qwen35IndexSweepCsvRow<'_>) {
    let exact_top1 = row.exact.top_logits.first();
    let verified_top1 = row.validation.verified.top_logits.first();
    let exact_top1_token_id = exact_top1
        .map(|top| top.token_id.to_string())
        .unwrap_or_default();
    let exact_top1_logit = exact_top1
        .map(|top| format!("{:.6}", top.logit))
        .unwrap_or_default();
    let verified_top1_token_id = verified_top1
        .map(|top| top.token_id.to_string())
        .unwrap_or_default();
    let verified_top1_logit = verified_top1
        .map(|top| format!("{:.6}", top.logit))
        .unwrap_or_default();
    let input_token_ids = format_usize_list(row.input.token_ids.iter().copied());
    let estimated_verified_lm_head_read_bytes = row
        .candidate_cache
        .estimated_disk_read_bytes_for_row_count(row.validation.effective_candidate_count);

    csv.push_str(&format!(
        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
        row.input_index,
        qwen35_index_sweep_input_kind_name(row.input.kind),
        csv_field(&row.input.label),
        csv_field(&input_token_ids),
        row.input.token_ids.len(),
        csv_field(&row.index_path.display().to_string()),
        row.index.processed_rows,
        row.index.feature_count(),
        index_value_quantization_name(row.index.value_quantization()),
        row.index.resident_bytes(),
        row.validation.index_candidate_count,
        row.validation.effective_candidate_count,
        row.exact.processed_rows,
        row.exact.disk_read_bytes,
        estimated_verified_lm_head_read_bytes,
        row.candidate_cache.disk_read_bytes(),
        row.candidate_cache.len(),
        row.validation.recovered_top1,
        row.validation.recovered_exact_top_count,
        exact_top1_token_id,
        exact_top1_logit,
        verified_top1_token_id,
        verified_top1_logit,
        row.layer_prefix,
        row.context_capacity,
        row.estimated_cache_bytes,
        row.allocated_cache_bytes
    ));
}

fn read_qwen35_index_sweep_csv(path: &Path) -> CliResult<Vec<Qwen35IndexSweepRecord>> {
    let contents = std::fs::read_to_string(path)?;
    parse_qwen35_index_sweep_csv(&contents, "--sweep")
}

fn parse_qwen35_index_sweep_csv(
    contents: &str,
    flag: &'static str,
) -> CliResult<Vec<Qwen35IndexSweepRecord>> {
    let records = parse_csv_records(contents, flag)?;
    let Some((header, rows)) = records.split_first() else {
        return Err(CliError::InvalidValue {
            flag,
            value: "<empty>".to_owned(),
            message: "sweep CSV must contain a header".to_owned(),
        });
    };
    let mut parsed = Vec::with_capacity(rows.len());
    for (row_index, row) in rows.iter().enumerate() {
        parsed.push(parse_qwen35_index_sweep_record(
            header,
            row,
            row_index + 2,
            flag,
        )?);
    }
    if parsed.is_empty() {
        return Err(CliError::InvalidValue {
            flag,
            value: "<empty>".to_owned(),
            message: "sweep CSV must contain at least one data row".to_owned(),
        });
    }

    Ok(parsed)
}

fn parse_qwen35_index_sweep_record(
    header: &[String],
    row: &[String],
    line_number: usize,
    flag: &'static str,
) -> CliResult<Qwen35IndexSweepRecord> {
    Ok(Qwen35IndexSweepRecord {
        input_index: parse_csv_usize_field(header, row, "input_index", line_number, flag)?,
        candidate_index_path: csv_required_field(
            header,
            row,
            "candidate_index_path",
            line_number,
            flag,
        )?
        .to_owned(),
        candidate_index_rows: parse_csv_usize_field(
            header,
            row,
            "candidate_index_rows",
            line_number,
            flag,
        )?,
        candidate_index_features: parse_csv_usize_field(
            header,
            row,
            "candidate_index_features",
            line_number,
            flag,
        )?,
        candidate_index_quantization: csv_required_field(
            header,
            row,
            "candidate_index_quantization",
            line_number,
            flag,
        )?
        .to_owned(),
        candidate_index_resident_bytes: parse_csv_usize_field(
            header,
            row,
            "candidate_index_resident_bytes",
            line_number,
            flag,
        )?,
        index_candidates: parse_csv_usize_field(
            header,
            row,
            "index_candidates",
            line_number,
            flag,
        )?,
        effective_candidates: parse_csv_usize_field(
            header,
            row,
            "effective_candidates",
            line_number,
            flag,
        )?,
        exact_lm_head_read_bytes: parse_csv_usize_field(
            header,
            row,
            "exact_lm_head_read_bytes",
            line_number,
            flag,
        )?,
        estimated_verified_lm_head_read_bytes: parse_csv_usize_field(
            header,
            row,
            "estimated_verified_lm_head_read_bytes",
            line_number,
            flag,
        )?,
        recovered_top1: parse_csv_bool_field(header, row, "recovered_top1", line_number, flag)?,
        recovered_exact_top_count: parse_csv_usize_field(
            header,
            row,
            "recovered_exact_top_count",
            line_number,
            flag,
        )?,
    })
}

fn parse_csv_records(contents: &str, flag: &'static str) -> CliResult<Vec<Vec<String>>> {
    let mut records = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut chars = contents.chars().peekable();
    let mut in_quotes = false;
    let mut line_number = 1usize;

    while let Some(character) = chars.next() {
        if in_quotes {
            match character {
                '"' if chars.peek() == Some(&'"') => {
                    field.push('"');
                    chars.next();
                }
                '"' => in_quotes = false,
                _ => field.push(character),
            }
            continue;
        }

        match character {
            '"' if field.is_empty() => in_quotes = true,
            ',' => {
                row.push(std::mem::take(&mut field));
            }
            '\n' => {
                row.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut row));
                line_number += 1;
            }
            '\r' => {}
            _ => field.push(character),
        }
    }

    if in_quotes {
        return Err(CliError::InvalidValue {
            flag,
            value: line_number.to_string(),
            message: "unterminated quoted CSV field".to_owned(),
        });
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        records.push(row);
    }

    Ok(records)
}

fn csv_required_field<'a>(
    header: &[String],
    row: &'a [String],
    name: &'static str,
    line_number: usize,
    flag: &'static str,
) -> CliResult<&'a str> {
    let column_index = csv_column(header, name, flag)?;
    row.get(column_index)
        .map(String::as_str)
        .ok_or_else(|| CliError::InvalidValue {
            flag,
            value: line_number.to_string(),
            message: format!("line {line_number} is missing column {name}"),
        })
}

fn csv_column(header: &[String], name: &'static str, flag: &'static str) -> CliResult<usize> {
    header
        .iter()
        .position(|column| column == name)
        .ok_or_else(|| CliError::InvalidValue {
            flag,
            value: name.to_owned(),
            message: "sweep CSV is missing a required column".to_owned(),
        })
}

fn parse_csv_usize_field(
    header: &[String],
    row: &[String],
    name: &'static str,
    line_number: usize,
    flag: &'static str,
) -> CliResult<usize> {
    let value = csv_required_field(header, row, name, line_number, flag)?;
    value
        .parse::<usize>()
        .map_err(|error| CliError::InvalidValue {
            flag,
            value: value.to_owned(),
            message: format!("line {line_number} column {name}: {error}"),
        })
}

fn parse_csv_bool_field(
    header: &[String],
    row: &[String],
    name: &'static str,
    line_number: usize,
    flag: &'static str,
) -> CliResult<bool> {
    match csv_required_field(header, row, name, line_number, flag)? {
        "true" => Ok(true),
        "false" => Ok(false),
        value => Err(CliError::InvalidValue {
            flag,
            value: value.to_owned(),
            message: format!("line {line_number} column {name}: expected true or false"),
        }),
    }
}

fn summarize_qwen35_index_sweep_records(
    records: &[Qwen35IndexSweepRecord],
) -> CliResult<Vec<Qwen35IndexProfileSummary>> {
    if records.is_empty() {
        return Err(CliError::InvalidValue {
            flag: "--sweep",
            value: "<empty>".to_owned(),
            message: "sweep CSV must contain at least one data row".to_owned(),
        });
    }

    let total_input_indices = records
        .iter()
        .map(|record| record.input_index)
        .collect::<BTreeSet<_>>();
    let total_inputs = total_input_indices.len();
    let mut accumulators = BTreeMap::<Qwen35IndexProfileKey, Qwen35IndexProfileAccumulator>::new();
    for record in records {
        let key = Qwen35IndexProfileKey {
            candidate_index_path: record.candidate_index_path.clone(),
            index_candidates: record.index_candidates,
        };
        let accumulator =
            accumulators
                .entry(key.clone())
                .or_insert_with(|| Qwen35IndexProfileAccumulator {
                    key,
                    candidate_index_rows: record.candidate_index_rows,
                    candidate_index_features: record.candidate_index_features,
                    candidate_index_quantization: record.candidate_index_quantization.clone(),
                    candidate_index_resident_bytes: record.candidate_index_resident_bytes,
                    effective_candidates: record.effective_candidates,
                    estimated_verified_lm_head_read_bytes: record
                        .estimated_verified_lm_head_read_bytes,
                    exact_lm_head_read_bytes: record.exact_lm_head_read_bytes,
                    covered_input_indices: BTreeSet::new(),
                    recovered_top1_input_indices: BTreeSet::new(),
                    recovered_exact_top_count_total: 0,
                    record_count: 0,
                });

        accumulator.candidate_index_rows = accumulator
            .candidate_index_rows
            .max(record.candidate_index_rows);
        accumulator.candidate_index_features = accumulator
            .candidate_index_features
            .max(record.candidate_index_features);
        accumulator.candidate_index_resident_bytes = accumulator
            .candidate_index_resident_bytes
            .max(record.candidate_index_resident_bytes);
        accumulator.effective_candidates = accumulator
            .effective_candidates
            .max(record.effective_candidates);
        accumulator.estimated_verified_lm_head_read_bytes = accumulator
            .estimated_verified_lm_head_read_bytes
            .max(record.estimated_verified_lm_head_read_bytes);
        accumulator.exact_lm_head_read_bytes = accumulator
            .exact_lm_head_read_bytes
            .max(record.exact_lm_head_read_bytes);
        accumulator.covered_input_indices.insert(record.input_index);
        if record.recovered_top1 {
            accumulator
                .recovered_top1_input_indices
                .insert(record.input_index);
        }
        accumulator.recovered_exact_top_count_total += record.recovered_exact_top_count;
        accumulator.record_count += 1;
    }

    Ok(accumulators
        .into_values()
        .map(|accumulator| {
            let covered_inputs = accumulator.covered_input_indices.len();
            let recovered_top1_inputs = accumulator.recovered_top1_input_indices.len();
            let top1_rate = recovered_top1_inputs as f32 / total_inputs as f32;
            let recovered_exact_top_count_avg = accumulator.recovered_exact_top_count_total as f32
                / accumulator.record_count as f32;
            Qwen35IndexProfileSummary {
                key: accumulator.key,
                candidate_index_rows: accumulator.candidate_index_rows,
                candidate_index_features: accumulator.candidate_index_features,
                candidate_index_quantization: accumulator.candidate_index_quantization,
                candidate_index_resident_bytes: accumulator.candidate_index_resident_bytes,
                effective_candidates: accumulator.effective_candidates,
                estimated_verified_lm_head_read_bytes: accumulator
                    .estimated_verified_lm_head_read_bytes,
                exact_lm_head_read_bytes: accumulator.exact_lm_head_read_bytes,
                covered_inputs,
                recovered_top1_inputs,
                total_inputs,
                top1_rate,
                recovered_exact_top_count_total: accumulator.recovered_exact_top_count_total,
                recovered_exact_top_count_avg,
            }
        })
        .collect())
}

fn compare_qwen35_index_profile_summaries(
    left: &Qwen35IndexProfileSummary,
    right: &Qwen35IndexProfileSummary,
) -> std::cmp::Ordering {
    right
        .top1_rate
        .total_cmp(&left.top1_rate)
        .then_with(|| {
            qwen35_index_profile_score_bytes(left).cmp(&qwen35_index_profile_score_bytes(right))
        })
        .then_with(|| {
            left.candidate_index_resident_bytes
                .cmp(&right.candidate_index_resident_bytes)
        })
        .then_with(|| {
            left.estimated_verified_lm_head_read_bytes
                .cmp(&right.estimated_verified_lm_head_read_bytes)
        })
        .then_with(|| left.key.index_candidates.cmp(&right.key.index_candidates))
        .then_with(|| {
            left.key
                .candidate_index_path
                .cmp(&right.key.candidate_index_path)
        })
}

fn compare_qwen35_index_profile_cost(
    left: &Qwen35IndexProfileSummary,
    right: &Qwen35IndexProfileSummary,
) -> std::cmp::Ordering {
    qwen35_index_profile_score_bytes(left)
        .cmp(&qwen35_index_profile_score_bytes(right))
        .then_with(|| {
            left.candidate_index_resident_bytes
                .cmp(&right.candidate_index_resident_bytes)
        })
        .then_with(|| {
            left.estimated_verified_lm_head_read_bytes
                .cmp(&right.estimated_verified_lm_head_read_bytes)
        })
        .then_with(|| right.top1_rate.total_cmp(&left.top1_rate))
        .then_with(|| left.key.index_candidates.cmp(&right.key.index_candidates))
        .then_with(|| {
            left.key
                .candidate_index_path
                .cmp(&right.key.candidate_index_path)
        })
}

fn qwen35_index_profile_score_bytes(summary: &Qwen35IndexProfileSummary) -> usize {
    summary
        .candidate_index_resident_bytes
        .saturating_add(summary.estimated_verified_lm_head_read_bytes)
}

fn print_qwen35_index_profile_summary(summary: &Qwen35IndexProfileSummary, prefix: &str) {
    println!(
        "{prefix}candidate_index_path: {}",
        summary.key.candidate_index_path
    );
    println!("{prefix}index_candidates: {}", summary.key.index_candidates);
    println!(
        "{prefix}candidate_index_rows: {}",
        summary.candidate_index_rows
    );
    println!(
        "{prefix}candidate_index_features: {}",
        summary.candidate_index_features
    );
    println!(
        "{prefix}candidate_index_quantization: {}",
        summary.candidate_index_quantization
    );
    println!(
        "{prefix}candidate_index_resident_bytes: {}",
        summary.candidate_index_resident_bytes
    );
    println!(
        "{prefix}estimated_verified_lm_head_read_bytes: {}",
        summary.estimated_verified_lm_head_read_bytes
    );
    println!(
        "{prefix}exact_lm_head_read_bytes: {}",
        summary.exact_lm_head_read_bytes
    );
    println!(
        "{prefix}score_bytes: {}",
        qwen35_index_profile_score_bytes(summary)
    );
    println!(
        "{prefix}top1_rate: {:.3} ({}/{})",
        summary.top1_rate, summary.recovered_top1_inputs, summary.total_inputs
    );
    println!(
        "{prefix}covered_inputs: {}/{}",
        summary.covered_inputs, summary.total_inputs
    );
    println!(
        "{prefix}recovered_exact_top_count_avg: {:.3}",
        summary.recovered_exact_top_count_avg
    );
    println!(
        "{prefix}recovered_exact_top_count_total: {}",
        summary.recovered_exact_top_count_total
    );
}

fn qwen35_index_sweep_input_kind_name(kind: Qwen35IndexSweepInputKind) -> &'static str {
    match kind {
        Qwen35IndexSweepInputKind::Tokens => "tokens",
        Qwen35IndexSweepInputKind::Prompt => "prompt",
    }
}

fn csv_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn recovered_top1(exact: &Qwen35ChunkedLogits, verified: &Qwen35ChunkedLogits) -> bool {
    exact
        .top_logits
        .first()
        .zip(verified.top_logits.first())
        .is_some_and(|(exact, verified)| exact.token_id == verified.token_id)
}

fn recovered_exact_top_count(exact: &Qwen35ChunkedLogits, candidate_token_ids: &[usize]) -> usize {
    let mut sorted_candidate_token_ids = candidate_token_ids.to_vec();
    sorted_candidate_token_ids.sort_unstable();
    sorted_candidate_token_ids.dedup();
    exact
        .top_logits
        .iter()
        .filter(|top| {
            sorted_candidate_token_ids
                .binary_search(&top.token_id)
                .is_ok()
        })
        .count()
}

fn format_usize_list(counts: impl Iterator<Item = usize>) -> String {
    counts
        .map(|count| count.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn top_logits(logits: &[f32], top: usize) -> Vec<(usize, f32)> {
    let mut indexed = logits.iter().copied().enumerate().collect::<Vec<_>>();
    indexed.sort_by(|(left_index, left), (right_index, right)| {
        right
            .total_cmp(left)
            .then_with(|| left_index.cmp(right_index))
    });
    indexed.truncate(top.min(indexed.len()));
    indexed
}

fn tensor_checksum(tensor: &Tensor) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    tensor.as_slice().iter().fold(FNV_OFFSET, |hash, value| {
        let mut next = hash;
        for byte in value.to_bits().to_le_bytes() {
            next ^= u64::from(byte);
            next = next.wrapping_mul(FNV_PRIME);
        }
        next
    })
}

fn validate_qwen35_reference_logits(
    logits: &Qwen35ChunkedLogits,
    expected_logits: &[ReferenceLogit],
    tolerance: f32,
) -> CliResult<()> {
    println!("reference_logits:");
    for expected in expected_logits {
        let Some(actual) = logits
            .top_logits
            .iter()
            .find(|top| top.token_id == expected.token_id)
        else {
            return Err(CliError::InvalidValue {
                flag: "--expect-logit",
                value: format!("{}={}", expected.token_id, expected.logit),
                message: "token was not present in reported top logits; increase --top or adjust the vocab row limit".to_owned(),
            });
        };
        let abs_diff = (actual.logit - expected.logit).abs();
        println!(
            "  token_id={} expected={:.6} actual={:.6} abs_diff={:.6} tolerance={:.6}",
            expected.token_id, expected.logit, actual.logit, abs_diff, tolerance
        );
        if abs_diff > tolerance {
            return Err(CliError::InvalidValue {
                flag: "--expect-logit",
                value: format!("{}={}", expected.token_id, expected.logit),
                message: format!(
                    "actual logit {:.6} differs by {:.6}, above tolerance {:.6}",
                    actual.logit, abs_diff, tolerance
                ),
            });
        }
    }
    println!("reference_validation: passed");

    Ok(())
}

type CliResult<T> = Result<T, CliError>;

#[derive(Debug)]
enum CliError {
    Usage,
    MissingModel,
    MissingPrompt,
    MissingTokens,
    MissingValue(&'static str),
    InvalidValue {
        flag: &'static str,
        value: String,
        message: String,
    },
    UnknownArgument(String),
    Io(io::Error),
    Format(FormatError),
    Model(ModelError),
    Generation(ferrum_generation::GenerationError),
    Quant(QuantError),
    Tokenizer(TokenizerError),
    UnsupportedGgufRuntime {
        architecture: String,
        blockers: Vec<String>,
    },
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage => f.write_str(
                "usage: ferrum-cli run --model PATH --prompt TEXT [--add-bos] [--quantization q8|q4] [--quant-block-size N] [--threads N] [options] | ferrum-cli inspect --model PATH [--metadata] | ferrum-cli llama-forward --model PATH (--tokens IDS | --prompt TEXT) [--add-bos] [--top N] [--threads N] | ferrum-cli qwen35-embed --model PATH (--tokens IDS | --prompt TEXT) [--add-bos] [--preview N] | ferrum-cli qwen35-lm-head --model PATH (--tokens IDS | --prompt TEXT) [--add-bos] [--top N] [--chunk-rows N] [--limit-rows N] | ferrum-cli qwen35-lm-index --model PATH --out PATH [--features N] [--feature-selection spaced|norm|block-mean] [--index-quantization f32|q8] [--chunk-rows N] [--limit-rows N|--full-vocab] | ferrum-cli qwen35-index-validate --model PATH --candidate-index PATH (--tokens IDS | --prompt TEXT) [--add-bos] [--top N] [--index-candidates N|--index-candidates-list IDS] [--chunk-rows N] [--limit-rows N|--full-vocab] [--layer-prefix N] [--context-capacity N] [--threads N] | ferrum-cli qwen35-index-sweep --model PATH --candidate-index PATH [--candidate-index PATH...] (--tokens IDS | --prompt TEXT | --prompts-file PATH)... [--add-bos] [--top N] [--index-candidates N|--index-candidates-list IDS] [--chunk-rows N] [--limit-rows N|--full-vocab] [--layer-prefix N] [--context-capacity N] [--threads N] [--out PATH] | ferrum-cli qwen35-index-select --sweep PATH [--min-top1-rate P] [--max-index-bytes N] [--max-verify-bytes N] [--show N] | ferrum-cli qwen35-forward --model PATH (--tokens IDS | --prompt TEXT) [--add-bos] [--layer-prefix N] [--context-capacity N] [--top N] [--chunk-rows N] [--limit-rows N|--full-vocab] [--threads N] [--expect-logit TOKEN=LOGIT] [--expect-logits-file PATH] [--write-logits PATH] [--reference-tolerance EPS] | ferrum-cli qwen35-generate --model PATH (--tokens IDS | --prompt TEXT) [--add-bos] [--max-new-tokens N] [--layer-prefix N] [--context-capacity N] [--chunk-rows N] [--limit-rows N|--full-vocab|--candidate-tokens IDS|--candidate-index PATH] [--bootstrap-candidates N] [--index-candidates N] [--threads N] | ferrum-cli q8-report --model PATH [--block-size N] | ferrum-cli q4-report --model PATH [--block-size N] | ferrum-cli cuda-info",
            ),
            Self::MissingModel => f.write_str("--model is required"),
            Self::MissingPrompt => f.write_str("--prompt is required unless --interactive is set"),
            Self::MissingTokens => f.write_str("--tokens or --prompt is required"),
            Self::MissingValue(flag) => write!(f, "{flag} requires a value"),
            Self::InvalidValue {
                flag,
                value,
                message,
            } => write!(f, "{flag} value {value:?} is invalid: {message}"),
            Self::UnknownArgument(argument) => write!(f, "unknown argument: {argument}"),
            Self::Io(error) => write!(f, "io error: {error}"),
            Self::Format(error) => write!(f, "format error: {error}"),
            Self::Model(error) => write!(f, "model error: {error}"),
            Self::Generation(error) => write!(f, "generation error: {error}"),
            Self::Quant(error) => write!(f, "quantization error: {error}"),
            Self::Tokenizer(error) => write!(f, "tokenizer error: {error}"),
            Self::UnsupportedGgufRuntime {
                architecture,
                blockers,
            } => {
                write!(
                    f,
                    "GGUF architecture {architecture} is not runnable by this runtime yet"
                )?;
                if !blockers.is_empty() {
                    write!(f, ": {}", blockers.join("; "))?;
                }
                Ok(())
            }
        }
    }
}

impl Error for CliError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Format(error) => Some(error),
            Self::Model(error) => Some(error),
            Self::Generation(error) => Some(error),
            Self::Quant(error) => Some(error),
            Self::Tokenizer(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for CliError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<FormatError> for CliError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl From<ModelError> for CliError {
    fn from(value: ModelError) -> Self {
        Self::Model(value)
    }
}

impl From<ferrum_generation::GenerationError> for CliError {
    fn from(value: ferrum_generation::GenerationError) -> Self {
        Self::Generation(value)
    }
}

impl From<QuantError> for CliError {
    fn from(value: QuantError) -> Self {
        Self::Quant(value)
    }
}

impl From<TokenizerError> for CliError {
    fn from(value: TokenizerError) -> Self {
        Self::Tokenizer(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_token_ids_accepts_comma_separated_values() {
        let token_ids = parse_token_ids("1, 2,3").unwrap();

        assert_eq!(token_ids, vec![1, 2, 3]);
    }

    #[test]
    fn parse_token_ids_rejects_empty_slots() {
        let error = parse_token_ids("1,,2").unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--tokens",
                ..
            }
        ));
    }

    #[test]
    fn parse_reference_logit_accepts_token_logit_pair() {
        let reference = parse_reference_logit("220=5.796144").unwrap();

        assert_eq!(
            reference,
            ReferenceLogit {
                token_id: 220,
                logit: 5.796144
            }
        );
    }

    #[test]
    fn parse_reference_logit_rejects_non_finite_logit() {
        let error = parse_reference_logit("220=NaN").unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--expect-logit",
                ..
            }
        ));
    }

    #[test]
    fn parse_reference_logits_csv_accepts_header_and_comments() {
        let references = parse_reference_logits_csv(
            "# reference from external runtime\ntoken_id, logit\n220,5.796144\n269, 5.498411\n",
            "--expect-logits-file",
        )
        .unwrap();

        assert_eq!(
            references,
            vec![
                ReferenceLogit {
                    token_id: 220,
                    logit: 5.796144
                },
                ReferenceLogit {
                    token_id: 269,
                    logit: 5.498411
                }
            ]
        );
    }

    #[test]
    fn parse_reference_logits_csv_rejects_empty_input() {
        let error =
            parse_reference_logits_csv("# no rows\n token_id,logit\n", "--expect-logits-file")
                .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--expect-logits-file",
                ..
            }
        ));
    }

    #[test]
    fn parse_feature_selection_accepts_aliases() {
        assert_eq!(
            parse_feature_selection("spaced").unwrap(),
            Qwen35ProjectionFeatureSelection::Spaced
        );
        assert_eq!(
            parse_feature_selection("column-norm").unwrap(),
            Qwen35ProjectionFeatureSelection::ColumnNorm
        );
        assert_eq!(
            parse_feature_selection("mean").unwrap(),
            Qwen35ProjectionFeatureSelection::BlockMean
        );
        assert_eq!(
            parse_feature_selection("block-mean").unwrap(),
            Qwen35ProjectionFeatureSelection::BlockMean
        );
    }

    #[test]
    fn parse_index_value_quantization_accepts_aliases() {
        assert_eq!(
            parse_index_value_quantization("f32").unwrap(),
            Qwen35ProjectionIndexValueQuantization::F32
        );
        assert_eq!(
            parse_index_value_quantization("int8").unwrap(),
            Qwen35ProjectionIndexValueQuantization::Q8
        );
    }

    #[test]
    fn qwen35_lm_index_round_trips_feature_spans() {
        let path = PathBuf::from("target/qwen35-lm-index-round-trip-test.fidx");
        std::fs::create_dir_all("target").unwrap();
        let _ = std::fs::remove_file(&path);
        let index = Qwen35OutputProjectionIndex::from_parts_with_spans(
            "output.weight".to_owned(),
            GgmlType::F32,
            3,
            4,
            3,
            vec![0, 2],
            vec![
                Qwen35ProjectionFeatureSpan { start: 0, end: 2 },
                Qwen35ProjectionFeatureSpan { start: 2, end: 4 },
            ],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            0,
            0,
            0,
        )
        .unwrap();

        write_qwen35_lm_index(&path, &index).unwrap();
        let loaded = read_qwen35_lm_index(&path).unwrap();

        assert_eq!(loaded.feature_dims, index.feature_dims);
        assert_eq!(loaded.feature_spans, index.feature_spans);
        assert_eq!(loaded.values, index.values);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn qwen35_lm_index_round_trips_q8_values() {
        let path = PathBuf::from("target/qwen35-lm-index-q8-round-trip-test.fidx");
        std::fs::create_dir_all("target").unwrap();
        let _ = std::fs::remove_file(&path);
        let index = Qwen35OutputProjectionIndex::from_q8_parts_with_spans(
            "output.weight".to_owned(),
            GgmlType::F32,
            3,
            4,
            3,
            vec![0, 2],
            vec![
                Qwen35ProjectionFeatureSpan { start: 0, end: 2 },
                Qwen35ProjectionFeatureSpan { start: 2, end: 4 },
            ],
            Qwen35OutputProjectionIndexQ8Values {
                values: vec![1, -2, 3, -4, 5, -6],
                scales: vec![0.1, 0.2, 0.3],
            },
            0,
            0,
            0,
        )
        .unwrap();

        write_qwen35_lm_index(&path, &index).unwrap();
        let loaded = read_qwen35_lm_index(&path).unwrap();

        assert_eq!(
            loaded.value_quantization(),
            Qwen35ProjectionIndexValueQuantization::Q8
        );
        assert_eq!(loaded.feature_dims, index.feature_dims);
        assert_eq!(loaded.feature_spans, index.feature_spans);
        assert_eq!(loaded.q8_values, index.q8_values);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn top_logits_returns_descending_scores_with_stable_ties() {
        let top = top_logits(&[0.1, 0.5, -1.0, 0.5], 3);

        assert_eq!(top, vec![(1, 0.5), (3, 0.5), (0, 0.1)]);
    }

    #[test]
    fn csv_field_quotes_commas_and_quotes() {
        assert_eq!(csv_field("hello"), "hello");
        assert_eq!(csv_field("hello, \"world\""), "\"hello, \"\"world\"\"\"");
    }

    #[test]
    fn run_options_parse_add_bos() {
        let command = CliCommand::parse(
            [
                "run",
                "--model",
                "model.gguf",
                "--prompt",
                "hello world",
                "--add-bos",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Run(options) = command else {
            panic!("expected run command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(options.prompt.as_deref(), Some("hello world"));
        assert!(options.add_bos);
        assert_eq!(options.quantization, None);
        assert_eq!(options.thread_count, 1);
    }

    #[test]
    fn run_options_parse_quantization() {
        let command = CliCommand::parse(
            [
                "run",
                "--model",
                "tiny.ferrum",
                "--prompt",
                "hello world",
                "--quantization",
                "q4",
                "--quant-block-size",
                "16",
                "--threads",
                "4",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Run(options) = command else {
            panic!("expected run command");
        };

        assert_eq!(options.quantization, Some(TinyWeightQuantization::Q4));
        assert_eq!(options.quant_block_size, Some(16));
        assert_eq!(options.thread_count, 4);
    }

    #[test]
    fn run_options_reject_invalid_quantization() {
        let error = CliCommand::parse(
            [
                "run",
                "--model",
                "tiny.ferrum",
                "--prompt",
                "hello world",
                "--quantization",
                "q2",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--quantization",
                ..
            }
        ));
    }

    #[test]
    fn run_options_reject_zero_quant_block_size() {
        let error = CliCommand::parse(
            [
                "run",
                "--model",
                "tiny.ferrum",
                "--prompt",
                "hello world",
                "--quant-block-size",
                "0",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--quant-block-size",
                ..
            }
        ));
    }

    #[test]
    fn run_options_reject_zero_threads() {
        let error = CliCommand::parse(
            [
                "run",
                "--model",
                "tiny.ferrum",
                "--prompt",
                "hello world",
                "--threads",
                "0",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--threads",
                ..
            }
        ));
    }

    #[test]
    fn detects_gguf_model_paths_case_insensitively() {
        assert!(is_gguf_model_path(Path::new("model.gguf")));
        assert!(is_gguf_model_path(Path::new("MODEL.GGUF")));
        assert!(!is_gguf_model_path(Path::new("tiny.ferrum")));
        assert!(!is_gguf_model_path(Path::new("gguf")));
    }

    #[test]
    fn llama_forward_options_parse_required_flags() {
        let command = CliCommand::parse(
            [
                "llama-forward",
                "--model",
                "model.gguf",
                "--tokens",
                "1,2,3",
                "--top",
                "4",
                "--threads",
                "3",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::LlamaForward(options) = command else {
            panic!("expected llama-forward command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(options.token_ids, Some(vec![1, 2, 3]));
        assert_eq!(options.prompt, None);
        assert!(!options.add_bos);
        assert_eq!(options.top, 4);
        assert_eq!(options.thread_count, 3);
    }

    #[test]
    fn llama_forward_options_parse_prompt_input() {
        let command = CliCommand::parse(
            [
                "llama-forward",
                "--model",
                "model.gguf",
                "--prompt",
                "hello world",
                "--add-bos",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::LlamaForward(options) = command else {
            panic!("expected llama-forward command");
        };

        assert_eq!(options.token_ids, None);
        assert_eq!(options.prompt.as_deref(), Some("hello world"));
        assert!(options.add_bos);
    }

    #[test]
    fn llama_forward_options_require_tokens() {
        let error = CliCommand::parse(
            ["llama-forward", "--model", "model.gguf"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(error, CliError::MissingTokens));
    }

    #[test]
    fn llama_forward_options_reject_prompt_and_tokens_together() {
        let error = CliCommand::parse(
            [
                "llama-forward",
                "--model",
                "model.gguf",
                "--tokens",
                "1,2",
                "--prompt",
                "hello",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--tokens/--prompt",
                ..
            }
        ));
    }

    #[test]
    fn qwen35_embed_options_parse_prompt_input() {
        let command = CliCommand::parse(
            [
                "qwen35-embed",
                "--model",
                "model.gguf",
                "--prompt",
                "hello world",
                "--add-bos",
                "--preview",
                "4",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Embed(options) = command else {
            panic!("expected qwen35-embed command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(options.token_ids, None);
        assert_eq!(options.prompt.as_deref(), Some("hello world"));
        assert!(options.add_bos);
        assert_eq!(options.preview, 4);
    }

    #[test]
    fn qwen35_embed_options_parse_token_ids() {
        let command = CliCommand::parse(
            ["qwen35-embed", "--model", "model.gguf", "--tokens", "1,2,3"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Embed(options) = command else {
            panic!("expected qwen35-embed command");
        };

        assert_eq!(options.token_ids, Some(vec![1, 2, 3]));
        assert_eq!(options.preview, 8);
    }

    #[test]
    fn qwen35_lm_head_options_parse_token_ids() {
        let command = CliCommand::parse(
            [
                "qwen35-lm-head",
                "--model",
                "model.gguf",
                "--tokens",
                "1,2,3",
                "--top",
                "4",
                "--chunk-rows",
                "32",
                "--limit-rows",
                "128",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35LmHead(options) = command else {
            panic!("expected qwen35-lm-head command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(options.token_ids, Some(vec![1, 2, 3]));
        assert_eq!(options.prompt, None);
        assert_eq!(options.top, 4);
        assert_eq!(options.chunk_rows, 32);
        assert_eq!(options.limit_rows, Some(128));
    }

    #[test]
    fn qwen35_lm_head_options_reject_zero_chunk_rows() {
        let error = CliCommand::parse(
            [
                "qwen35-lm-head",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--chunk-rows",
                "0",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--chunk-rows",
                ..
            }
        ));
    }

    #[test]
    fn qwen35_lm_index_options_parse_defaults() {
        let command = CliCommand::parse(
            [
                "qwen35-lm-index",
                "--model",
                "model.gguf",
                "--out",
                "target/index.fidx",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35LmIndex(options) = command else {
            panic!("expected qwen35-lm-index command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(options.output_path, PathBuf::from("target/index.fidx"));
        assert_eq!(options.feature_count, 64);
        assert_eq!(
            options.feature_selection,
            Qwen35ProjectionFeatureSelection::ColumnNorm
        );
        assert_eq!(
            options.value_quantization,
            Qwen35ProjectionIndexValueQuantization::Q8
        );
        assert_eq!(options.chunk_rows, 128);
        assert_eq!(options.limit_rows, Some(8192));
    }

    #[test]
    fn qwen35_lm_index_options_parse_full_vocab() {
        let command = CliCommand::parse(
            [
                "qwen35-lm-index",
                "--model",
                "model.gguf",
                "--out",
                "index.fidx",
                "--features",
                "32",
                "--feature-selection",
                "spaced",
                "--index-quantization",
                "f32",
                "--chunk-rows",
                "64",
                "--full-vocab",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35LmIndex(options) = command else {
            panic!("expected qwen35-lm-index command");
        };

        assert_eq!(options.feature_count, 32);
        assert_eq!(
            options.feature_selection,
            Qwen35ProjectionFeatureSelection::Spaced
        );
        assert_eq!(
            options.value_quantization,
            Qwen35ProjectionIndexValueQuantization::F32
        );
        assert_eq!(options.chunk_rows, 64);
        assert_eq!(options.limit_rows, None);
    }

    #[test]
    fn qwen35_index_validate_options_parse_full_vocab() {
        let command = CliCommand::parse(
            [
                "qwen35-index-validate",
                "--model",
                "model.gguf",
                "--candidate-index",
                "target/index.fidx",
                "--tokens",
                "1,2",
                "--top",
                "4",
                "--index-candidates",
                "8",
                "--chunk-rows",
                "64",
                "--full-vocab",
                "--layer-prefix",
                "2",
                "--context-capacity",
                "8",
                "--threads",
                "4",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35IndexValidate(options) = command else {
            panic!("expected qwen35-index-validate command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(
            options.candidate_index_path,
            PathBuf::from("target/index.fidx")
        );
        assert_eq!(options.token_ids, Some(vec![1, 2]));
        assert_eq!(options.top, 4);
        assert_eq!(options.index_candidate_count, 8);
        assert_eq!(options.index_candidate_counts, None);
        assert_eq!(options.chunk_rows, 64);
        assert_eq!(options.limit_rows, None);
        assert_eq!(options.layer_prefix, 2);
        assert_eq!(options.context_capacity, Some(8));
        assert_eq!(options.thread_count, 4);
    }

    #[test]
    fn qwen35_index_validate_options_parse_candidate_sweep() {
        let command = CliCommand::parse(
            [
                "qwen35-index-validate",
                "--model",
                "model.gguf",
                "--candidate-index",
                "target/index.fidx",
                "--tokens",
                "1,2",
                "--index-candidates-list",
                "16,4,4,1",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35IndexValidate(options) = command else {
            panic!("expected qwen35-index-validate command");
        };

        assert_eq!(options.index_candidate_count, 8);
        assert_eq!(options.index_candidate_counts, Some(vec![1, 4, 16]));
        assert_eq!(options.resolved_index_candidate_counts(), vec![1, 4, 16]);
    }

    #[test]
    fn qwen35_index_validate_options_rejects_candidate_sweep_zero() {
        let error = CliCommand::parse(
            [
                "qwen35-index-validate",
                "--model",
                "model.gguf",
                "--candidate-index",
                "target/index.fidx",
                "--tokens",
                "1,2",
                "--index-candidates-list",
                "1,0,4",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--index-candidates-list",
                ..
            }
        ));
    }

    #[test]
    fn qwen35_index_sweep_options_parse_matrix() {
        let command = CliCommand::parse(
            [
                "qwen35-index-sweep",
                "--model",
                "model.gguf",
                "--candidate-index",
                "target/a.fidx",
                "--candidate-index",
                "target/b.fidx",
                "--prompt",
                "hello",
                "--tokens",
                "0,1",
                "--prompts-file",
                "prompts.txt",
                "--add-bos",
                "--top",
                "4",
                "--index-candidates-list",
                "32,8,8",
                "--chunk-rows",
                "64",
                "--full-vocab",
                "--layer-prefix",
                "1",
                "--context-capacity",
                "8",
                "--threads",
                "4",
                "--out",
                "target/sweep.csv",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35IndexSweep(options) = command else {
            panic!("expected qwen35-index-sweep command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(
            options.candidate_index_paths,
            vec![
                PathBuf::from("target/a.fidx"),
                PathBuf::from("target/b.fidx")
            ]
        );
        assert_eq!(options.prompts, vec!["hello".to_owned()]);
        assert_eq!(options.token_id_sets, vec![vec![0, 1]]);
        assert_eq!(
            options.prompt_file_paths,
            vec![PathBuf::from("prompts.txt")]
        );
        assert!(options.add_bos);
        assert_eq!(options.top, 4);
        assert_eq!(options.index_candidate_counts, vec![8, 32]);
        assert_eq!(options.chunk_rows, 64);
        assert_eq!(options.limit_rows, None);
        assert_eq!(options.layer_prefix, 1);
        assert_eq!(options.context_capacity, Some(8));
        assert_eq!(options.thread_count, 4);
        assert_eq!(options.output_path, Some(PathBuf::from("target/sweep.csv")));
    }

    #[test]
    fn qwen35_index_sweep_options_rejects_missing_inputs() {
        let error = CliCommand::parse(
            [
                "qwen35-index-sweep",
                "--model",
                "model.gguf",
                "--candidate-index",
                "target/a.fidx",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(error, CliError::MissingTokens));
    }

    #[test]
    fn qwen35_index_sweep_options_rejects_zero_candidate_count() {
        let error = CliCommand::parse(
            [
                "qwen35-index-sweep",
                "--model",
                "model.gguf",
                "--candidate-index",
                "target/a.fidx",
                "--tokens",
                "0",
                "--index-candidates",
                "0",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--index-candidates",
                ..
            }
        ));
    }

    #[test]
    fn qwen35_index_select_options_parse_filters() {
        let command = CliCommand::parse(
            [
                "qwen35-index-select",
                "--sweep",
                "target/sweep.csv",
                "--min-top1-rate",
                "0.9",
                "--max-index-bytes",
                "2048",
                "--max-verify-bytes",
                "4096",
                "--show",
                "3",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35IndexSelect(options) = command else {
            panic!("expected qwen35-index-select command");
        };

        assert_eq!(options.sweep_path, PathBuf::from("target/sweep.csv"));
        assert_eq!(options.min_top1_rate, 0.9);
        assert_eq!(options.max_index_bytes, Some(2048));
        assert_eq!(options.max_verify_bytes, Some(4096));
        assert_eq!(options.show_count, 3);
    }

    #[test]
    fn parse_csv_records_handles_quoted_fields() {
        let records = parse_csv_records("a,b\n\"x,y\",\"q\"\"r\"\n", "--sweep").unwrap();

        assert_eq!(
            records,
            vec![
                vec!["a".to_owned(), "b".to_owned()],
                vec!["x,y".to_owned(), "q\"r".to_owned()]
            ]
        );
    }

    #[test]
    fn qwen35_index_select_summarizes_profiles_by_cost_after_quality_filter() {
        let records = parse_qwen35_index_sweep_csv(
            "\
input_index,candidate_index_path,candidate_index_rows,candidate_index_features,candidate_index_quantization,candidate_index_resident_bytes,index_candidates,effective_candidates,exact_lm_head_read_bytes,estimated_verified_lm_head_read_bytes,recovered_top1,recovered_exact_top_count
0,a.fidx,100,1,q8,10,1,1,1000,10,true,1
1,a.fidx,100,1,q8,10,1,1,1000,10,false,0
0,a.fidx,100,1,q8,10,4,4,1000,40,true,2
1,a.fidx,100,1,q8,10,4,4,1000,40,true,2
0,b.fidx,100,8,q8,100,1,1,1000,1,true,1
1,b.fidx,100,8,q8,100,1,1,1000,1,true,1
",
            "--sweep",
        )
        .unwrap();
        let summaries = summarize_qwen35_index_sweep_records(&records).unwrap();
        let recommendation = summaries
            .iter()
            .filter(|summary| summary.top1_rate >= 1.0)
            .min_by(|left, right| compare_qwen35_index_profile_cost(left, right))
            .unwrap();

        assert_eq!(recommendation.key.candidate_index_path, "a.fidx");
        assert_eq!(recommendation.key.index_candidates, 4);
        assert_eq!(qwen35_index_profile_score_bytes(recommendation), 50);
        assert_eq!(recommendation.recovered_top1_inputs, 2);
        assert_eq!(recommendation.total_inputs, 2);
    }

    #[test]
    fn qwen35_forward_options_parse_safe_defaults() {
        let command = CliCommand::parse(
            [
                "qwen35-forward",
                "--model",
                "model.gguf",
                "--tokens",
                "1,2,3",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Forward(options) = command else {
            panic!("expected qwen35-forward command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(options.token_ids, Some(vec![1, 2, 3]));
        assert_eq!(options.prompt, None);
        assert_eq!(options.layer_prefix, 0);
        assert_eq!(options.limit_rows, Some(1024));
        assert_eq!(options.context_capacity, None);
        assert_eq!(options.thread_count, 1);
        assert!(options.expected_logits.is_empty());
        assert_eq!(options.expected_logits_file, None);
        assert_eq!(options.reference_tolerance, 1.0e-3);
        assert_eq!(options.write_logits_path, None);
    }

    #[test]
    fn qwen35_forward_options_parse_full_vocab_and_prefix() {
        let command = CliCommand::parse(
            [
                "qwen35-forward",
                "--model",
                "model.gguf",
                "--prompt",
                "hello",
                "--add-bos",
                "--top",
                "4",
                "--chunk-rows",
                "64",
                "--full-vocab",
                "--layer-prefix",
                "2",
                "--context-capacity",
                "8",
                "--threads",
                "3",
                "--expect-logit",
                "220=5.796144",
                "--expect-logit",
                "269=5.498411",
                "--expect-logits-file",
                "refs.csv",
                "--write-logits",
                "observed.csv",
                "--reference-tolerance",
                "0.01",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Forward(options) = command else {
            panic!("expected qwen35-forward command");
        };

        assert_eq!(options.token_ids, None);
        assert_eq!(options.prompt.as_deref(), Some("hello"));
        assert!(options.add_bos);
        assert_eq!(options.top, 4);
        assert_eq!(options.chunk_rows, 64);
        assert_eq!(options.limit_rows, None);
        assert_eq!(options.layer_prefix, 2);
        assert_eq!(options.context_capacity, Some(8));
        assert_eq!(options.thread_count, 3);
        assert_eq!(
            options.expected_logits,
            vec![
                ReferenceLogit {
                    token_id: 220,
                    logit: 5.796144
                },
                ReferenceLogit {
                    token_id: 269,
                    logit: 5.498411
                }
            ]
        );
        assert_eq!(
            options.expected_logits_file,
            Some(PathBuf::from("refs.csv"))
        );
        assert_eq!(options.reference_tolerance, 0.01);
        assert_eq!(
            options.write_logits_path,
            Some(PathBuf::from("observed.csv"))
        );
    }

    #[test]
    fn qwen35_forward_options_reject_limit_rows_and_full_vocab_together() {
        let error = CliCommand::parse(
            [
                "qwen35-forward",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--limit-rows",
                "128",
                "--full-vocab",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--limit-rows/--full-vocab",
                ..
            }
        ));
    }

    #[test]
    fn qwen35_generate_options_parse_safe_defaults() {
        let command = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--tokens",
                "1,2",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Generate(options) = command else {
            panic!("expected qwen35-generate command");
        };

        assert_eq!(options.model_path, PathBuf::from("model.gguf"));
        assert_eq!(options.token_ids, Some(vec![1, 2]));
        assert_eq!(options.prompt, None);
        assert_eq!(options.max_new_tokens, 1);
        assert_eq!(options.layer_prefix, 0);
        assert_eq!(options.limit_rows, Some(1024));
        assert_eq!(options.candidate_token_ids, None);
        assert_eq!(options.bootstrap_candidate_count, None);
        assert_eq!(options.candidate_index_path, None);
        assert_eq!(options.index_candidate_count, 512);
        assert_eq!(options.context_capacity, None);
        assert_eq!(options.thread_count, 1);
    }

    #[test]
    fn qwen35_generate_options_parse_full_vocab() {
        let command = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--prompt",
                "hello",
                "--add-bos",
                "--max-new-tokens",
                "2",
                "--chunk-rows",
                "64",
                "--full-vocab",
                "--layer-prefix",
                "1",
                "--context-capacity",
                "8",
                "--threads",
                "4",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Generate(options) = command else {
            panic!("expected qwen35-generate command");
        };

        assert_eq!(options.prompt.as_deref(), Some("hello"));
        assert!(options.add_bos);
        assert_eq!(options.max_new_tokens, 2);
        assert_eq!(options.chunk_rows, 64);
        assert_eq!(options.limit_rows, None);
        assert_eq!(options.bootstrap_candidate_count, None);
        assert_eq!(options.candidate_index_path, None);
        assert_eq!(options.layer_prefix, 1);
        assert_eq!(options.context_capacity, Some(8));
        assert_eq!(options.thread_count, 4);
    }

    #[test]
    fn qwen35_generate_options_parse_bootstrap_candidates() {
        let command = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--limit-rows",
                "4096",
                "--bootstrap-candidates",
                "32",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Generate(options) = command else {
            panic!("expected qwen35-generate command");
        };

        assert_eq!(options.limit_rows, Some(4096));
        assert_eq!(options.bootstrap_candidate_count, Some(32));
        assert_eq!(options.candidate_token_ids, None);
    }

    #[test]
    fn qwen35_generate_options_parse_candidate_index() {
        let command = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--candidate-index",
                "target/index.fidx",
                "--index-candidates",
                "48",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Generate(options) = command else {
            panic!("expected qwen35-generate command");
        };

        assert_eq!(options.limit_rows, None);
        assert_eq!(
            options.candidate_index_path,
            Some(PathBuf::from("target/index.fidx"))
        );
        assert_eq!(options.index_candidate_count, 48);
        assert_eq!(options.candidate_token_ids, None);
        assert_eq!(options.bootstrap_candidate_count, None);
    }

    #[test]
    fn qwen35_generate_options_parse_candidate_tokens() {
        let command = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--candidate-tokens",
                "12,220,269",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        let CliCommand::Qwen35Generate(options) = command else {
            panic!("expected qwen35-generate command");
        };

        assert_eq!(options.limit_rows, None);
        assert_eq!(options.candidate_token_ids, Some(vec![12, 220, 269]));
        assert_eq!(options.bootstrap_candidate_count, None);
        assert_eq!(options.candidate_index_path, None);
    }

    #[test]
    fn qwen35_generate_options_reject_multiple_vocab_modes() {
        let error = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--full-vocab",
                "--candidate-tokens",
                "12,220",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--limit-rows/--full-vocab/--candidate-tokens/--candidate-index",
                ..
            }
        ));
    }

    #[test]
    fn qwen35_generate_options_reject_candidate_tokens_and_bootstrap() {
        let error = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--candidate-tokens",
                "12,220",
                "--bootstrap-candidates",
                "8",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--candidate-tokens/--bootstrap-candidates/--candidate-index",
                ..
            }
        ));
    }

    #[test]
    fn qwen35_generate_options_reject_zero_max_new_tokens() {
        let error = CliCommand::parse(
            [
                "qwen35-generate",
                "--model",
                "model.gguf",
                "--tokens",
                "1",
                "--max-new-tokens",
                "0",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CliError::InvalidValue {
                flag: "--max-new-tokens",
                ..
            }
        ));
    }
}
