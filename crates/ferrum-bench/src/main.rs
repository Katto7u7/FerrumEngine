use ferrum_format::{FormatError, GgufFile, ModelDescriptor};
use ferrum_generation::{
    generate_sampled, generate_sampled_quantized_with_kv_cache_and_threads,
    generate_sampled_with_kv_cache_and_threads, SamplingConfig, SamplingRequest,
};
use ferrum_kernels_cuda::{
    matmul_f32_cuda, matmul_f32_cuda_or_cpu, matmul_q4_f32_cuda, matmul_q4_f32_cuda_or_cpu,
    matmul_q8_f32_cuda, matmul_q8_f32_cuda_or_cpu, CudaContext, CudaMatmulBackend, MatmulQ4F32Dims,
    MatmulQ8F32Dims,
};
use ferrum_model::{
    CausalLanguageModel, GgufExecutionSupport, LlamaConfig, LlamaGgufLoader, LlamaLayerWeights,
    LlamaModel, LlamaModelWeights, ModelError, ModelResult, QuantizedLlamaModel,
    QuantizedLlamaProfile, QuantizedTinyTransformer, TinyModelLoader, TinyTransformer,
    WeightQuantization,
};
use ferrum_quant::{Q4Tensor, Q8Tensor, DEFAULT_Q4_BLOCK_SIZE, DEFAULT_Q8_BLOCK_SIZE};
use ferrum_tensor::{Shape, SimdBackend, Tensor};
use ferrum_tokenizer::{GgufTokenizer, TinyTokenizer, TokenizerError};
use std::env;
use std::error::Error;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> BenchResult<()> {
    let mut args = env::args().skip(1).peekable();

    match args.peek().map(String::as_str) {
        Some("generation") => {
            args.next();
            run_generation_benchmark(GenerationBenchOptions::parse(args)?)
        }
        Some("profile-gguf") => {
            args.next();
            run_gguf_profile(ProfileGgufOptions::parse(args)?)
        }
        Some("--help") | Some("-h") => Err(BenchError::Usage),
        Some(other) if !other.starts_with("--") => Err(BenchError::Usage),
        _ => run_synthetic_benchmarks().map_err(BenchError::Synthetic),
    }
}

fn run_synthetic_benchmarks() -> Result<(), Box<dyn Error>> {
    let iterations = parse_iterations();
    let threads = parse_threads();
    let model = patterned_fixture_model();
    let prompt = [1, 2, 3];
    let decode_tokens = [4, 1, 2];

    let recompute = time_recompute(&model, &prompt, &decode_tokens, iterations)?;
    let cached = time_cached(&model, &prompt, &decode_tokens, iterations)?;
    let paged_cached = time_paged_cached(&model, &prompt, &decode_tokens, iterations)?;
    let cache = model.create_kv_cache();
    let mut paged_cache = model.create_paged_kv_cache(2)?;
    let _ = model.prefill_paged(&prompt, &mut paged_cache)?;

    println!("llama-kv-cache benchmark");
    println!("iterations: {iterations}");
    println!("prompt_tokens: {}", prompt.len());
    println!("decode_tokens: {}", decode_tokens.len());
    println!("recompute_ms: {:.3}", recompute.as_secs_f64() * 1000.0);
    println!("kv_cache_ms: {:.3}", cached.as_secs_f64() * 1000.0);
    println!("kv_cache_allocated_bytes: {}", cache.allocated_bytes());
    println!(
        "paged_kv_cache_ms: {:.3}",
        paged_cached.as_secs_f64() * 1000.0
    );
    println!(
        "paged_kv_cache_allocated_bytes: {}",
        paged_cache.allocated_bytes()
    );
    println!(
        "paged_kv_cache_active_blocks: {}",
        paged_cache.active_blocks()
    );

    let lhs = pattern_tensor([64, 64], 0.013, -0.2);
    let rhs = pattern_tensor([64, 64], -0.009, 0.1);
    let q8_lhs = Q8Tensor::quantize(&lhs, DEFAULT_Q8_BLOCK_SIZE)?;
    let q4_lhs = Q4Tensor::quantize(&lhs, DEFAULT_Q4_BLOCK_SIZE)?;

    let (f32_one_thread, f32_one_checksum) = time_f32_matmul(&lhs, &rhs, iterations, 1)?;
    let (f32_parallel, f32_parallel_checksum) = time_f32_matmul(&lhs, &rhs, iterations, threads)?;
    let (f32_simd, f32_simd_checksum, f32_simd_backend) =
        time_f32_simd_matmul(&lhs, &rhs, iterations)?;
    let (cuda_f32, cuda_f32_checksum, cuda_f32_backend) =
        time_cuda_f32_matmul(&lhs, &rhs, iterations)?;
    let (q8_one_thread, q8_one_checksum) = time_q8_matmul(&q8_lhs, &rhs, iterations, 1)?;
    let (q8_parallel, q8_parallel_checksum) = time_q8_matmul(&q8_lhs, &rhs, iterations, threads)?;
    let (cuda_q8, cuda_q8_checksum, cuda_q8_backend) =
        time_cuda_q8_matmul(&q8_lhs, &rhs, iterations)?;
    let (q4_one_thread, q4_one_checksum) = time_q4_matmul(&q4_lhs, &rhs, iterations, 1)?;
    let (q4_parallel, q4_parallel_checksum) = time_q4_matmul(&q4_lhs, &rhs, iterations, threads)?;
    let (cuda_q4, cuda_q4_checksum, cuda_q4_backend) =
        time_cuda_q4_matmul(&q4_lhs, &rhs, iterations)?;

    println!();
    println!("matmul benchmark");
    println!("matrix_shape: 64x64");
    println!("threads: {threads}");
    println!(
        "f32_1_thread_ms: {:.3} checksum: {:.6}",
        f32_one_thread.as_secs_f64() * 1000.0,
        f32_one_checksum
    );
    println!(
        "f32_parallel_ms: {:.3} checksum: {:.6}",
        f32_parallel.as_secs_f64() * 1000.0,
        f32_parallel_checksum
    );
    println!(
        "f32_simd_ms: {:.3} backend: {} checksum: {:.6}",
        f32_simd.as_secs_f64() * 1000.0,
        f32_simd_backend,
        f32_simd_checksum
    );
    println!(
        "cuda_f32_ms: {:.3} backend: {} checksum: {:.6}",
        cuda_f32.as_secs_f64() * 1000.0,
        cuda_f32_backend,
        cuda_f32_checksum
    );
    println!(
        "q8_1_thread_ms: {:.3} checksum: {:.6}",
        q8_one_thread.as_secs_f64() * 1000.0,
        q8_one_checksum
    );
    println!(
        "q8_parallel_ms: {:.3} checksum: {:.6}",
        q8_parallel.as_secs_f64() * 1000.0,
        q8_parallel_checksum
    );
    println!(
        "cuda_q8_f32_ms: {:.3} backend: {} checksum: {:.6}",
        cuda_q8.as_secs_f64() * 1000.0,
        cuda_q8_backend,
        cuda_q8_checksum
    );
    println!(
        "q4_1_thread_ms: {:.3} checksum: {:.6}",
        q4_one_thread.as_secs_f64() * 1000.0,
        q4_one_checksum
    );
    println!(
        "q4_parallel_ms: {:.3} checksum: {:.6}",
        q4_parallel.as_secs_f64() * 1000.0,
        q4_parallel_checksum
    );
    println!(
        "cuda_q4_f32_ms: {:.3} backend: {} checksum: {:.6}",
        cuda_q4.as_secs_f64() * 1000.0,
        cuda_q4_backend,
        cuda_q4_checksum
    );

    Ok(())
}

fn run_generation_benchmark(options: GenerationBenchOptions) -> BenchResult<()> {
    if is_gguf_model_path(&options.model_path) {
        run_gguf_generation_benchmark(&options)
    } else {
        run_tiny_generation_benchmark(&options)
    }
}

fn run_tiny_generation_benchmark(options: &GenerationBenchOptions) -> BenchResult<()> {
    let bundle = TinyModelLoader::load_path(&options.model_path)?;
    let prompt_tokens = bundle.tokenizer.encode(&options.prompt)?;
    let eos_token_ids = tiny_eos_token_ids(&bundle.tokenizer);
    let model_name = bundle.model.config().name.clone();

    emit_generation_header(options, "tiny", &model_name, prompt_tokens.len());

    for quantization in &options.quantizations {
        match quantization {
            BenchQuantization::F32 => {
                for thread_count in &options.thread_counts {
                    let model = TinyBenchModel::F32(&bundle.model, *thread_count);
                    let result = benchmark_tiny_model(
                        model,
                        &prompt_tokens,
                        &eos_token_ids,
                        options,
                        BenchQuantization::F32,
                        "tiny",
                        &model_name,
                    )?;
                    emit_generation_result(&result, options.csv);
                }
            }
            BenchQuantization::Q8 | BenchQuantization::Q4 => {
                let weight_quantization = quantization
                    .weight_quantization()
                    .expect("quantized mode has a weight quantization");
                let quantized = bundle.quantize(
                    weight_quantization,
                    weight_quantization.default_block_size(),
                )?;

                for thread_count in &options.thread_counts {
                    let model = TinyBenchModel::Quantized(&quantized.model, *thread_count);
                    let result = benchmark_tiny_model(
                        model,
                        &prompt_tokens,
                        &eos_token_ids,
                        options,
                        *quantization,
                        "tiny",
                        &model_name,
                    )?;
                    emit_generation_result(&result, options.csv);
                }
            }
        }
    }

    Ok(())
}

fn run_gguf_generation_benchmark(options: &GenerationBenchOptions) -> BenchResult<()> {
    let gguf = GgufFile::read_path(&options.model_path)?;
    ensure_gguf_runtime_support(&gguf)?;
    let tokenizer = GgufTokenizer::from_gguf(&gguf)?;
    let mut prompt_tokens = tokenizer.encode(&options.prompt)?;
    add_gguf_bos_if_requested(&mut prompt_tokens, &tokenizer, options.add_bos)?;
    let eos_token_ids = tokenizer.eos_token_id().into_iter().collect::<Vec<_>>();
    let model_name = model_name_from_path(&options.model_path);

    emit_generation_header(options, "gguf", &model_name, prompt_tokens.len());

    for quantization in &options.quantizations {
        match quantization {
            BenchQuantization::F32 => {
                let model = LlamaGgufLoader::load_path(&options.model_path)?;
                for thread_count in &options.thread_counts {
                    let result = benchmark_llama_model(
                        LlamaBenchModel::F32(&model, *thread_count),
                        &prompt_tokens,
                        &eos_token_ids,
                        options,
                        BenchQuantization::F32,
                        "gguf",
                        &model_name,
                    )?;
                    emit_generation_result(&result, options.csv);
                }
            }
            BenchQuantization::Q8 | BenchQuantization::Q4 => {
                let weight_quantization = quantization
                    .weight_quantization()
                    .expect("quantized mode has a weight quantization");
                let model = LlamaGgufLoader::load_quantized_path(
                    &options.model_path,
                    weight_quantization,
                    weight_quantization.default_block_size(),
                )?;

                for thread_count in &options.thread_counts {
                    let result = benchmark_llama_model(
                        LlamaBenchModel::Quantized(&model, *thread_count),
                        &prompt_tokens,
                        &eos_token_ids,
                        options,
                        *quantization,
                        "gguf",
                        &model_name,
                    )?;
                    emit_generation_result(&result, options.csv);
                }
            }
        }
    }

    Ok(())
}

fn run_gguf_profile(options: ProfileGgufOptions) -> BenchResult<()> {
    let read_start = Instant::now();
    let gguf = GgufFile::read_path(&options.model_path)?;
    ensure_gguf_runtime_support(&gguf)?;
    let read_elapsed = read_start.elapsed();
    let file_bytes = gguf.file_len as usize;
    let parse_elapsed = Duration::ZERO;

    let tokenizer_start = Instant::now();
    let tokenizer = GgufTokenizer::from_gguf(&gguf)?;
    let mut prompt_tokens = tokenizer.encode(&options.prompt)?;
    add_gguf_bos_if_requested(&mut prompt_tokens, &tokenizer, options.add_bos)?;
    let tokenizer_elapsed = tokenizer_start.elapsed();
    let decode_token_id = prompt_tokens
        .last()
        .copied()
        .ok_or(BenchError::MissingPrompt)?;
    let model_name = model_name_from_path(&options.model_path);

    emit_profile_header(&options, &model_name, prompt_tokens.len());

    for quantization in &options.quantizations {
        match quantization {
            BenchQuantization::F32 => {
                let load_start = Instant::now();
                let model = LlamaGgufLoader::load_path(&options.model_path)?;
                let load_elapsed = load_start.elapsed();

                for thread_count in &options.thread_counts {
                    let profile = profile_f32_llama_model(
                        &model,
                        &prompt_tokens,
                        decode_token_id,
                        *thread_count,
                        &options,
                    )?;
                    emit_profile_result(
                        &profile.with_load_timings(ProfileLoadTimings {
                            model_name: model_name.clone(),
                            quantization: BenchQuantization::F32,
                            file_bytes,
                            model_resident_bytes: model.resident_bytes(),
                            read_elapsed,
                            parse_elapsed,
                            tokenizer_elapsed,
                            load_elapsed,
                        }),
                        options.csv,
                    );
                }
            }
            BenchQuantization::Q8 | BenchQuantization::Q4 => {
                let weight_quantization = quantization
                    .weight_quantization()
                    .expect("quantized mode has a weight quantization");
                let load_start = Instant::now();
                let model = LlamaGgufLoader::load_quantized_path(
                    &options.model_path,
                    weight_quantization,
                    weight_quantization.default_block_size(),
                )?;
                let load_elapsed = load_start.elapsed();

                for thread_count in &options.thread_counts {
                    let profile = profile_quantized_llama_model(
                        &model,
                        &prompt_tokens,
                        decode_token_id,
                        *thread_count,
                        &options,
                    )?;
                    emit_profile_result(
                        &profile.with_load_timings(ProfileLoadTimings {
                            model_name: model_name.clone(),
                            quantization: *quantization,
                            file_bytes,
                            model_resident_bytes: model.resident_bytes(),
                            read_elapsed,
                            parse_elapsed,
                            tokenizer_elapsed,
                            load_elapsed,
                        }),
                        options.csv,
                    );
                }
            }
        }
    }

    Ok(())
}

fn ensure_gguf_runtime_support(gguf: &GgufFile) -> BenchResult<()> {
    let descriptor = ModelDescriptor::from_gguf(gguf)?;
    let support = GgufExecutionSupport::analyze(gguf, &descriptor);
    if support.runnable {
        Ok(())
    } else {
        Err(BenchError::UnsupportedGgufRuntime {
            architecture: support.architecture.to_string(),
            blockers: support.blockers,
        })
    }
}

fn profile_f32_llama_model(
    model: &LlamaModel,
    prompt_tokens: &[usize],
    decode_token_id: usize,
    thread_count: usize,
    options: &ProfileGgufOptions,
) -> BenchResult<ProfileRuntimeTimings> {
    for _ in 0..options.warmup {
        let mut cache = model.create_kv_cache();
        let _ = model.prefill_with_threads(prompt_tokens, &mut cache, thread_count)?;
        for _ in 0..options.decode_tokens {
            let _ = model.decode_with_threads(decode_token_id, &mut cache, thread_count)?;
        }
    }

    let mut cache_alloc_elapsed = Duration::ZERO;
    let mut prefill_elapsed = Duration::ZERO;
    let mut decode_elapsed = Duration::ZERO;
    let mut checksum = 0.0_f32;
    let mut cache_allocated_bytes = 0usize;
    let mut cache_used_bytes = 0usize;
    let mut final_seq_len = 0usize;

    for _ in 0..options.iterations {
        let cache_start = Instant::now();
        let mut cache = model.create_kv_cache();
        cache_alloc_elapsed += cache_start.elapsed();

        let prefill_start = Instant::now();
        let mut logits = model.prefill_with_threads(prompt_tokens, &mut cache, thread_count)?;
        prefill_elapsed += prefill_start.elapsed();
        checksum += logits_checksum(&logits);

        for _ in 0..options.decode_tokens {
            let decode_start = Instant::now();
            logits = model.decode_with_threads(decode_token_id, &mut cache, thread_count)?;
            decode_elapsed += decode_start.elapsed();
            checksum += logits_checksum(&logits);
        }

        cache_allocated_bytes = cache.allocated_bytes();
        cache_used_bytes = cache.used_bytes();
        final_seq_len = cache.seq_len();
    }

    Ok(ProfileRuntimeTimings {
        threads: thread_count,
        iterations: options.iterations,
        prompt_tokens: prompt_tokens.len(),
        decode_tokens: options.decode_tokens,
        cache_alloc_elapsed,
        prefill_elapsed,
        decode_elapsed,
        cache_allocated_bytes,
        cache_used_bytes,
        final_seq_len,
        checksum,
        internal_profile: None,
    })
}

fn profile_quantized_llama_model(
    model: &QuantizedLlamaModel,
    prompt_tokens: &[usize],
    decode_token_id: usize,
    thread_count: usize,
    options: &ProfileGgufOptions,
) -> BenchResult<ProfileRuntimeTimings> {
    for _ in 0..options.warmup {
        let mut cache = model.create_kv_cache();
        let _ = model.prefill_with_threads(prompt_tokens, &mut cache, thread_count)?;
        for _ in 0..options.decode_tokens {
            let _ = model.decode_with_threads(decode_token_id, &mut cache, thread_count)?;
        }
    }

    let mut cache_alloc_elapsed = Duration::ZERO;
    let mut prefill_elapsed = Duration::ZERO;
    let mut decode_elapsed = Duration::ZERO;
    let mut checksum = 0.0_f32;
    let mut cache_allocated_bytes = 0usize;
    let mut cache_used_bytes = 0usize;
    let mut final_seq_len = 0usize;
    let mut internal_profile = QuantizedLlamaProfile::default();

    for _ in 0..options.iterations {
        let cache_start = Instant::now();
        let mut cache = model.create_kv_cache();
        cache_alloc_elapsed += cache_start.elapsed();

        let prefill_start = Instant::now();
        let mut logits = model.prefill_profiled_with_threads(
            prompt_tokens,
            &mut cache,
            thread_count,
            &mut internal_profile,
        )?;
        prefill_elapsed += prefill_start.elapsed();
        checksum += logits_checksum(&logits);

        for _ in 0..options.decode_tokens {
            let decode_start = Instant::now();
            logits = model.decode_profiled_with_threads(
                decode_token_id,
                &mut cache,
                thread_count,
                &mut internal_profile,
            )?;
            decode_elapsed += decode_start.elapsed();
            checksum += logits_checksum(&logits);
        }

        cache_allocated_bytes = cache.allocated_bytes();
        cache_used_bytes = cache.used_bytes();
        final_seq_len = cache.seq_len();
    }

    Ok(ProfileRuntimeTimings {
        threads: thread_count,
        iterations: options.iterations,
        prompt_tokens: prompt_tokens.len(),
        decode_tokens: options.decode_tokens,
        cache_alloc_elapsed,
        prefill_elapsed,
        decode_elapsed,
        cache_allocated_bytes,
        cache_used_bytes,
        final_seq_len,
        checksum,
        internal_profile: Some(internal_profile),
    })
}

fn logits_checksum(logits: &[f32]) -> f32 {
    logits.iter().take(16).copied().sum()
}

fn benchmark_tiny_model(
    model: TinyBenchModel<'_>,
    prompt_tokens: &[usize],
    eos_token_ids: &[usize],
    options: &GenerationBenchOptions,
    quantization: BenchQuantization,
    model_kind: &'static str,
    model_name: &str,
) -> BenchResult<GenerationBenchResult> {
    for _ in 0..options.warmup {
        let _ = run_tiny_generation_once(model, prompt_tokens, eos_token_ids, options)?;
    }

    let start = Instant::now();
    let mut generated_tokens = 0;
    for _ in 0..options.iterations {
        generated_tokens += run_tiny_generation_once(model, prompt_tokens, eos_token_ids, options)?;
    }

    Ok(GenerationBenchResult {
        model_kind,
        model_name: model_name.to_owned(),
        quantization,
        threads: model.thread_count(),
        iterations: options.iterations,
        prompt_tokens: prompt_tokens.len(),
        generated_tokens,
        elapsed: start.elapsed(),
    })
}

fn run_tiny_generation_once(
    model: TinyBenchModel<'_>,
    prompt_tokens: &[usize],
    eos_token_ids: &[usize],
    options: &GenerationBenchOptions,
) -> BenchResult<usize> {
    let output = generate_sampled(
        &model,
        sampling_request(prompt_tokens, eos_token_ids, options.max_new_tokens),
    )?;

    Ok(output.generated_token_ids.len())
}

fn benchmark_llama_model(
    model: LlamaBenchModel<'_>,
    prompt_tokens: &[usize],
    eos_token_ids: &[usize],
    options: &GenerationBenchOptions,
    quantization: BenchQuantization,
    model_kind: &'static str,
    model_name: &str,
) -> BenchResult<GenerationBenchResult> {
    for _ in 0..options.warmup {
        let _ = run_llama_generation_once(model, prompt_tokens, eos_token_ids, options)?;
    }

    let start = Instant::now();
    let mut generated_tokens = 0;
    for _ in 0..options.iterations {
        generated_tokens +=
            run_llama_generation_once(model, prompt_tokens, eos_token_ids, options)?;
    }

    Ok(GenerationBenchResult {
        model_kind,
        model_name: model_name.to_owned(),
        quantization,
        threads: model.thread_count(),
        iterations: options.iterations,
        prompt_tokens: prompt_tokens.len(),
        generated_tokens,
        elapsed: start.elapsed(),
    })
}

fn run_llama_generation_once(
    model: LlamaBenchModel<'_>,
    prompt_tokens: &[usize],
    eos_token_ids: &[usize],
    options: &GenerationBenchOptions,
) -> BenchResult<usize> {
    let request = sampling_request(prompt_tokens, eos_token_ids, options.max_new_tokens);
    let output = match model {
        LlamaBenchModel::F32(model, thread_count) => {
            generate_sampled_with_kv_cache_and_threads(model, request, thread_count)?
        }
        LlamaBenchModel::Quantized(model, thread_count) => {
            generate_sampled_quantized_with_kv_cache_and_threads(model, request, thread_count)?
        }
    };

    Ok(output.generated_token_ids.len())
}

fn sampling_request(
    prompt_tokens: &[usize],
    eos_token_ids: &[usize],
    max_new_tokens: usize,
) -> SamplingRequest {
    SamplingRequest {
        prompt_tokens: prompt_tokens.to_vec(),
        max_new_tokens,
        eos_token_ids: eos_token_ids.to_vec(),
        stop_token_sequences: Vec::new(),
        sampling: SamplingConfig {
            temperature: 0.0,
            ..SamplingConfig::default()
        },
    }
}

fn tiny_eos_token_ids(tokenizer: &TinyTokenizer) -> Vec<usize> {
    tokenizer.token_id("<eos>").ok().into_iter().collect()
}

fn add_gguf_bos_if_requested(
    token_ids: &mut Vec<usize>,
    tokenizer: &GgufTokenizer,
    add_bos: bool,
) -> BenchResult<()> {
    if add_bos {
        let bos_token_id = tokenizer
            .bos_token_id()
            .ok_or_else(|| BenchError::InvalidValue {
                flag: "--add-bos",
                value: "true".to_owned(),
                message: "GGUF tokenizer has no tokenizer.ggml.bos_token_id".to_owned(),
            })?;
        token_ids.insert(0, bos_token_id);
    }

    Ok(())
}

fn emit_generation_header(
    options: &GenerationBenchOptions,
    model_kind: &'static str,
    model_name: &str,
    prompt_tokens: usize,
) {
    if options.csv {
        println!(
            "model_kind,model_name,quantization,threads,iterations,prompt_tokens,generated_tokens,elapsed_ms,tokens_per_second"
        );
        return;
    }

    println!("generation benchmark");
    println!("model_kind: {model_kind}");
    println!("model_name: {model_name}");
    println!("model_path: {}", options.model_path.display());
    println!("prompt_tokens: {prompt_tokens}");
    println!("max_new_tokens: {}", options.max_new_tokens);
    println!("iterations: {}", options.iterations);
    println!("warmup: {}", options.warmup);
    println!();
    println!(
        "{:<12} {:>7} {:>16} {:>12} {:>12}",
        "quantization", "threads", "generated_tokens", "elapsed_ms", "tokens/s"
    );
}

fn emit_generation_result(result: &GenerationBenchResult, csv: bool) {
    if csv {
        println!(
            "{},{},{},{},{},{},{},{:.3},{:.3}",
            result.model_kind,
            csv_field(&result.model_name),
            result.quantization,
            result.threads,
            result.iterations,
            result.prompt_tokens,
            result.generated_tokens,
            result.elapsed.as_secs_f64() * 1000.0,
            result.tokens_per_second()
        );
        return;
    }

    println!(
        "{:<12} {:>7} {:>16} {:>12.3} {:>12.3}",
        result.quantization,
        result.threads,
        result.generated_tokens,
        result.elapsed.as_secs_f64() * 1000.0,
        result.tokens_per_second()
    );
}

fn csv_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn model_name_from_path(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model")
        .to_owned()
}

fn is_gguf_model_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

#[derive(Debug, Clone)]
struct GenerationBenchOptions {
    model_path: PathBuf,
    prompt: String,
    max_new_tokens: usize,
    iterations: usize,
    warmup: usize,
    thread_counts: Vec<usize>,
    quantizations: Vec<BenchQuantization>,
    add_bos: bool,
    csv: bool,
}

impl GenerationBenchOptions {
    fn parse(args: impl Iterator<Item = String>) -> BenchResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            prompt: String::new(),
            max_new_tokens: 32,
            iterations: 5,
            warmup: 1,
            thread_counts: vec![1],
            quantizations: vec![
                BenchQuantization::F32,
                BenchQuantization::Q8,
                BenchQuantization::Q4,
            ],
            add_bos: false,
            csv: false,
        };

        while let Some(arg) = args.next() {
            let (flag, inline_value) = split_flag_value(&arg);
            match flag {
                "--model" => {
                    options.model_path =
                        PathBuf::from(take_flag_value(inline_value, &mut args, "--model")?)
                }
                "--prompt" => {
                    options.prompt = take_flag_value(inline_value, &mut args, "--prompt")?
                }
                "--max-new-tokens" => {
                    options.max_new_tokens =
                        parse_flag_value(inline_value, &mut args, "--max-new-tokens")?
                }
                "--iterations" => {
                    options.iterations = parse_flag_value(inline_value, &mut args, "--iterations")?
                }
                "--warmup" => {
                    options.warmup = parse_flag_value(inline_value, &mut args, "--warmup")?
                }
                "--threads" => {
                    options.thread_counts =
                        parse_threads_list(&take_flag_value(inline_value, &mut args, "--threads")?)?
                }
                "--quantizations" | "--quantization" => {
                    options.quantizations = parse_quantizations(&take_flag_value(
                        inline_value,
                        &mut args,
                        "--quantizations",
                    )?)?
                }
                "--add-bos" => options.add_bos = true,
                "--csv" => options.csv = true,
                "--help" | "-h" => return Err(BenchError::Usage),
                other => return Err(BenchError::UnknownArgument(other.to_owned())),
            }
        }

        options.validate()?;
        Ok(options)
    }

    fn validate(&self) -> BenchResult<()> {
        if self.model_path.as_os_str().is_empty() {
            return Err(BenchError::MissingModel);
        }

        if self.prompt.trim().is_empty() {
            return Err(BenchError::MissingPrompt);
        }

        if self.max_new_tokens == 0 {
            return Err(BenchError::InvalidValue {
                flag: "--max-new-tokens",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if self.iterations == 0 {
            return Err(BenchError::InvalidValue {
                flag: "--iterations",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if self.thread_counts.is_empty() {
            return Err(BenchError::InvalidValue {
                flag: "--threads",
                value: String::new(),
                message: "must contain at least one thread count".to_owned(),
            });
        }

        if self.quantizations.is_empty() {
            return Err(BenchError::InvalidValue {
                flag: "--quantizations",
                value: String::new(),
                message: "must contain at least one quantization".to_owned(),
            });
        }

        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ProfileGgufOptions {
    model_path: PathBuf,
    prompt: String,
    decode_tokens: usize,
    iterations: usize,
    warmup: usize,
    thread_counts: Vec<usize>,
    quantizations: Vec<BenchQuantization>,
    add_bos: bool,
    csv: bool,
}

impl ProfileGgufOptions {
    fn parse(args: impl Iterator<Item = String>) -> BenchResult<Self> {
        let mut args = args.peekable();
        let mut options = Self {
            model_path: PathBuf::new(),
            prompt: String::new(),
            decode_tokens: 1,
            iterations: 1,
            warmup: 0,
            thread_counts: vec![1],
            quantizations: vec![BenchQuantization::Q4],
            add_bos: false,
            csv: false,
        };

        while let Some(arg) = args.next() {
            let (flag, inline_value) = split_flag_value(&arg);
            match flag {
                "--model" => {
                    options.model_path =
                        PathBuf::from(take_flag_value(inline_value, &mut args, "--model")?)
                }
                "--prompt" => {
                    options.prompt = take_flag_value(inline_value, &mut args, "--prompt")?
                }
                "--decode-tokens" => {
                    options.decode_tokens =
                        parse_flag_value(inline_value, &mut args, "--decode-tokens")?
                }
                "--iterations" => {
                    options.iterations = parse_flag_value(inline_value, &mut args, "--iterations")?
                }
                "--warmup" => {
                    options.warmup = parse_flag_value(inline_value, &mut args, "--warmup")?
                }
                "--threads" => {
                    options.thread_counts =
                        parse_threads_list(&take_flag_value(inline_value, &mut args, "--threads")?)?
                }
                "--quantizations" | "--quantization" => {
                    options.quantizations = parse_quantizations(&take_flag_value(
                        inline_value,
                        &mut args,
                        "--quantizations",
                    )?)?
                }
                "--add-bos" => options.add_bos = true,
                "--csv" => options.csv = true,
                "--help" | "-h" => return Err(BenchError::Usage),
                other => return Err(BenchError::UnknownArgument(other.to_owned())),
            }
        }

        options.validate()?;
        Ok(options)
    }

    fn validate(&self) -> BenchResult<()> {
        if self.model_path.as_os_str().is_empty() {
            return Err(BenchError::MissingModel);
        }

        if self.prompt.trim().is_empty() {
            return Err(BenchError::MissingPrompt);
        }

        if self.decode_tokens == 0 {
            return Err(BenchError::InvalidValue {
                flag: "--decode-tokens",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if self.iterations == 0 {
            return Err(BenchError::InvalidValue {
                flag: "--iterations",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if self.thread_counts.is_empty() {
            return Err(BenchError::InvalidValue {
                flag: "--threads",
                value: String::new(),
                message: "must contain at least one thread count".to_owned(),
            });
        }

        if self.quantizations.is_empty() {
            return Err(BenchError::InvalidValue {
                flag: "--quantizations",
                value: String::new(),
                message: "must contain at least one quantization".to_owned(),
            });
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum TinyBenchModel<'a> {
    F32(&'a TinyTransformer, usize),
    Quantized(&'a QuantizedTinyTransformer, usize),
}

impl TinyBenchModel<'_> {
    fn thread_count(self) -> usize {
        match self {
            Self::F32(_, thread_count) | Self::Quantized(_, thread_count) => thread_count,
        }
    }
}

impl CausalLanguageModel for TinyBenchModel<'_> {
    fn vocab_size(&self) -> usize {
        match self {
            Self::F32(model, _) => model.vocab_size(),
            Self::Quantized(model, _) => model.vocab_size(),
        }
    }

    fn forward_logits(&self, token_ids: &[usize]) -> ModelResult<Vec<f32>> {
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

#[derive(Debug, Clone, Copy)]
enum LlamaBenchModel<'a> {
    F32(&'a LlamaModel, usize),
    Quantized(&'a QuantizedLlamaModel, usize),
}

impl LlamaBenchModel<'_> {
    fn thread_count(self) -> usize {
        match self {
            Self::F32(_, thread_count) | Self::Quantized(_, thread_count) => thread_count,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchQuantization {
    F32,
    Q8,
    Q4,
}

impl BenchQuantization {
    fn parse(value: &str, flag: &'static str) -> BenchResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "f32" | "float" | "none" => Ok(Self::F32),
            "q8" | "q8_0" => Ok(Self::Q8),
            "q4" | "q4_0" => Ok(Self::Q4),
            other => Err(BenchError::InvalidValue {
                flag,
                value: other.to_owned(),
                message: "expected f32, q8, q4, or all".to_owned(),
            }),
        }
    }

    fn weight_quantization(self) -> Option<WeightQuantization> {
        match self {
            Self::F32 => None,
            Self::Q8 => Some(WeightQuantization::Q8),
            Self::Q4 => Some(WeightQuantization::Q4),
        }
    }
}

impl fmt::Display for BenchQuantization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => f.write_str("f32"),
            Self::Q8 => f.write_str("q8"),
            Self::Q4 => f.write_str("q4"),
        }
    }
}

#[derive(Debug, Clone)]
struct GenerationBenchResult {
    model_kind: &'static str,
    model_name: String,
    quantization: BenchQuantization,
    threads: usize,
    iterations: usize,
    prompt_tokens: usize,
    generated_tokens: usize,
    elapsed: Duration,
}

impl GenerationBenchResult {
    fn tokens_per_second(&self) -> f64 {
        let seconds = self.elapsed.as_secs_f64();
        if seconds == 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / seconds
        }
    }
}

#[derive(Debug, Clone)]
struct ProfileLoadTimings {
    model_name: String,
    quantization: BenchQuantization,
    file_bytes: usize,
    model_resident_bytes: usize,
    read_elapsed: Duration,
    parse_elapsed: Duration,
    tokenizer_elapsed: Duration,
    load_elapsed: Duration,
}

#[derive(Debug, Clone)]
struct ProfileRuntimeTimings {
    threads: usize,
    iterations: usize,
    prompt_tokens: usize,
    decode_tokens: usize,
    cache_alloc_elapsed: Duration,
    prefill_elapsed: Duration,
    decode_elapsed: Duration,
    cache_allocated_bytes: usize,
    cache_used_bytes: usize,
    final_seq_len: usize,
    checksum: f32,
    internal_profile: Option<QuantizedLlamaProfile>,
}

impl ProfileRuntimeTimings {
    fn with_load_timings(self, load: ProfileLoadTimings) -> ProfileResult {
        ProfileResult {
            model_name: load.model_name,
            quantization: load.quantization,
            threads: self.threads,
            iterations: self.iterations,
            prompt_tokens: self.prompt_tokens,
            decode_tokens: self.decode_tokens,
            file_bytes: load.file_bytes,
            model_resident_bytes: load.model_resident_bytes,
            read_elapsed: load.read_elapsed,
            parse_elapsed: load.parse_elapsed,
            tokenizer_elapsed: load.tokenizer_elapsed,
            load_elapsed: load.load_elapsed,
            cache_alloc_elapsed: self.cache_alloc_elapsed,
            prefill_elapsed: self.prefill_elapsed,
            decode_elapsed: self.decode_elapsed,
            cache_allocated_bytes: self.cache_allocated_bytes,
            cache_used_bytes: self.cache_used_bytes,
            final_seq_len: self.final_seq_len,
            checksum: self.checksum,
            internal_profile: self.internal_profile,
        }
    }
}

#[derive(Debug, Clone)]
struct ProfileResult {
    model_name: String,
    quantization: BenchQuantization,
    threads: usize,
    iterations: usize,
    prompt_tokens: usize,
    decode_tokens: usize,
    file_bytes: usize,
    model_resident_bytes: usize,
    read_elapsed: Duration,
    parse_elapsed: Duration,
    tokenizer_elapsed: Duration,
    load_elapsed: Duration,
    cache_alloc_elapsed: Duration,
    prefill_elapsed: Duration,
    decode_elapsed: Duration,
    cache_allocated_bytes: usize,
    cache_used_bytes: usize,
    final_seq_len: usize,
    checksum: f32,
    internal_profile: Option<QuantizedLlamaProfile>,
}

impl ProfileResult {
    fn cache_alloc_ms_per_iter(&self) -> f64 {
        duration_ms(self.cache_alloc_elapsed) / self.iterations as f64
    }

    fn prefill_ms_per_iter(&self) -> f64 {
        duration_ms(self.prefill_elapsed) / self.iterations as f64
    }

    fn decode_ms_per_token(&self) -> f64 {
        let total_decode_tokens = self.iterations * self.decode_tokens;
        duration_ms(self.decode_elapsed) / total_decode_tokens as f64
    }

    fn internal_ms_per_iter(&self, value: impl FnOnce(&QuantizedLlamaProfile) -> Duration) -> f64 {
        self.internal_profile
            .as_ref()
            .map(|profile| duration_ms(value(profile)) / self.iterations as f64)
            .unwrap_or(0.0)
    }
}

fn emit_profile_header(options: &ProfileGgufOptions, model_name: &str, prompt_tokens: usize) {
    if options.csv {
        println!(
            "model_name,quantization,threads,iterations,prompt_tokens,decode_tokens,file_bytes,model_resident_bytes,file_read_ms,gguf_parse_ms,tokenizer_ms,model_load_ms,cache_alloc_ms,prefill_ms,decode_ms_per_token,kv_cache_allocated_bytes,kv_cache_used_bytes,final_seq_len,checksum,profile_tokens,profile_layer_calls,profile_total_ms,embed_ms,attention_norm_ms,qkv_matmul_ms,rope_ms,kv_cache_write_ms,attention_scores_ms,attention_softmax_ms,attention_values_ms,attention_output_ms,attention_residual_ms,mlp_norm_ms,mlp_gate_up_ms,mlp_activation_ms,mlp_down_ms,mlp_residual_ms,output_norm_ms,lm_head_ms"
        );
        return;
    }

    println!("gguf profile");
    println!("model_name: {model_name}");
    println!("model_path: {}", options.model_path.display());
    println!("prompt_tokens: {prompt_tokens}");
    println!("decode_tokens: {}", options.decode_tokens);
    println!("iterations: {}", options.iterations);
    println!("warmup: {}", options.warmup);
    println!();
    println!(
        "{:<12} {:>7} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>14}",
        "quantization",
        "threads",
        "model_mb",
        "load_ms",
        "cache_ms",
        "prefill_ms",
        "decode_ms/tok",
        "kv_mb",
        "checksum"
    );
}

fn emit_profile_result(result: &ProfileResult, csv: bool) {
    if csv {
        let profile_tokens = result
            .internal_profile
            .as_ref()
            .map(|profile| profile.token_count)
            .unwrap_or(0);
        let profile_layer_calls = result
            .internal_profile
            .as_ref()
            .map(|profile| profile.layer_calls)
            .unwrap_or(0);
        println!(
            "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{:.6},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
            csv_field(&result.model_name),
            result.quantization,
            result.threads,
            result.iterations,
            result.prompt_tokens,
            result.decode_tokens,
            result.file_bytes,
            result.model_resident_bytes,
            duration_ms(result.read_elapsed),
            duration_ms(result.parse_elapsed),
            duration_ms(result.tokenizer_elapsed),
            duration_ms(result.load_elapsed),
            result.cache_alloc_ms_per_iter(),
            result.prefill_ms_per_iter(),
            result.decode_ms_per_token(),
            result.cache_allocated_bytes,
            result.cache_used_bytes,
            result.final_seq_len,
            result.checksum,
            profile_tokens,
            profile_layer_calls,
            result.internal_ms_per_iter(QuantizedLlamaProfile::total_measured),
            result.internal_ms_per_iter(|profile| profile.embed),
            result.internal_ms_per_iter(|profile| profile.attention_norm),
            result.internal_ms_per_iter(|profile| profile.qkv_matmul),
            result.internal_ms_per_iter(|profile| profile.rope),
            result.internal_ms_per_iter(|profile| profile.kv_cache_write),
            result.internal_ms_per_iter(|profile| profile.attention_scores),
            result.internal_ms_per_iter(|profile| profile.attention_softmax),
            result.internal_ms_per_iter(|profile| profile.attention_values),
            result.internal_ms_per_iter(|profile| profile.attention_output),
            result.internal_ms_per_iter(|profile| profile.attention_residual),
            result.internal_ms_per_iter(|profile| profile.mlp_norm),
            result.internal_ms_per_iter(|profile| profile.mlp_gate_up),
            result.internal_ms_per_iter(|profile| profile.mlp_activation),
            result.internal_ms_per_iter(|profile| profile.mlp_down),
            result.internal_ms_per_iter(|profile| profile.mlp_residual),
            result.internal_ms_per_iter(|profile| profile.output_norm),
            result.internal_ms_per_iter(|profile| profile.lm_head)
        );
        return;
    }

    println!(
        "{:<12} {:>7} {:>12.3} {:>12.3} {:>12.3} {:>12.3} {:>12.3} {:>12.3} {:>14.6}",
        result.quantization,
        result.threads,
        result.model_resident_bytes as f64 / (1024.0 * 1024.0),
        duration_ms(result.load_elapsed),
        result.cache_alloc_ms_per_iter(),
        result.prefill_ms_per_iter(),
        result.decode_ms_per_token(),
        result.cache_allocated_bytes as f64 / (1024.0 * 1024.0),
        result.checksum
    );
}

fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn split_flag_value(argument: &str) -> (&str, Option<&str>) {
    argument
        .split_once('=')
        .map_or((argument, None), |(flag, value)| (flag, Some(value)))
}

fn take_flag_value(
    inline_value: Option<&str>,
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    flag: &'static str,
) -> BenchResult<String> {
    match inline_value {
        Some(value) => Ok(value.to_owned()),
        None => args.next().ok_or(BenchError::MissingValue(flag)),
    }
}

fn parse_flag_value<T>(
    inline_value: Option<&str>,
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    flag: &'static str,
) -> BenchResult<T>
where
    T: std::str::FromStr,
    T::Err: fmt::Display,
{
    let value = take_flag_value(inline_value, args, flag)?;
    value
        .parse::<T>()
        .map_err(|error| BenchError::InvalidValue {
            flag,
            value,
            message: error.to_string(),
        })
}

fn parse_threads_list(value: &str) -> BenchResult<Vec<usize>> {
    parse_nonzero_usize_list(value, "--threads")
}

fn parse_nonzero_usize_list(value: &str, flag: &'static str) -> BenchResult<Vec<usize>> {
    let mut values = Vec::new();

    for part in value.split(',').map(str::trim) {
        if part.is_empty() {
            return Err(BenchError::InvalidValue {
                flag,
                value: value.to_owned(),
                message: "empty list item".to_owned(),
            });
        }

        let parsed = part
            .parse::<usize>()
            .map_err(|error| BenchError::InvalidValue {
                flag,
                value: value.to_owned(),
                message: error.to_string(),
            })?;

        if parsed == 0 {
            return Err(BenchError::InvalidValue {
                flag,
                value: value.to_owned(),
                message: "all values must be greater than zero".to_owned(),
            });
        }

        if !values.contains(&parsed) {
            values.push(parsed);
        }
    }

    Ok(values)
}

fn parse_quantizations(value: &str) -> BenchResult<Vec<BenchQuantization>> {
    if value.trim().eq_ignore_ascii_case("all") {
        return Ok(vec![
            BenchQuantization::F32,
            BenchQuantization::Q8,
            BenchQuantization::Q4,
        ]);
    }

    let mut quantizations = Vec::new();
    for part in value.split(',').map(str::trim) {
        if part.is_empty() {
            return Err(BenchError::InvalidValue {
                flag: "--quantizations",
                value: value.to_owned(),
                message: "empty list item".to_owned(),
            });
        }

        let quantization = BenchQuantization::parse(part, "--quantizations")?;
        if !quantizations.contains(&quantization) {
            quantizations.push(quantization);
        }
    }

    Ok(quantizations)
}

type BenchResult<T> = Result<T, BenchError>;

#[derive(Debug)]
enum BenchError {
    Usage,
    MissingModel,
    MissingPrompt,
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
    Tokenizer(TokenizerError),
    Synthetic(Box<dyn Error>),
    UnsupportedGgufRuntime {
        architecture: String,
        blockers: Vec<String>,
    },
}

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage => f.write_str(
                "usage: ferrum-bench [--iterations=N] [--threads=N] | ferrum-bench generation --model PATH --prompt TEXT [--max-new-tokens N] [--iterations N] [--warmup N] [--threads 1,2,4] [--quantizations f32,q8,q4|all] [--add-bos] [--csv] | ferrum-bench profile-gguf --model PATH --prompt TEXT [--decode-tokens N] [--iterations N] [--warmup N] [--threads 1,2,4] [--quantizations f32,q8,q4|all] [--add-bos] [--csv]",
            ),
            Self::MissingModel => f.write_str("--model is required"),
            Self::MissingPrompt => f.write_str("--prompt is required"),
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
            Self::Tokenizer(error) => write!(f, "tokenizer error: {error}"),
            Self::Synthetic(error) => write!(f, "synthetic benchmark error: {error}"),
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

impl Error for BenchError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Format(error) => Some(error),
            Self::Model(error) => Some(error),
            Self::Generation(error) => Some(error),
            Self::Tokenizer(error) => Some(error),
            Self::Synthetic(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<io::Error> for BenchError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<FormatError> for BenchError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl From<ModelError> for BenchError {
    fn from(value: ModelError) -> Self {
        Self::Model(value)
    }
}

impl From<ferrum_generation::GenerationError> for BenchError {
    fn from(value: ferrum_generation::GenerationError) -> Self {
        Self::Generation(value)
    }
}

impl From<TokenizerError> for BenchError {
    fn from(value: TokenizerError) -> Self {
        Self::Tokenizer(value)
    }
}

fn parse_iterations() -> usize {
    env::args()
        .skip(1)
        .find_map(|arg| {
            arg.strip_prefix("--iterations=")
                .and_then(|value| value.parse::<usize>().ok())
        })
        .filter(|value| *value > 0)
        .unwrap_or(100)
}

fn parse_threads() -> usize {
    env::args()
        .skip(1)
        .find_map(|arg| {
            arg.strip_prefix("--threads=")
                .and_then(|value| value.parse::<usize>().ok())
        })
        .filter(|value| *value > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|threads| threads.get())
                .unwrap_or(2)
                .max(2)
        })
}

fn time_recompute(
    model: &LlamaModel,
    prompt: &[usize],
    decode_tokens: &[usize],
    iterations: usize,
) -> ModelResult<Duration> {
    let start = Instant::now();

    for _ in 0..iterations {
        let mut tokens = prompt.to_vec();
        let _ = model.forward_logits(&tokens)?;
        for token_id in decode_tokens {
            tokens.push(*token_id);
            let _ = model.forward_logits(&tokens)?;
        }
    }

    Ok(start.elapsed())
}

fn time_cached(
    model: &LlamaModel,
    prompt: &[usize],
    decode_tokens: &[usize],
    iterations: usize,
) -> ModelResult<Duration> {
    let start = Instant::now();

    for _ in 0..iterations {
        let mut cache = model.create_kv_cache();
        let _ = model.prefill(prompt, &mut cache)?;
        for token_id in decode_tokens {
            let _ = model.decode(*token_id, &mut cache)?;
        }
    }

    Ok(start.elapsed())
}

fn time_paged_cached(
    model: &LlamaModel,
    prompt: &[usize],
    decode_tokens: &[usize],
    iterations: usize,
) -> ModelResult<Duration> {
    let start = Instant::now();

    for _ in 0..iterations {
        let mut cache = model.create_paged_kv_cache(2)?;
        let _ = model.prefill_paged(prompt, &mut cache)?;
        for token_id in decode_tokens {
            let _ = model.decode_paged(*token_id, &mut cache)?;
        }
    }

    Ok(start.elapsed())
}

fn time_f32_matmul(
    lhs: &Tensor,
    rhs: &Tensor,
    iterations: usize,
    threads: usize,
) -> Result<(Duration, f32), Box<dyn Error>> {
    let start = Instant::now();
    let mut checksum = 0.0;

    for _ in 0..iterations {
        let out = if threads == 1 {
            lhs.matmul(rhs)?
        } else {
            lhs.matmul_parallel(rhs, threads)?
        };
        checksum += out.as_slice()[0];
    }

    Ok((start.elapsed(), checksum))
}

fn time_f32_simd_matmul(
    lhs: &Tensor,
    rhs: &Tensor,
    iterations: usize,
) -> Result<(Duration, f32, SimdBackend), Box<dyn Error>> {
    let start = Instant::now();
    let mut checksum = 0.0;
    let mut backend = SimdBackend::Scalar;

    for _ in 0..iterations {
        let (out, used_backend) = lhs.matmul_simd(rhs)?;
        backend = used_backend;
        checksum += out.as_slice()[0];
    }

    Ok((start.elapsed(), checksum, backend))
}

fn time_cuda_f32_matmul(
    lhs: &Tensor,
    rhs: &Tensor,
    iterations: usize,
) -> Result<(Duration, f32, CudaMatmulBackend), Box<dyn Error>> {
    let rows = lhs.shape().dims()[0];
    let inner = lhs.shape().dims()[1];
    let cols = rhs.shape().dims()[1];
    let mut checksum = 0.0;
    if let Ok(context) = CudaContext::new(0) {
        let mut warmup = vec![0.0; rows * cols];
        if matmul_f32_cuda(
            &context,
            lhs.as_slice(),
            rhs.as_slice(),
            &mut warmup,
            rows,
            inner,
            cols,
        )
        .is_ok()
        {
            let start = Instant::now();
            for _ in 0..iterations {
                let mut out = vec![0.0; rows * cols];
                let backend = matmul_f32_cuda(
                    &context,
                    lhs.as_slice(),
                    rhs.as_slice(),
                    &mut out,
                    rows,
                    inner,
                    cols,
                )?;
                checksum += out[0];
                debug_assert_eq!(backend, CudaMatmulBackend::Cuda);
            }

            return Ok((start.elapsed(), checksum, CudaMatmulBackend::Cuda));
        }
    }

    let mut backend = CudaMatmulBackend::CpuFallback {
        reason: "not run".to_owned(),
    };
    let start = Instant::now();

    for _ in 0..iterations {
        let mut out = vec![0.0; rows * cols];
        backend =
            matmul_f32_cuda_or_cpu(lhs.as_slice(), rhs.as_slice(), &mut out, rows, inner, cols)?;
        checksum += out[0];
    }

    Ok((start.elapsed(), checksum, backend))
}

fn time_q8_matmul(
    lhs: &Q8Tensor,
    rhs: &Tensor,
    iterations: usize,
    threads: usize,
) -> Result<(Duration, f32), Box<dyn Error>> {
    let start = Instant::now();
    let mut checksum = 0.0;

    for _ in 0..iterations {
        let out = if threads == 1 {
            lhs.matmul_f32_rhs(rhs)?
        } else {
            lhs.matmul_f32_rhs_parallel(rhs, threads)?
        };
        checksum += out.as_slice()[0];
    }

    Ok((start.elapsed(), checksum))
}

fn time_cuda_q8_matmul(
    lhs: &Q8Tensor,
    rhs: &Tensor,
    iterations: usize,
) -> Result<(Duration, f32, CudaMatmulBackend), Box<dyn Error>> {
    let rows = lhs.shape().dims()[0];
    let inner = lhs.shape().dims()[1];
    let cols = rhs.shape().dims()[1];
    let dims = MatmulQ8F32Dims {
        rows,
        inner,
        cols,
        block_size: lhs.block_size(),
    };
    let mut checksum = 0.0;

    if let Ok(context) = CudaContext::new(0) {
        let mut warmup = vec![0.0; rows * cols];
        if matmul_q8_f32_cuda(
            &context,
            lhs.values(),
            lhs.scales(),
            rhs.as_slice(),
            &mut warmup,
            dims,
        )
        .is_ok()
        {
            let start = Instant::now();
            for _ in 0..iterations {
                let mut out = vec![0.0; rows * cols];
                let backend = matmul_q8_f32_cuda(
                    &context,
                    lhs.values(),
                    lhs.scales(),
                    rhs.as_slice(),
                    &mut out,
                    dims,
                )?;
                checksum += out[0];
                debug_assert_eq!(backend, CudaMatmulBackend::Cuda);
            }

            return Ok((start.elapsed(), checksum, CudaMatmulBackend::Cuda));
        }
    }

    let mut backend = CudaMatmulBackend::CpuFallback {
        reason: "not run".to_owned(),
    };
    let start = Instant::now();

    for _ in 0..iterations {
        let mut out = vec![0.0; rows * cols];
        backend =
            matmul_q8_f32_cuda_or_cpu(lhs.values(), lhs.scales(), rhs.as_slice(), &mut out, dims)?;
        checksum += out[0];
    }

    Ok((start.elapsed(), checksum, backend))
}

fn time_q4_matmul(
    lhs: &Q4Tensor,
    rhs: &Tensor,
    iterations: usize,
    threads: usize,
) -> Result<(Duration, f32), Box<dyn Error>> {
    let start = Instant::now();
    let mut checksum = 0.0;

    for _ in 0..iterations {
        let out = if threads == 1 {
            lhs.matmul_f32_rhs(rhs)?
        } else {
            lhs.matmul_f32_rhs_parallel(rhs, threads)?
        };
        checksum += out.as_slice()[0];
    }

    Ok((start.elapsed(), checksum))
}

fn time_cuda_q4_matmul(
    lhs: &Q4Tensor,
    rhs: &Tensor,
    iterations: usize,
) -> Result<(Duration, f32, CudaMatmulBackend), Box<dyn Error>> {
    let rows = lhs.shape().dims()[0];
    let inner = lhs.shape().dims()[1];
    let cols = rhs.shape().dims()[1];
    let dims = MatmulQ4F32Dims {
        rows,
        inner,
        cols,
        block_size: lhs.block_size(),
    };
    let mut checksum = 0.0;

    if let Ok(context) = CudaContext::new(0) {
        let mut warmup = vec![0.0; rows * cols];
        if matmul_q4_f32_cuda(
            &context,
            lhs.packed_values(),
            lhs.scales(),
            rhs.as_slice(),
            &mut warmup,
            dims,
        )
        .is_ok()
        {
            let start = Instant::now();
            for _ in 0..iterations {
                let mut out = vec![0.0; rows * cols];
                let backend = matmul_q4_f32_cuda(
                    &context,
                    lhs.packed_values(),
                    lhs.scales(),
                    rhs.as_slice(),
                    &mut out,
                    dims,
                )?;
                checksum += out[0];
                debug_assert_eq!(backend, CudaMatmulBackend::Cuda);
            }

            return Ok((start.elapsed(), checksum, CudaMatmulBackend::Cuda));
        }
    }

    let mut backend = CudaMatmulBackend::CpuFallback {
        reason: "not run".to_owned(),
    };
    let start = Instant::now();

    for _ in 0..iterations {
        let mut out = vec![0.0; rows * cols];
        backend = matmul_q4_f32_cuda_or_cpu(
            lhs.packed_values(),
            lhs.scales(),
            rhs.as_slice(),
            &mut out,
            dims,
        )?;
        checksum += out[0];
    }

    Ok((start.elapsed(), checksum, backend))
}

fn patterned_fixture_model() -> LlamaModel {
    let config = LlamaConfig {
        name: "llama-bench-fixture".to_owned(),
        context_length: 8,
        vocab_size: 5,
        hidden_size: 4,
        intermediate_size: 6,
        num_layers: 2,
        num_attention_heads: 2,
        num_kv_heads: 1,
        rope_theta: 10_000.0,
        rms_norm_epsilon: 1.0e-5,
    };

    let weights = LlamaModelWeights {
        token_embedding: pattern_tensor([5, 4], 0.15, 0.03),
        layers: vec![patterned_layer(0.01, 0.9), patterned_layer(0.02, 1.1)],
        output_norm_weight: tensor([4], vec![1.0, 0.95, 1.05, 0.9]),
        lm_head: pattern_tensor([4, 5], 0.08, -0.02),
    };

    LlamaModel::new(config, weights).expect("fixture model must be valid")
}

fn patterned_layer(scale: f32, offset: f32) -> LlamaLayerWeights {
    LlamaLayerWeights {
        attention_norm_weight: tensor([4], vec![offset, 1.0, 1.0 + scale, 0.95]),
        w_q: pattern_tensor([4, 4], scale, 0.01),
        w_k: pattern_tensor([4, 2], scale * 1.3, -0.02),
        w_v: pattern_tensor([4, 2], scale * 0.9, 0.03),
        w_o: pattern_tensor([4, 4], scale * 0.7, -0.01),
        mlp_norm_weight: tensor([4], vec![1.0, offset, 0.9, 1.1]),
        w_gate: pattern_tensor([4, 6], scale * 1.1, 0.02),
        w_up: pattern_tensor([4, 6], scale * 0.8, -0.01),
        w_down: pattern_tensor([6, 4], scale * 0.6, 0.01),
    }
}

fn pattern_tensor<const N: usize>(shape: [usize; N], scale: f32, offset: f32) -> Tensor {
    let len = shape.iter().product();
    let data = (0..len)
        .map(|index| {
            let centered = (index % 7) as f32 - 3.0;
            offset + centered * scale
        })
        .collect();

    tensor(shape, data)
}

fn tensor<const N: usize>(shape: [usize; N], data: Vec<f32>) -> Tensor {
    Tensor::from_vec(Shape::new(shape).expect("valid fixture shape"), data)
        .expect("valid fixture tensor")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_generation_options_with_lists() {
        let options = GenerationBenchOptions::parse(
            [
                "--model",
                "tests/fixtures/tiny_v1.ferrum",
                "--prompt",
                "hello",
                "--threads",
                "1, 2,2",
                "--quantizations",
                "f32,q8,Q4",
                "--iterations",
                "3",
                "--warmup=0",
                "--max-new-tokens",
                "4",
                "--csv",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        assert_eq!(options.thread_counts, vec![1, 2]);
        assert_eq!(
            options.quantizations,
            vec![
                BenchQuantization::F32,
                BenchQuantization::Q8,
                BenchQuantization::Q4
            ]
        );
        assert_eq!(options.iterations, 3);
        assert_eq!(options.warmup, 0);
        assert_eq!(options.max_new_tokens, 4);
        assert!(options.csv);
    }

    #[test]
    fn parse_threads_list_rejects_zero() {
        let error = parse_threads_list("1,0,2").unwrap_err();

        assert!(matches!(
            error,
            BenchError::InvalidValue {
                flag: "--threads",
                ..
            }
        ));
    }

    #[test]
    fn parse_quantizations_supports_all() {
        let quantizations = parse_quantizations("all").unwrap();

        assert_eq!(
            quantizations,
            vec![
                BenchQuantization::F32,
                BenchQuantization::Q8,
                BenchQuantization::Q4
            ]
        );
    }

    #[test]
    fn generation_options_require_prompt() {
        let error = GenerationBenchOptions::parse(
            ["--model", "model.ferrum"].into_iter().map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(error, BenchError::MissingPrompt));
    }
}
