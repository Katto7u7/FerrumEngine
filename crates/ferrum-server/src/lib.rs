use axum::{
    extract::{DefaultBodyLimit, State},
    http::{header, HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use ferrum_generation::{
    generate_sampled, FinishReason, GenerationError, SamplingConfig, SamplingRequest,
};
use ferrum_model::{ModelError, TinyModelBundle, TinyModelLoader};
use ferrum_scheduler::{
    AdmissionRequest, GenerationScheduler, ScheduledRequest, SchedulerConfig, SchedulerError,
};
use ferrum_tokenizer::TokenizerError;
use futures_util::stream::{self, Iter};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    convert::Infallible,
    env,
    error::Error,
    fmt, io,
    net::{AddrParseError, SocketAddr},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::time::timeout;

type SseEventStream = Iter<std::vec::IntoIter<Result<Event, Infallible>>>;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub max_active_sequences: usize,
    pub queue_capacity: usize,
    pub hardening: ServerHardeningConfig,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerHardeningConfig {
    pub api_key: Option<String>,
    pub max_body_bytes: usize,
    pub max_prompt_chars: usize,
    pub max_stop_sequences: usize,
    pub max_stop_chars: usize,
    pub request_timeout: Duration,
}

#[derive(Clone)]
pub struct AppState {
    engine: Arc<Engine>,
    scheduler: GenerationScheduler,
    metrics: Arc<ServerMetrics>,
    hardening: ServerHardeningConfig,
}

#[derive(Debug)]
struct Engine {
    bundle: TinyModelBundle,
    model_name: String,
    context_length: usize,
}

#[derive(Debug, Default)]
struct ServerMetrics {
    requests_total: AtomicU64,
    errors_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    generated_tokens_total: AtomicU64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_new_tokens: Option<usize>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct GenerateResponse {
    pub request_id: u64,
    pub sequence_id: u64,
    pub model: String,
    pub text: String,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub token_ids: Vec<usize>,
    pub metrics: RequestMetrics,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RequestMetrics {
    pub queue_ms: f64,
    pub generation_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct HealthResponse {
    pub status: &'static str,
    pub model: String,
    pub context_length: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct MetricsResponse {
    pub model: String,
    pub requests_total: u64,
    pub requests_active: u64,
    pub requests_queued: u64,
    pub requests_rejected_total: u64,
    pub requests_cancelled_queued_total: u64,
    pub errors_total: u64,
    pub prompt_tokens_total: u64,
    pub generated_tokens_total: u64,
    pub max_active_sequences: u64,
    pub queue_capacity: u64,
    pub auth_required: bool,
    pub max_body_bytes: u64,
    pub max_prompt_chars: u64,
    pub max_stop_sequences: u64,
    pub max_stop_chars: u64,
    pub request_timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelResponse>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelResponse {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
    pub context_length: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    pub text: String,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct TokenizeResponse {
    pub tokens: Vec<usize>,
    pub token_count: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DetokenizeRequest {
    pub tokens: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DetokenizeResponse {
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub max_new_tokens: Option<usize>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default)]
    pub stream: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: UsageResponse,
    pub metrics: RequestMetrics,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct UsageResponse {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<RequestMetrics>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone)]
struct GeneratedCompletion {
    model: String,
    text: String,
    finish_reason: FinishReason,
    prompt_tokens: usize,
    generated_token_ids: Vec<usize>,
    visible_token_ids: Vec<usize>,
    visible_token_texts: Vec<String>,
}

#[derive(Debug, Clone)]
struct PreparedGeneration {
    prompt_tokens: Vec<usize>,
    max_new_tokens: usize,
    eos_token_id: Option<usize>,
    eos_token_ids: Vec<usize>,
    stop_token_sequences: Vec<Vec<usize>>,
    sampling: SamplingConfig,
}

#[derive(Debug, Clone, Copy)]
struct RequestTimingParts {
    request_id: u64,
    sequence_id: u64,
    queue_wait: Duration,
    generation: Duration,
    total: Duration,
}

pub type ServerResult<T> = Result<T, ServerRunError>;

#[derive(Debug)]
pub enum ServerRunError {
    Usage,
    MissingModel,
    MissingValue(&'static str),
    InvalidValue {
        flag: &'static str,
        value: String,
        message: String,
    },
    UnknownArgument(String),
    Io(io::Error),
    Address(AddrParseError),
    Model(ModelError),
    Scheduler(SchedulerError),
}

#[derive(Debug)]
pub enum ServerError {
    Unauthorized,
    BadRequest(String),
    Busy,
    Timeout,
    Internal(String),
}

pub fn run_blocking(args: impl Iterator<Item = String>) -> ServerResult<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    runtime.block_on(run_from_args(args))
}

pub async fn run_from_args(args: impl Iterator<Item = String>) -> ServerResult<()> {
    let config = ServerConfig::parse(args)?;
    let app = build_app(config.clone())?;
    let address = format!("{}:{}", config.host, config.port).parse::<SocketAddr>()?;
    let listener = tokio::net::TcpListener::bind(address).await?;

    println!("ferrum-server listening on http://{address}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

pub fn build_app(config: ServerConfig) -> ServerResult<Router> {
    let bundle = TinyModelLoader::load_path(&config.model_path)?;
    let context_length = bundle.model.config().context_length;
    let state = AppState::new_with_hardening(
        bundle,
        SchedulerConfig {
            max_active_sequences: config.max_active_sequences,
            queue_capacity: config.queue_capacity,
            max_prompt_tokens: context_length,
            max_new_tokens: context_length,
        },
        config.hardening,
    )?;
    Ok(app_router(state))
}

pub fn app_router(state: AppState) -> Router {
    let max_body_bytes = state.hardening.max_body_bytes;
    Router::new()
        .route("/health", get(health_handler))
        .route("/ready", get(ready_handler))
        .route("/metrics", get(metrics_handler))
        .route("/metrics/prometheus", get(prometheus_metrics_handler))
        .route("/v1/models", get(models_handler))
        .route("/tokenize", post(tokenize_handler))
        .route("/detokenize", post(detokenize_handler))
        .route("/generate", post(generate_handler))
        .route("/generate/stream", post(stream_generate_handler))
        .route("/v1/completions", post(generate_handler))
        .route("/v1/completions/stream", post(stream_generate_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        model: state.engine.model_name.clone(),
        context_length: state.engine.context_length,
    })
}

async fn ready_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ready",
        model: state.engine.model_name.clone(),
        context_length: state.engine.context_length,
    })
}

async fn metrics_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ServerError> {
    require_authorized(&state, &headers)?;
    let snapshot = state.metrics_snapshot();
    if accepts_prometheus(&headers) {
        Ok(prometheus_metrics_response(&snapshot))
    } else {
        Ok(Json(snapshot).into_response())
    }
}

async fn prometheus_metrics_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ServerError> {
    require_authorized(&state, &headers)?;
    Ok(prometheus_metrics_response(&state.metrics_snapshot()))
}

async fn models_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<ModelsResponse>, ServerError> {
    require_authorized(&state, &headers)?;
    Ok(Json(state.models_response()))
}

async fn tokenize_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<TokenizeRequest>,
) -> Result<Json<TokenizeResponse>, ServerError> {
    require_authorized(&state, &headers)?;
    let tokens = state.engine.tokenize(&request.text)?;
    Ok(Json(TokenizeResponse {
        token_count: tokens.len(),
        tokens,
    }))
}

async fn detokenize_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<DetokenizeRequest>,
) -> Result<Json<DetokenizeResponse>, ServerError> {
    require_authorized(&state, &headers)?;
    let text = state.engine.detokenize(&request.tokens)?;
    Ok(Json(DetokenizeResponse { text }))
}

async fn generate_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, ServerError> {
    require_authorized(&state, &headers)?;
    let (completion, timings) = execute_generation(state, request).await?;
    Ok(Json(completion.into_response(timings)))
}

async fn stream_generate_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<GenerateRequest>,
) -> Result<Sse<SseEventStream>, ServerError> {
    require_authorized(&state, &headers)?;
    let (completion, timings) = execute_generation(state, request).await?;
    let events = completion.into_sse_events(timings)?;

    Ok(Sse::new(stream::iter(events)).keep_alive(KeepAlive::default()))
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, ServerError> {
    require_authorized(&state, &headers)?;
    let stream = request.stream;
    let generate_request = request.into_generate_request(state.engine.model_name.as_str())?;
    if stream {
        let (completion, timings) = execute_generation(state, generate_request).await?;
        let events = completion.into_chat_sse_events(timings)?;
        Ok(Sse::new(stream::iter(events))
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        let (completion, timings) = execute_generation(state, generate_request).await?;
        Ok(Json(completion.into_chat_response(timings)).into_response())
    }
}

async fn execute_generation(
    state: AppState,
    request: GenerateRequest,
) -> Result<(GeneratedCompletion, RequestTimingParts), ServerError> {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    let timeout_result = timeout(
        state.hardening.request_timeout,
        execute_generation_inner(state.clone(), request),
    )
    .await;

    match timeout_result {
        Ok(Ok(result)) => Ok(result),
        Ok(Err(error)) => {
            state.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            Err(error)
        }
        Err(_) => {
            state.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            Err(ServerError::Timeout)
        }
    }
}

async fn execute_generation_inner(
    state: AppState,
    request: GenerateRequest,
) -> Result<(GeneratedCompletion, RequestTimingParts), ServerError> {
    let total_start = Instant::now();
    state.validate_request_limits(&request)?;
    let prepared = state.engine.prepare(request)?;
    let scheduled = state
        .scheduler
        .admit(AdmissionRequest {
            prompt_tokens: prepared.prompt_tokens.len(),
            max_new_tokens: prepared.max_new_tokens,
        })
        .await
        .map_err(ServerError::from)?;
    let generation_start = Instant::now();
    let engine = state.engine.clone();

    let result = tokio::task::spawn_blocking(move || engine.generate_prepared(prepared))
        .await
        .map_err(|error| ServerError::Internal(format!("generation task failed: {error}")))?
        .map(|completion| {
            let timings = request_timings(&scheduled, generation_start, total_start);
            (completion, timings)
        });

    let (completion, timings) = result?;
    state
        .metrics
        .prompt_tokens_total
        .fetch_add(completion.prompt_tokens as u64, Ordering::Relaxed);
    state.metrics.generated_tokens_total.fetch_add(
        completion.generated_token_ids.len() as u64,
        Ordering::Relaxed,
    );
    Ok((completion, timings))
}

impl ServerConfig {
    fn parse(args: impl Iterator<Item = String>) -> ServerResult<Self> {
        Self::parse_with_env(args, env::vars())
    }

    fn parse_with_env(
        args: impl Iterator<Item = String>,
        env_vars: impl IntoIterator<Item = (String, String)>,
    ) -> ServerResult<Self> {
        let mut args = args.peekable();
        let mut config = Self {
            model_path: PathBuf::new(),
            host: "127.0.0.1".to_owned(),
            port: 5253,
            max_active_sequences: 1,
            queue_capacity: 1,
            hardening: ServerHardeningConfig::default(),
        };

        config.apply_env(env_vars)?;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model" => config.model_path = PathBuf::from(next_value(&mut args, "--model")?),
                "--host" => config.host = next_value(&mut args, "--host")?,
                "--port" => config.port = parse_next(&mut args, "--port")?,
                "--api-key" => config.hardening.api_key = Some(next_value(&mut args, "--api-key")?),
                "--max-body-bytes" => {
                    config.hardening.max_body_bytes = parse_next(&mut args, "--max-body-bytes")?
                }
                "--max-prompt-chars" => {
                    config.hardening.max_prompt_chars = parse_next(&mut args, "--max-prompt-chars")?
                }
                "--max-stop-sequences" => {
                    config.hardening.max_stop_sequences =
                        parse_next(&mut args, "--max-stop-sequences")?
                }
                "--max-stop-chars" => {
                    config.hardening.max_stop_chars = parse_next(&mut args, "--max-stop-chars")?
                }
                "--request-timeout-ms" => {
                    let timeout_ms: u64 = parse_next(&mut args, "--request-timeout-ms")?;
                    config.hardening.request_timeout = Duration::from_millis(timeout_ms);
                }
                "--max-active-sequences" => {
                    config.max_active_sequences = parse_next(&mut args, "--max-active-sequences")?
                }
                "--queue-capacity" => {
                    config.queue_capacity = parse_next(&mut args, "--queue-capacity")?
                }
                "--help" | "-h" => return Err(ServerRunError::Usage),
                other => return Err(ServerRunError::UnknownArgument(other.to_owned())),
            }
        }

        if config.model_path.as_os_str().is_empty() {
            return Err(ServerRunError::MissingModel);
        }

        if config.max_active_sequences == 0 {
            return Err(ServerRunError::InvalidValue {
                flag: "--max-active-sequences",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        if config.queue_capacity == 0 {
            return Err(ServerRunError::InvalidValue {
                flag: "--queue-capacity",
                value: "0".to_owned(),
                message: "must be greater than zero".to_owned(),
            });
        }

        validate_hardening_config(&config.hardening)?;

        Ok(config)
    }

    fn apply_env(
        &mut self,
        env_vars: impl IntoIterator<Item = (String, String)>,
    ) -> ServerResult<()> {
        let env = env_vars.into_iter().collect::<HashMap<_, _>>();

        if let Some(model_path) =
            env_get(&env, "FERRUM_MODEL_PATH").or(env_get(&env, "FERRUM_MODEL"))
        {
            self.model_path = PathBuf::from(model_path);
        }
        if let Some(host) = env_get(&env, "FERRUM_HOST") {
            self.host = host.to_owned();
        }
        if let Some(port) = parse_env(&env, "FERRUM_PORT")? {
            self.port = port;
        }
        if let Some(api_key) = env_get(&env, "FERRUM_API_KEY") {
            self.hardening.api_key = Some(api_key.to_owned());
        }
        if let Some(max_body_bytes) = parse_env(&env, "FERRUM_MAX_BODY_BYTES")? {
            self.hardening.max_body_bytes = max_body_bytes;
        }
        if let Some(max_prompt_chars) = parse_env(&env, "FERRUM_MAX_PROMPT_CHARS")? {
            self.hardening.max_prompt_chars = max_prompt_chars;
        }
        if let Some(max_stop_sequences) = parse_env(&env, "FERRUM_MAX_STOP_SEQUENCES")? {
            self.hardening.max_stop_sequences = max_stop_sequences;
        }
        if let Some(max_stop_chars) = parse_env(&env, "FERRUM_MAX_STOP_CHARS")? {
            self.hardening.max_stop_chars = max_stop_chars;
        }
        if let Some(timeout_ms) = parse_env::<u64>(&env, "FERRUM_REQUEST_TIMEOUT_MS")? {
            self.hardening.request_timeout = Duration::from_millis(timeout_ms);
        }
        if let Some(max_active_sequences) = parse_env(&env, "FERRUM_MAX_ACTIVE_SEQUENCES")? {
            self.max_active_sequences = max_active_sequences;
        }
        if let Some(queue_capacity) = parse_env(&env, "FERRUM_QUEUE_CAPACITY")? {
            self.queue_capacity = queue_capacity;
        }

        Ok(())
    }
}

impl Default for ServerHardeningConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            max_body_bytes: 64 * 1024,
            max_prompt_chars: 16 * 1024,
            max_stop_sequences: 8,
            max_stop_chars: 256,
            request_timeout: Duration::from_secs(30),
        }
    }
}

impl AppState {
    pub fn new(bundle: TinyModelBundle, scheduler_config: SchedulerConfig) -> ServerResult<Self> {
        Self::new_with_hardening(bundle, scheduler_config, ServerHardeningConfig::default())
    }

    pub fn new_with_hardening(
        bundle: TinyModelBundle,
        scheduler_config: SchedulerConfig,
        hardening: ServerHardeningConfig,
    ) -> ServerResult<Self> {
        validate_hardening_config(&hardening)?;
        Ok(Self {
            engine: Arc::new(Engine::new(bundle)),
            scheduler: GenerationScheduler::new(scheduler_config)?,
            metrics: Arc::new(ServerMetrics::default()),
            hardening,
        })
    }

    fn validate_request_limits(&self, request: &GenerateRequest) -> Result<(), ServerError> {
        let prompt_chars = request.prompt.chars().count();
        if prompt_chars > self.hardening.max_prompt_chars {
            return Err(ServerError::BadRequest(format!(
                "prompt has {prompt_chars} characters but limit is {}",
                self.hardening.max_prompt_chars
            )));
        }

        if request.stop.len() > self.hardening.max_stop_sequences {
            return Err(ServerError::BadRequest(format!(
                "stop has {} sequences but limit is {}",
                request.stop.len(),
                self.hardening.max_stop_sequences
            )));
        }

        for stop_text in &request.stop {
            let stop_chars = stop_text.chars().count();
            if stop_chars == 0 {
                return Err(ServerError::BadRequest(
                    "stop sequences must not be empty".to_owned(),
                ));
            }
            if stop_chars > self.hardening.max_stop_chars {
                return Err(ServerError::BadRequest(format!(
                    "stop sequence has {stop_chars} characters but limit is {}",
                    self.hardening.max_stop_chars
                )));
            }
        }

        Ok(())
    }

    fn metrics_snapshot(&self) -> MetricsResponse {
        let scheduler = self.scheduler.snapshot();
        MetricsResponse {
            model: self.engine.model_name.clone(),
            requests_total: self.metrics.requests_total.load(Ordering::Relaxed),
            requests_active: scheduler.active_sequences as u64,
            requests_queued: scheduler.queued_requests as u64,
            requests_rejected_total: scheduler.rejected_total,
            requests_cancelled_queued_total: scheduler.cancelled_queued_total,
            errors_total: self.metrics.errors_total.load(Ordering::Relaxed),
            prompt_tokens_total: self.metrics.prompt_tokens_total.load(Ordering::Relaxed),
            generated_tokens_total: self.metrics.generated_tokens_total.load(Ordering::Relaxed),
            max_active_sequences: scheduler.max_active_sequences as u64,
            queue_capacity: scheduler.queue_capacity as u64,
            auth_required: self.hardening.api_key.is_some(),
            max_body_bytes: self.hardening.max_body_bytes as u64,
            max_prompt_chars: self.hardening.max_prompt_chars as u64,
            max_stop_sequences: self.hardening.max_stop_sequences as u64,
            max_stop_chars: self.hardening.max_stop_chars as u64,
            request_timeout_ms: self.hardening.request_timeout.as_millis() as u64,
        }
    }

    fn models_response(&self) -> ModelsResponse {
        ModelsResponse {
            object: "list",
            data: vec![ModelResponse {
                id: self.engine.model_name.clone(),
                object: "model",
                owned_by: "ferrum",
                context_length: self.engine.context_length,
            }],
        }
    }
}

impl Engine {
    fn new(bundle: TinyModelBundle) -> Self {
        let model_name = bundle.model.config().name.clone();
        let context_length = bundle.model.config().context_length;

        Self {
            bundle,
            model_name,
            context_length,
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<usize>, ServerError> {
        let tokens = self.bundle.tokenizer.encode(text.trim())?;
        if tokens.is_empty() {
            return Err(ServerError::BadRequest(
                "text produced no tokens".to_owned(),
            ));
        }
        if tokens.len() > self.context_length {
            return Err(ServerError::BadRequest(format!(
                "text has {} tokens but model context is {}",
                tokens.len(),
                self.context_length
            )));
        }

        Ok(tokens)
    }

    fn detokenize(&self, token_ids: &[usize]) -> Result<String, ServerError> {
        if token_ids.is_empty() {
            return Err(ServerError::BadRequest(
                "tokens must not be empty".to_owned(),
            ));
        }

        self.bundle
            .tokenizer
            .decode(token_ids)
            .map_err(ServerError::from)
    }

    fn prepare(&self, request: GenerateRequest) -> Result<PreparedGeneration, ServerError> {
        if request.prompt.trim().is_empty() {
            return Err(ServerError::BadRequest(
                "prompt must not be empty".to_owned(),
            ));
        }

        let prompt_tokens = self
            .bundle
            .tokenizer
            .encode(request.prompt.trim())
            .map_err(ServerError::from)?;
        if prompt_tokens.is_empty() {
            return Err(ServerError::BadRequest(
                "prompt produced no tokens".to_owned(),
            ));
        }
        if prompt_tokens.len() > self.context_length {
            return Err(ServerError::BadRequest(format!(
                "prompt has {} tokens but model context is {}",
                prompt_tokens.len(),
                self.context_length
            )));
        }

        let remaining_context = self.context_length - prompt_tokens.len();
        let max_new_tokens = request
            .max_new_tokens
            .or(request.max_tokens)
            .unwrap_or(remaining_context.min(32));
        if max_new_tokens > remaining_context {
            return Err(ServerError::BadRequest(format!(
                "max_new_tokens {max_new_tokens} exceeds remaining context {remaining_context}"
            )));
        }

        let eos_token_id = self.bundle.tokenizer.token_id("<eos>").ok();
        let eos_token_ids = eos_token_id.iter().copied().collect::<Vec<_>>();
        let stop_token_sequences = request
            .stop
            .iter()
            .map(|stop_text| self.bundle.tokenizer.encode(stop_text))
            .collect::<Result<Vec<_>, _>>()
            .map_err(ServerError::from)?;

        Ok(PreparedGeneration {
            prompt_tokens,
            max_new_tokens,
            eos_token_id,
            eos_token_ids,
            stop_token_sequences,
            sampling: SamplingConfig {
                temperature: request.temperature.unwrap_or(0.0),
                top_k: request.top_k,
                top_p: request.top_p,
                repetition_penalty: request.repetition_penalty,
                seed: request.seed.unwrap_or(0x5eed),
            },
        })
    }

    fn generate_prepared(
        &self,
        prepared: PreparedGeneration,
    ) -> Result<GeneratedCompletion, ServerError> {
        let output = generate_sampled(
            &self.bundle.model,
            SamplingRequest {
                prompt_tokens: prepared.prompt_tokens,
                max_new_tokens: prepared.max_new_tokens,
                eos_token_ids: prepared.eos_token_ids,
                stop_token_sequences: prepared.stop_token_sequences,
                sampling: prepared.sampling,
            },
        )
        .map_err(ServerError::from)?;

        let visible_token_ids = output
            .generated_token_ids
            .iter()
            .copied()
            .filter(|token_id| Some(*token_id) != prepared.eos_token_id)
            .collect::<Vec<_>>();
        let text = self
            .bundle
            .tokenizer
            .decode(&visible_token_ids)
            .map_err(ServerError::from)?;
        let visible_token_texts = visible_token_ids
            .iter()
            .map(|token_id| {
                self.bundle
                    .tokenizer
                    .token(*token_id)
                    .map(str::to_owned)
                    .map_err(ServerError::from)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(GeneratedCompletion {
            model: self.model_name.clone(),
            text,
            finish_reason: output.finish_reason,
            prompt_tokens: output.token_ids.len() - output.generated_token_ids.len(),
            generated_token_ids: output.generated_token_ids,
            visible_token_ids,
            visible_token_texts,
        })
    }
}

impl ChatCompletionRequest {
    fn into_generate_request(self, loaded_model: &str) -> Result<GenerateRequest, ServerError> {
        if let Some(model) = self.model.as_deref() {
            if model != loaded_model {
                return Err(ServerError::BadRequest(format!(
                    "model {model:?} is not loaded; available model is {loaded_model:?}"
                )));
            }
        }

        Ok(GenerateRequest {
            prompt: render_chat_prompt(&self.messages)?,
            max_new_tokens: self.max_new_tokens,
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
            stop: self.stop,
        })
    }
}

fn render_chat_prompt(messages: &[ChatMessage]) -> Result<String, ServerError> {
    if messages.is_empty() {
        return Err(ServerError::BadRequest(
            "messages must not be empty".to_owned(),
        ));
    }

    if messages.len() == 1 && messages[0].role.trim().eq_ignore_ascii_case("user") {
        let content = messages[0].content.trim();
        if content.is_empty() {
            return Err(ServerError::BadRequest(
                "message content must not be empty".to_owned(),
            ));
        }
        return Ok(content.to_owned());
    }

    let mut rendered = Vec::with_capacity(messages.len());
    for message in messages {
        let role = message.role.trim();
        let content = message.content.trim();
        if role.is_empty() {
            return Err(ServerError::BadRequest(
                "message role must not be empty".to_owned(),
            ));
        }
        if content.is_empty() {
            return Err(ServerError::BadRequest(
                "message content must not be empty".to_owned(),
            ));
        }

        rendered.push(format!("{role}: {content}"));
    }

    Ok(rendered.join("\n"))
}

impl GeneratedCompletion {
    fn into_response(self, timings: RequestTimingParts) -> GenerateResponse {
        GenerateResponse {
            request_id: timings.request_id,
            sequence_id: timings.sequence_id,
            model: self.model,
            text: self.text,
            finish_reason: finish_reason_label(self.finish_reason).to_owned(),
            prompt_tokens: self.prompt_tokens,
            generated_tokens: self.generated_token_ids.len(),
            token_ids: self.generated_token_ids,
            metrics: timings.into_metrics(),
        }
    }

    fn into_sse_events(
        self,
        timings: RequestTimingParts,
    ) -> Result<Vec<Result<Event, Infallible>>, ServerError> {
        let mut events = Vec::with_capacity(self.visible_token_ids.len() + 3);
        events.push(sse_json(
            "start",
            &StreamStartEvent {
                request_id: timings.request_id,
                sequence_id: timings.sequence_id,
                model: &self.model,
                prompt_tokens: self.prompt_tokens,
            },
        )?);

        for (token_id, text) in self
            .visible_token_ids
            .iter()
            .copied()
            .zip(self.visible_token_texts.iter())
        {
            events.push(sse_json("token", &StreamTokenEvent { token_id, text })?);
        }

        events.push(sse_json("metrics", &timings.into_metrics())?);
        events.push(sse_json(
            "done",
            &StreamDoneEvent {
                request_id: timings.request_id,
                sequence_id: timings.sequence_id,
                text: &self.text,
                finish_reason: finish_reason_label(self.finish_reason),
                generated_tokens: self.generated_token_ids.len(),
            },
        )?);

        Ok(events)
    }

    fn into_chat_response(self, timings: RequestTimingParts) -> ChatCompletionResponse {
        let id = chat_completion_id(timings.request_id);
        let created = unix_timestamp_secs();
        let usage = self.usage();

        ChatCompletionResponse {
            id,
            object: "chat.completion",
            created,
            model: self.model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_owned(),
                    content: self.text,
                },
                finish_reason: finish_reason_label(self.finish_reason).to_owned(),
            }],
            usage,
            metrics: timings.into_metrics(),
        }
    }

    fn into_chat_sse_events(
        self,
        timings: RequestTimingParts,
    ) -> Result<Vec<Result<Event, Infallible>>, ServerError> {
        let id = chat_completion_id(timings.request_id);
        let created = unix_timestamp_secs();
        let usage = self.usage();
        let mut events = Vec::with_capacity(self.visible_token_texts.len() + 3);

        events.push(sse_json(
            "message",
            &ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: self.model.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant"),
                        content: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
                metrics: None,
            },
        )?);

        for text in &self.visible_token_texts {
            events.push(sse_json(
                "message",
                &ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: self.model.clone(),
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            content: Some(text.clone()),
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                    metrics: None,
                },
            )?);
        }

        events.push(sse_json(
            "message",
            &ChatCompletionChunk {
                id,
                object: "chat.completion.chunk",
                created,
                model: self.model.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: None,
                    },
                    finish_reason: Some(finish_reason_label(self.finish_reason).to_owned()),
                }],
                usage: Some(usage),
                metrics: Some(timings.into_metrics()),
            },
        )?);
        events.push(Ok(Event::default().data("[DONE]")));

        Ok(events)
    }

    fn usage(&self) -> UsageResponse {
        UsageResponse {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.generated_token_ids.len(),
            total_tokens: self.prompt_tokens + self.generated_token_ids.len(),
        }
    }
}

#[derive(Serialize)]
struct StreamStartEvent<'a> {
    request_id: u64,
    sequence_id: u64,
    model: &'a str,
    prompt_tokens: usize,
}

#[derive(Serialize)]
struct StreamTokenEvent<'a> {
    token_id: usize,
    text: &'a str,
}

#[derive(Serialize)]
struct StreamDoneEvent<'a> {
    request_id: u64,
    sequence_id: u64,
    text: &'a str,
    finish_reason: &'a str,
    generated_tokens: usize,
}

impl RequestTimingParts {
    fn into_metrics(self) -> RequestMetrics {
        RequestMetrics {
            queue_ms: duration_ms(self.queue_wait),
            generation_ms: duration_ms(self.generation),
            total_ms: duration_ms(self.total),
        }
    }
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let (status, code, message) = match self {
            Self::Unauthorized => (
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "missing or invalid bearer token".to_owned(),
            ),
            Self::BadRequest(message) => (StatusCode::BAD_REQUEST, "bad_request", message),
            Self::Busy => (
                StatusCode::TOO_MANY_REQUESTS,
                "server_busy",
                "generation queue is full".to_owned(),
            ),
            Self::Timeout => (
                StatusCode::GATEWAY_TIMEOUT,
                "timeout",
                "generation timed out".to_owned(),
            ),
            Self::Internal(message) => (StatusCode::INTERNAL_SERVER_ERROR, "internal", message),
        };

        (
            status,
            Json(ErrorResponse {
                error: ErrorDetails { code, message },
            }),
        )
            .into_response()
    }
}

#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorDetails,
}

#[derive(Serialize)]
struct ErrorDetails {
    code: &'static str,
    message: String,
}

impl fmt::Display for ServerRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage => f.write_str(
                "usage: ferrum-server --model PATH [--host HOST] [--port PORT] [--api-key KEY] [--max-body-bytes N] [--max-prompt-chars N] [--max-stop-sequences N] [--max-stop-chars N] [--request-timeout-ms N] [--max-active-sequences N] [--queue-capacity N]; env: FERRUM_MODEL_PATH, FERRUM_HOST, FERRUM_PORT, FERRUM_API_KEY, FERRUM_MAX_BODY_BYTES, FERRUM_MAX_PROMPT_CHARS, FERRUM_MAX_STOP_SEQUENCES, FERRUM_MAX_STOP_CHARS, FERRUM_REQUEST_TIMEOUT_MS, FERRUM_MAX_ACTIVE_SEQUENCES, FERRUM_QUEUE_CAPACITY",
            ),
            Self::MissingModel => f.write_str("--model is required"),
            Self::MissingValue(flag) => write!(f, "{flag} requires a value"),
            Self::InvalidValue {
                flag,
                value,
                message,
            } => write!(f, "{flag} value {value:?} is invalid: {message}"),
            Self::UnknownArgument(argument) => write!(f, "unknown argument: {argument}"),
            Self::Io(error) => write!(f, "io error: {error}"),
            Self::Address(error) => write!(f, "address error: {error}"),
            Self::Model(error) => write!(f, "model error: {error}"),
            Self::Scheduler(error) => write!(f, "scheduler error: {error}"),
        }
    }
}

impl Error for ServerRunError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Address(error) => Some(error),
            Self::Model(error) => Some(error),
            Self::Scheduler(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for ServerRunError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<AddrParseError> for ServerRunError {
    fn from(value: AddrParseError) -> Self {
        Self::Address(value)
    }
}

impl From<ModelError> for ServerRunError {
    fn from(value: ModelError) -> Self {
        Self::Model(value)
    }
}

impl From<SchedulerError> for ServerRunError {
    fn from(value: SchedulerError) -> Self {
        Self::Scheduler(value)
    }
}

impl From<TokenizerError> for ServerError {
    fn from(value: TokenizerError) -> Self {
        Self::BadRequest(value.to_string())
    }
}

impl From<GenerationError> for ServerError {
    fn from(value: GenerationError) -> Self {
        match value {
            GenerationError::EmptyPrompt
            | GenerationError::EmptyLogits
            | GenerationError::EmptyCandidates
            | GenerationError::InvalidSamplingConfig(_)
            | GenerationError::NonFiniteLogit { .. } => Self::BadRequest(value.to_string()),
            GenerationError::Model(error) => Self::from(error),
        }
    }
}

impl From<ModelError> for ServerError {
    fn from(value: ModelError) -> Self {
        match value {
            ModelError::ContextTooLong { .. } | ModelError::InvalidTokenId { .. } => {
                Self::BadRequest(value.to_string())
            }
            _ => Self::Internal(value.to_string()),
        }
    }
}

impl From<SchedulerError> for ServerError {
    fn from(value: SchedulerError) -> Self {
        match value {
            SchedulerError::QueueFull => Self::Busy,
            SchedulerError::EmptyPrompt
            | SchedulerError::PromptTooLong { .. }
            | SchedulerError::MaxNewTokensTooLarge { .. }
            | SchedulerError::InvalidConfig(_) => Self::BadRequest(value.to_string()),
            SchedulerError::Closed => Self::Internal(value.to_string()),
        }
    }
}

fn next_value(
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    flag: &'static str,
) -> ServerResult<String> {
    args.next().ok_or(ServerRunError::MissingValue(flag))
}

fn parse_next<T>(
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    flag: &'static str,
) -> ServerResult<T>
where
    T: std::str::FromStr,
    T::Err: fmt::Display,
{
    let value = next_value(args, flag)?;
    value
        .parse::<T>()
        .map_err(|error| ServerRunError::InvalidValue {
            flag,
            value,
            message: error.to_string(),
        })
}

fn env_get<'a>(env: &'a HashMap<String, String>, name: &'static str) -> Option<&'a str> {
    env.get(name).map(String::as_str)
}

fn parse_env<T>(env: &HashMap<String, String>, name: &'static str) -> ServerResult<Option<T>>
where
    T: std::str::FromStr,
    T::Err: fmt::Display,
{
    let Some(value) = env_get(env, name) else {
        return Ok(None);
    };

    value
        .parse::<T>()
        .map(Some)
        .map_err(|error| ServerRunError::InvalidValue {
            flag: name,
            value: value.to_owned(),
            message: error.to_string(),
        })
}

fn validate_hardening_config(config: &ServerHardeningConfig) -> ServerResult<()> {
    if config
        .api_key
        .as_deref()
        .is_some_and(|key| key.trim().is_empty())
    {
        return Err(ServerRunError::InvalidValue {
            flag: "--api-key",
            value: String::new(),
            message: "must not be empty".to_owned(),
        });
    }

    ensure_nonzero("--max-body-bytes", config.max_body_bytes)?;
    ensure_nonzero("--max-prompt-chars", config.max_prompt_chars)?;
    ensure_nonzero("--max-stop-chars", config.max_stop_chars)?;
    if config.request_timeout.is_zero() {
        return Err(ServerRunError::InvalidValue {
            flag: "--request-timeout-ms",
            value: "0".to_owned(),
            message: "must be greater than zero".to_owned(),
        });
    }

    Ok(())
}

fn ensure_nonzero(flag: &'static str, value: usize) -> ServerResult<()> {
    if value == 0 {
        Err(ServerRunError::InvalidValue {
            flag,
            value: "0".to_owned(),
            message: "must be greater than zero".to_owned(),
        })
    } else {
        Ok(())
    }
}

fn require_authorized(state: &AppState, headers: &HeaderMap) -> Result<(), ServerError> {
    let Some(expected) = state.hardening.api_key.as_deref() else {
        return Ok(());
    };

    let Some(header_value) = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    else {
        return Err(ServerError::Unauthorized);
    };

    let Some(token) = header_value.strip_prefix("Bearer ") else {
        return Err(ServerError::Unauthorized);
    };

    if fixed_time_eq(token.as_bytes(), expected.as_bytes()) {
        Ok(())
    } else {
        Err(ServerError::Unauthorized)
    }
}

fn accepts_prometheus(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .split(',')
                .map(str::trim)
                .any(|media_type| media_type.starts_with("text/plain"))
        })
}

fn prometheus_metrics_response(metrics: &MetricsResponse) -> Response {
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        render_prometheus_metrics(metrics),
    )
        .into_response()
}

fn render_prometheus_metrics(metrics: &MetricsResponse) -> String {
    let model = prometheus_label_value(&metrics.model);
    let mut output = String::new();

    push_metric(
        &mut output,
        "ferrum_requests_total",
        "Total generation requests accepted by the HTTP server.",
        "counter",
        metrics.requests_total,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_errors_total",
        "Total generation requests that failed after admission.",
        "counter",
        metrics.errors_total,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_prompt_tokens_total",
        "Total prompt tokens processed by successful requests.",
        "counter",
        metrics.prompt_tokens_total,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_generated_tokens_total",
        "Total generated tokens produced by successful requests.",
        "counter",
        metrics.generated_tokens_total,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_requests_rejected_total",
        "Total requests rejected by scheduler admission control.",
        "counter",
        metrics.requests_rejected_total,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_requests_cancelled_queued_total",
        "Total queued requests cancelled before admission.",
        "counter",
        metrics.requests_cancelled_queued_total,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_requests_active",
        "Currently active generation sequences.",
        "gauge",
        metrics.requests_active,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_queue_length",
        "Currently queued generation requests.",
        "gauge",
        metrics.requests_queued,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_max_active_sequences",
        "Configured maximum active generation sequences.",
        "gauge",
        metrics.max_active_sequences,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_queue_capacity",
        "Configured generation queue capacity.",
        "gauge",
        metrics.queue_capacity,
        &model,
    );
    push_metric(
        &mut output,
        "ferrum_request_timeout_ms",
        "Configured request timeout in milliseconds.",
        "gauge",
        metrics.request_timeout_ms,
        &model,
    );

    output
}

fn push_metric(
    output: &mut String,
    name: &'static str,
    help: &'static str,
    metric_type: &'static str,
    value: u64,
    model: &str,
) {
    output.push_str("# HELP ");
    output.push_str(name);
    output.push(' ');
    output.push_str(help);
    output.push('\n');
    output.push_str("# TYPE ");
    output.push_str(name);
    output.push(' ');
    output.push_str(metric_type);
    output.push('\n');
    output.push_str(name);
    output.push_str("{model=\"");
    output.push_str(model);
    output.push_str("\"} ");
    output.push_str(&value.to_string());
    output.push('\n');
}

fn prometheus_label_value(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            other => escaped.push(other),
        }
    }
    escaped
}

fn fixed_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }

    let mut diff = 0u8;
    for (left, right) in left.iter().zip(right.iter()) {
        diff |= left ^ right;
    }
    diff == 0
}

fn sse_json<T: Serialize>(
    event: &'static str,
    payload: &T,
) -> Result<Result<Event, Infallible>, ServerError> {
    let data = serde_json::to_string(payload)
        .map_err(|error| ServerError::Internal(format!("sse serialization failed: {error}")))?;
    Ok(Ok(Event::default().event(event).data(data)))
}

fn finish_reason_label(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::MaxTokens => "max_tokens",
        FinishReason::EosToken => "eos_token",
        FinishReason::StopSequence => "stop_sequence",
    }
}

fn request_timings(
    scheduled: &ScheduledRequest,
    generation_start: Instant,
    total_start: Instant,
) -> RequestTimingParts {
    RequestTimingParts {
        request_id: scheduled.request_id(),
        sequence_id: scheduled.sequence_id(),
        queue_wait: scheduled.queue_wait(),
        generation: generation_start.elapsed(),
        total: total_start.elapsed(),
    }
}

fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn chat_completion_id(request_id: u64) -> String {
    format!("chatcmpl-{request_id}")
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}

async fn shutdown_signal() {
    if let Err(error) = tokio::signal::ctrl_c().await {
        eprintln!("failed to listen for shutdown signal: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_MODEL: &str = include_str!("../../../tests/fixtures/tiny_v1.ferrum");

    fn fixture_engine() -> Engine {
        Engine::new(TinyModelLoader::load_str(TINY_MODEL).unwrap())
    }

    fn fixture_state() -> AppState {
        AppState::new(
            TinyModelLoader::load_str(TINY_MODEL).unwrap(),
            SchedulerConfig {
                max_active_sequences: 1,
                queue_capacity: 1,
                max_prompt_tokens: 4,
                max_new_tokens: 4,
            },
        )
        .unwrap()
    }

    fn generate_request(prompt: &str) -> GenerateRequest {
        GenerateRequest {
            prompt: prompt.to_owned(),
            max_new_tokens: None,
            max_tokens: None,
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            seed: None,
            stop: Vec::new(),
        }
    }

    #[test]
    fn engine_generates_from_loaded_model() {
        let engine = fixture_engine();

        let prepared = engine
            .prepare(GenerateRequest {
                prompt: "hello".to_owned(),
                max_new_tokens: None,
                max_tokens: None,
                temperature: Some(0.0),
                top_k: None,
                top_p: None,
                repetition_penalty: None,
                seed: None,
                stop: Vec::new(),
            })
            .unwrap();
        let completion = engine.generate_prepared(prepared).unwrap();

        assert_eq!(completion.text, "world");
        assert_eq!(completion.generated_token_ids, vec![2, 3]);
        assert_eq!(completion.finish_reason, FinishReason::EosToken);
    }

    #[test]
    fn engine_rejects_empty_prompt() {
        let engine = fixture_engine();

        let error = engine.prepare(generate_request("   ")).unwrap_err();

        assert!(matches!(error, ServerError::BadRequest(_)));
    }

    #[test]
    fn config_parses_hardening_flags() {
        let config = ServerConfig::parse(
            [
                "--model",
                "model.ferrum",
                "--api-key",
                "secret",
                "--max-body-bytes",
                "1024",
                "--max-prompt-chars",
                "128",
                "--max-stop-sequences",
                "2",
                "--max-stop-chars",
                "16",
                "--request-timeout-ms",
                "250",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();

        assert_eq!(config.hardening.api_key.as_deref(), Some("secret"));
        assert_eq!(config.hardening.max_body_bytes, 1024);
        assert_eq!(config.hardening.max_prompt_chars, 128);
        assert_eq!(config.hardening.max_stop_sequences, 2);
        assert_eq!(config.hardening.max_stop_chars, 16);
        assert_eq!(config.hardening.request_timeout, Duration::from_millis(250));
    }

    #[test]
    fn config_rejects_zero_timeout() {
        let error = ServerConfig::parse(
            ["--model", "model.ferrum", "--request-timeout-ms", "0"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            ServerRunError::InvalidValue {
                flag: "--request-timeout-ms",
                ..
            }
        ));
    }

    #[test]
    fn config_uses_environment_defaults() {
        let config = ServerConfig::parse_with_env(
            std::iter::empty(),
            [
                ("FERRUM_MODEL_PATH", "env-model.ferrum"),
                ("FERRUM_HOST", "0.0.0.0"),
                ("FERRUM_PORT", "8080"),
                ("FERRUM_API_KEY", "env-secret"),
                ("FERRUM_MAX_BODY_BYTES", "2048"),
                ("FERRUM_MAX_PROMPT_CHARS", "256"),
                ("FERRUM_MAX_STOP_SEQUENCES", "3"),
                ("FERRUM_MAX_STOP_CHARS", "32"),
                ("FERRUM_REQUEST_TIMEOUT_MS", "750"),
                ("FERRUM_MAX_ACTIVE_SEQUENCES", "2"),
                ("FERRUM_QUEUE_CAPACITY", "4"),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value.to_owned())),
        )
        .unwrap();

        assert_eq!(config.model_path, PathBuf::from("env-model.ferrum"));
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 8080);
        assert_eq!(config.hardening.api_key.as_deref(), Some("env-secret"));
        assert_eq!(config.hardening.max_body_bytes, 2048);
        assert_eq!(config.hardening.max_prompt_chars, 256);
        assert_eq!(config.hardening.max_stop_sequences, 3);
        assert_eq!(config.hardening.max_stop_chars, 32);
        assert_eq!(config.hardening.request_timeout, Duration::from_millis(750));
        assert_eq!(config.max_active_sequences, 2);
        assert_eq!(config.queue_capacity, 4);
    }

    #[test]
    fn cli_args_override_environment_config() {
        let config = ServerConfig::parse_with_env(
            [
                "--model",
                "cli-model.ferrum",
                "--host",
                "127.0.0.1",
                "--port",
                "5253",
                "--queue-capacity",
                "5",
            ]
            .into_iter()
            .map(str::to_owned),
            [
                ("FERRUM_MODEL_PATH", "env-model.ferrum"),
                ("FERRUM_HOST", "0.0.0.0"),
                ("FERRUM_PORT", "8080"),
                ("FERRUM_QUEUE_CAPACITY", "1"),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value.to_owned())),
        )
        .unwrap();

        assert_eq!(config.model_path, PathBuf::from("cli-model.ferrum"));
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 5253);
        assert_eq!(config.queue_capacity, 5);
    }

    #[test]
    fn environment_config_rejects_invalid_values() {
        let error = ServerConfig::parse_with_env(
            std::iter::empty(),
            [
                ("FERRUM_MODEL_PATH", "model.ferrum"),
                ("FERRUM_PORT", "not-a-port"),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value.to_owned())),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            ServerRunError::InvalidValue {
                flag: "FERRUM_PORT",
                ..
            }
        ));
    }

    #[test]
    fn bearer_auth_is_required_only_when_configured() {
        let mut state = fixture_state();
        let headers = HeaderMap::new();
        require_authorized(&state, &headers).unwrap();

        state.hardening.api_key = Some("secret".to_owned());
        assert!(matches!(
            require_authorized(&state, &headers).unwrap_err(),
            ServerError::Unauthorized
        ));

        let mut headers = HeaderMap::new();
        headers.insert(header::AUTHORIZATION, "Bearer secret".parse().unwrap());
        require_authorized(&state, &headers).unwrap();
    }

    #[test]
    fn request_limits_reject_oversized_prompt_and_stop_sequences() {
        let mut state = fixture_state();
        state.hardening.max_prompt_chars = 4;
        let prompt_error = state
            .validate_request_limits(&generate_request("hello"))
            .unwrap_err();
        assert!(matches!(prompt_error, ServerError::BadRequest(_)));

        state.hardening.max_prompt_chars = 64;
        state.hardening.max_stop_sequences = 1;
        let mut request = generate_request("hello");
        request.stop = vec!["world".to_owned(), "<eos>".to_owned()];
        let stop_count_error = state.validate_request_limits(&request).unwrap_err();
        assert!(matches!(stop_count_error, ServerError::BadRequest(_)));

        state.hardening.max_stop_sequences = 2;
        state.hardening.max_stop_chars = 2;
        let stop_size_error = state.validate_request_limits(&request).unwrap_err();
        assert!(matches!(stop_size_error, ServerError::BadRequest(_)));
    }

    #[test]
    fn state_reports_loaded_model() {
        let state = fixture_state();

        let models = state.models_response();

        assert_eq!(models.object, "list");
        assert_eq!(models.data.len(), 1);
        assert_eq!(models.data[0].id, "tiny-reference");
        assert_eq!(models.data[0].context_length, 4);
    }

    #[test]
    fn prometheus_metrics_escape_labels_and_include_core_series() {
        let metrics = MetricsResponse {
            model: "tiny\"model\\one".to_owned(),
            requests_total: 2,
            requests_active: 1,
            requests_queued: 0,
            requests_rejected_total: 3,
            requests_cancelled_queued_total: 4,
            errors_total: 5,
            prompt_tokens_total: 6,
            generated_tokens_total: 7,
            max_active_sequences: 8,
            queue_capacity: 9,
            auth_required: false,
            max_body_bytes: 10,
            max_prompt_chars: 11,
            max_stop_sequences: 12,
            max_stop_chars: 13,
            request_timeout_ms: 14,
        };

        let text = render_prometheus_metrics(&metrics);

        assert!(text.contains("# TYPE ferrum_requests_total counter"));
        assert!(text.contains("ferrum_requests_active{model=\"tiny\\\"model\\\\one\"} 1"));
        assert!(text.contains("ferrum_queue_length{model=\"tiny\\\"model\\\\one\"} 0"));
        assert!(text.contains("ferrum_request_timeout_ms{model=\"tiny\\\"model\\\\one\"} 14"));
    }

    #[test]
    fn accept_header_can_request_prometheus_metrics() {
        let mut headers = HeaderMap::new();
        assert!(!accepts_prometheus(&headers));

        headers.insert(
            header::ACCEPT,
            "application/json, text/plain".parse().unwrap(),
        );
        assert!(accepts_prometheus(&headers));
    }

    #[test]
    fn engine_tokenizes_and_detokenizes() {
        let engine = fixture_engine();

        let tokens = engine.tokenize("hello world").unwrap();
        let text = engine.detokenize(&tokens).unwrap();

        assert_eq!(tokens, vec![1, 2]);
        assert_eq!(text, "hello world");
    }

    #[test]
    fn chat_request_renders_messages_and_rejects_wrong_model() {
        let request = ChatCompletionRequest {
            model: Some("tiny-reference".to_owned()),
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            }],
            max_new_tokens: None,
            max_tokens: Some(3),
            temperature: Some(0.0),
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            seed: None,
            stop: Vec::new(),
            stream: false,
        };

        let generate = request
            .clone()
            .into_generate_request("tiny-reference")
            .unwrap();
        assert_eq!(generate.prompt, "hello");
        assert_eq!(generate.max_tokens, Some(3));

        let error = request.into_generate_request("other-model").unwrap_err();
        assert!(matches!(error, ServerError::BadRequest(_)));
    }

    #[test]
    fn chat_response_uses_openai_like_shape() {
        let engine = fixture_engine();
        let prepared = engine
            .prepare(GenerateRequest {
                prompt: "hello".to_owned(),
                max_new_tokens: Some(3),
                max_tokens: None,
                temperature: None,
                top_k: None,
                top_p: None,
                repetition_penalty: None,
                seed: None,
                stop: Vec::new(),
            })
            .unwrap();
        let completion = engine.generate_prepared(prepared).unwrap();

        let response = completion.into_chat_response(RequestTimingParts {
            request_id: 7,
            sequence_id: 11,
            queue_wait: Duration::from_millis(1),
            generation: Duration::from_millis(2),
            total: Duration::from_millis(3),
        });

        assert_eq!(response.id, "chatcmpl-7");
        assert_eq!(response.object, "chat.completion");
        assert_eq!(response.choices[0].message.role, "assistant");
        assert_eq!(response.usage.prompt_tokens, 1);
        assert_eq!(response.usage.completion_tokens, 2);
        assert_eq!(response.usage.total_tokens, 3);
    }

    #[test]
    fn sse_events_include_start_token_metrics_and_done() {
        let engine = fixture_engine();
        let prepared = engine
            .prepare(GenerateRequest {
                prompt: "hello".to_owned(),
                max_new_tokens: Some(3),
                max_tokens: None,
                temperature: None,
                top_k: None,
                top_p: None,
                repetition_penalty: None,
                seed: None,
                stop: Vec::new(),
            })
            .unwrap();
        let completion = engine.generate_prepared(prepared).unwrap();

        let events = completion
            .into_sse_events(RequestTimingParts {
                request_id: 7,
                sequence_id: 11,
                queue_wait: Duration::from_millis(1),
                generation: Duration::from_millis(2),
                total: Duration::from_millis(3),
            })
            .unwrap();

        assert_eq!(events.len(), 4);
    }

    #[tokio::test]
    async fn execute_generation_reports_scheduler_ids_and_metrics() {
        let state = fixture_state();

        let (completion, timings) = execute_generation(
            state.clone(),
            GenerateRequest {
                prompt: "hello".to_owned(),
                max_new_tokens: Some(3),
                max_tokens: None,
                temperature: None,
                top_k: None,
                top_p: None,
                repetition_penalty: None,
                seed: None,
                stop: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(completion.text, "world");
        assert_eq!(timings.request_id, 1);
        assert_eq!(timings.sequence_id, 1);

        let metrics = state.metrics_snapshot();
        assert_eq!(metrics.requests_total, 1);
        assert_eq!(metrics.requests_active, 0);
        assert_eq!(metrics.requests_queued, 0);
        assert_eq!(metrics.prompt_tokens_total, 1);
        assert_eq!(metrics.generated_tokens_total, 2);
    }
}
