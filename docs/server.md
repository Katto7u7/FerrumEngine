# Ferrum Server

`ferrum-server` carga un modelo una sola vez y expone generacion HTTP con
health checks, cola limitada, autenticacion opcional y metricas.

## Inicio rapido

```powershell
cargo run -p ferrum-server -- --model tests/fixtures/tiny_v1.ferrum --host 127.0.0.1 --port 5253
```

Smoke local:

```powershell
cargo build -p ferrum-server
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools\smoke-server.ps1 -Port 5263
```

## Docker

La imagen compila solo `ferrum-server`. Los modelos se montan como volumen en
`/models`; no se copian dentro de la imagen.

Build local:

```powershell
docker build -t ferrum-server:local .
```

El Dockerfile usa `RUST_VERSION=1.92.0` por defecto. Para cambiarlo:

```powershell
docker build --build-arg RUST_VERSION=1.92.0 -t ferrum-server:local .
```

Run con el fixture Tiny:

```powershell
docker run --rm -p 5253:5253 `
  -e FERRUM_MODEL_PATH=/models/tiny_v1.ferrum `
  -v ${PWD}\tests\fixtures:/models:ro `
  ferrum-server:local
```

Compose de demo:

```powershell
docker compose up --build
```

Para usar otro modelo compatible con `ferrum-server`, monta tu directorio de
modelos en `/models` y cambia `FERRUM_MODEL_PATH`:

```powershell
docker run --rm -p 5253:5253 `
  -e FERRUM_MODEL_PATH=/models/model.ferrum `
  -v C:\models:/models:ro `
  ferrum-server:local
```

## Endpoints

- `GET /health`: estado basico del proceso.
- `GET /ready`: readiness del modelo cargado.
- `GET /metrics`: JSON por defecto; Prometheus si `Accept: text/plain`.
- `GET /metrics/prometheus`: metricas Prometheus.
- `GET /v1/models`: modelo cargado.
- `POST /generate`: generacion JSON.
- `POST /generate/stream`: generacion SSE.
- `POST /v1/completions`: alias compatible con completions.
- `POST /v1/chat/completions`: chat completions JSON o SSE con `stream: true`.
- `POST /tokenize`: texto a ids.
- `POST /detokenize`: ids a texto.

## Configuracion

Prioridad: defaults, variables de entorno, argumentos CLI.

| CLI | Env | Default |
| --- | --- | --- |
| `--model PATH` | `FERRUM_MODEL_PATH` o `FERRUM_MODEL` | requerido |
| `--host HOST` | `FERRUM_HOST` | `127.0.0.1` |
| `--port PORT` | `FERRUM_PORT` | `5253` |
| `--api-key KEY` | `FERRUM_API_KEY` | sin auth |
| `--max-body-bytes N` | `FERRUM_MAX_BODY_BYTES` | `65536` |
| `--max-prompt-chars N` | `FERRUM_MAX_PROMPT_CHARS` | `16384` |
| `--max-stop-sequences N` | `FERRUM_MAX_STOP_SEQUENCES` | `8` |
| `--max-stop-chars N` | `FERRUM_MAX_STOP_CHARS` | `256` |
| `--request-timeout-ms N` | `FERRUM_REQUEST_TIMEOUT_MS` | `30000` |
| `--max-active-sequences N` | `FERRUM_MAX_ACTIVE_SEQUENCES` | `1` |
| `--queue-capacity N` | `FERRUM_QUEUE_CAPACITY` | `1` |

Ejemplo con env vars:

```powershell
$env:FERRUM_MODEL_PATH = "tests\fixtures\tiny_v1.ferrum"
$env:FERRUM_HOST = "0.0.0.0"
$env:FERRUM_PORT = "5253"
$env:FERRUM_API_KEY = "change-me"
cargo run -p ferrum-server
```

Cuando `FERRUM_API_KEY` o `--api-key` esta configurado, las rutas protegidas
requieren `Authorization: Bearer <token>`. `GET /health` y `GET /ready` quedan
sin autenticacion para probes de infraestructura.

## Metricas Prometheus

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:5253/metrics/prometheus -UseBasicParsing
```

Series principales:

- `ferrum_requests_total`
- `ferrum_errors_total`
- `ferrum_prompt_tokens_total`
- `ferrum_generated_tokens_total`
- `ferrum_requests_rejected_total`
- `ferrum_requests_cancelled_queued_total`
- `ferrum_requests_active`
- `ferrum_queue_length`
- `ferrum_max_active_sequences`
- `ferrum_queue_capacity`
- `ferrum_request_timeout_ms`
