# Real GGUF Model Testing

Modelos locales descargados para pruebas:

- `models/stories15M-q4_0.gguf`: GGUF pequeno compatible con los tipos actuales
  `F32`, `Q4_0` y `Q8_0`.
- `models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf`: GGUF real de 1.1B que expone
  K-quants en `output.weight`; se usa para validar la ruta `Q6_K`.

Los modelos bajo `models/` estan ignorados por git.

## Ruta file-backed

La ruta GGUF actual evita leer el archivo completo en memoria antes de cargar:

- `GgufFile::read_path` parsea cabecera, metadata y tabla de tensores de forma
  incremental.
- `ferrum-cli run`, `ferrum-cli llama-forward`, `ferrum-bench generation` y
  `ferrum-bench profile-gguf` usan `LlamaGgufLoader::load_path` o
  `load_quantized_path`.
- El loader lee cada tensor desde el archivo por rango, sin mantener una copia
  `Vec<u8>` del GGUF completo.
- `inspect` muestra `tensor_payload_bytes` y `tensor_f32_equivalent_bytes`.
- `profile-gguf` muestra `model_resident_bytes`, que mide los pesos que si
  quedan materializados en RAM tras cargar.
- En la ruta cuantizada Llama, `token_embd.weight` se mantiene Q4_0/Q8_0/Q6_K
  si el GGUF lo trae cuantizado; el forward dequantiza solo las filas de tokens
  usadas.
- En `load_quantized_path`, ese embedding cuantizado queda file-backed; en
  `load_quantized_bytes` sigue residente porque no hay archivo para leer filas.
- En `load_quantized_path`, los lineales MLP `ffn_gate.weight`, `ffn_up.weight`
  y `ffn_down.weight` tambien pueden quedar file-backed cuando el formato del
  GGUF coincide con la cuantizacion solicitada (`Q4_0` con Q4, `Q8_0` con Q8) o
  cuando son `Q6_K`.
- Los MLP file-backed ejecutan matmul con kernels CPU directos sobre bloques
  GGUF crudos para `Q4_0`, `Q8_0` y `Q6_K`; ya no reconstruyen un tensor
  cuantizado intermedio por matmul.
- Cuando la dimension interna esta alineada al bloque del formato, los MLP
  file-backed leen por ventanas de filas de hasta 4 MiB. En dimensiones no
  alineadas se conserva fallback de lectura completa.

Limite actual: atencion, normas y `lm_head` siguen materializados en RAM. Los
MLP file-backed reducen mucho la memoria residente y ya limitan el buffer
temporal de lectura en la ruta alineada. La siguiente frontera es mmap/cache por
bloques o streaming de capas.

## Soporte multi-arquitectura

`inspect` ahora reporta `execution_support` para distinguir modelos ejecutables
de modelos solo inspeccionables. Esto evita que `run`, `llama-forward` y
`profile-gguf` fallen con un error generico del loader Llama cuando el GGUF usa
otra familia.

Qwen35 ya se reconoce como arquitectura conocida, pero aun no es ejecutable. La
ruta actual reporta los bloqueadores esperados: runtime de generacion propio,
kernel recurrente linear-attention/SSM, validacion MRoPE/logits y manejo de
tensores `nextn`.
El planner inicial ya identifica el layout real observado en el modelo
`Qwen3.6-27B-Fable...Q6_K.gguf`:

```text
Qwen35 plan: blocks=65, base_layers=64, hybrid_ssm_layers=48, full_attention_layers=16, fused_attention_layers=48, split_attention_layers=17, nextn_layers=1
Qwen35 metadata: full_attention_interval=4, nextn_predict_layers=1, attention_key_length=256, attention_value_length=256, rope_dimension_count=64, ssm_conv_kernel=4, ssm_state_size=128, ssm_group_count=16, ssm_time_step_rank=48, ssm_inner_size=6144
```

El loader minimo de inventario Qwen35 ya valida ese mismo archivo sin cargar
pesos:

```text
qwen35_inventory:
  file_backed: true
  resident_bytes: 0
  referenced_tensors: 866
  referenced_payload_bytes: 24022708224
```

Tambien existe una primera ruta de forward para una capa Qwen35
`full_attention` con `split_qkv`, probada en fixture F32 pequeno. Esa ruta ya
acepta el layout observado en el modelo real: `attn_q.weight` produce
`query + gate` por cabeza, `attn_k/attn_v` usan `key_length/value_length` y
`attn_output.weight` consume el contexto de valores. Sigue pendiente validar la
forma exacta de MRoPE por secciones contra logits de referencia antes de usarlo
para generacion real.

Para capas hibridas, el runtime ya valida la proyeccion `attn_qkv.weight`,
ejecuta la convolucion causal depthwise con SiLU sobre `ssm_conv1d.weight`,
separa canales `q/k/v`, normaliza `q/k`, ejecuta el scan Gated Delta Net con
estado inicial cero, aplica norm gated con `attn_gate` y proyecta por
`ssm_out.weight`. En el modelo 27B esto corresponde a `q=2048`, `k=2048`,
`v=6144` y `gate=6144`. Sigue pendiente pasar el cache por el loop de
generacion token a token, validar logits contra un runtime de referencia y
conectar el dispatcher de generacion.
El cache recurrente por capa ya existe para la convolucion causal y el estado
SSM; `inspect` reporta `estimated_recurrent_cache_bytes` para estimar ese costo
sin asignar memoria.
El KV cache full-attention tambien existe para capas `split_qkv` y esta cubierto
por una prueba que compara prefill completo contra decode token a token. En el
Qwen35 27B probado, `inspect` reporta 131,072 bytes por token para las 16 capas
full-attention y 157,024,256 bytes para cache runtime con un token, incluyendo
el estado recurrente hibrido.
El dispatcher incremental de capas base tambien esta cubierto: un fixture mixto
hibrido/full-attention compara ejecucion en bloque contra decode token a token
desde `token_ids`, usando los caches correctos por capa y excluyendo `nextn`.
El pipeline final de logits tambien existe en fixture: `token_ids` ->
embeddings file-backed -> capas base -> `output_norm` -> `output.weight` por
chunks -> top-k. Sigue pendiente comparar esos logits contra una referencia real
antes de habilitar generacion Qwen35.
El comando experimental `qwen35-forward` expone ese pipeline para diagnostico en
modelos reales. Por defecto usa `--layer-prefix 0` y `--limit-rows 1024`, asi
que valida embedding, `output_norm` y lm-head parcial sin reservar caches para
las 64 capas base ni leer todo el vocabulario. Para probar computo de capas se
puede subir gradualmente `--layer-prefix N`; los caches recurrentes/KV se
asignan solo para ese prefijo. Tambien acepta `--expect-logit TOKEN=LOGIT`,
`--expect-logits-file PATH`, `--write-logits PATH` y `--reference-tolerance EPS`
para comparar la corrida actual contra logits de referencia copiados desde un
runtime independiente.
`qwen35-generate` usa el mismo pipeline como loop greedy experimental con cache
persistente. Con `--limit-rows` genera contra un vocabulario parcial, util para
smoke barato y medicion; para greedy real se debe usar `--full-vocab`, que en el
Qwen35 27B F16 implica leer 2.54 GB del lm-head por token generado.
Tambien se puede usar `--candidate-tokens` para evaluar solo filas concretas de
`output.weight`; esto no es greedy real, pero permite probar decode/caches con
muy poca E/S cuando se tiene una lista corta de candidatos. En ese modo, las
filas candidatas se leen una sola vez al iniciar el loop y se reutilizan desde
un cache F32 pequeno para los pasos siguientes. `--bootstrap-candidates N`
automatiza la seleccion de candidatos: escanea una vez con `--limit-rows` o
`--full-vocab`, cachea el top-N resultante y continua el decode usando ese
shortlist.
Para un shortlist dinamico con menor E/S por token, `qwen35-lm-index` construye
un indice aproximado del `lm_head`; `qwen35-generate --candidate-index PATH`
usa ese indice para proponer candidatos y luego verifica logits exactos solo
para ese shortlist. El modo recomendado es `--feature-selection norm
--index-quantization q8`: cuesta un segundo pase al construir el indice, pero
en el 27B probado recupera el top exacto con 512 candidatos, baja el indice
8192x256 a 2.14 MiB y solo lee 10 MiB del `lm_head` exacto para 2 tokens.
Para afinar mas agresivamente, `qwen35-index-validate` compara un indice contra
top exacto del `lm_head` y acepta `--index-candidates-list` para barrer varios
presupuestos de shortlist en una sola corrida. Con tokens `[0]`, el perfil
full-vocab de 1 feature Q8 recupero top-1 incluso con 1 candidato y dejo el
indice en 1.24 MiB. Con `--prompt hello --add-bos`, el mismo indice necesito 128
candidatos para recuperar top-1, leyendo 1.31 MiB de filas exactas frente a 2.54
GB del full-vocab exacto. `--feature-selection block-mean` construye leyendo
menos, pero en el perfil full-vocab 32xQ8 no recupero ningun token del top10 con
128 candidatos para ese prompt.
`qwen35-index-sweep` lleva esa validacion a una matriz CSV: acepta varios
`--candidate-index`, varios `--tokens`, varios `--prompt` y archivos de prompts,
calcula el top exacto una vez por entrada y escribe una fila por
entrada/indice/candidatos. La columna `estimated_verified_lm_head_read_bytes`
estima el costo si ese presupuesto se usara solo; `sweep_verified_lm_head_read_bytes`
reporta el costo real de la corrida compartida hasta el maximo de la lista.
`qwen35-index-select` lee ese CSV y recomienda el perfil mas barato que cumple
la tasa minima de recuperacion top-1. El score actual suma memoria residente del
indice y bytes estimados de verificacion exacta, asi que prioriza perfiles que
mantienen calidad con E/S y RAM bajas.
Los lineales Qwen35 de las capas (`attn_*`, `ssm_alpha/beta`, `ssm_out` y
`ffn_*`) ahora se ejecutan por chunks file-backed de 256 filas internas. En
`Q4_0`, `Q8_0` y `Q6_K` alineados usan kernels directos sobre bytes GGUF crudos,
asi que evitan decodificar el peso a F32 antes del matmul. F16/F32 conservan
fallback por chunk decodificado.
Ademas, `qwen35-embed` valida la primera etapa real de ejecucion Qwen35 sin
cargar `token_embd.weight` completo: lee solo las filas de tokens pedidas desde
el GGUF. En el modelo 27B Q6_K probado, cada token lee 4,200 bytes desde disco y
materializa 20,480 bytes F32 de embedding.
`qwen35-lm-head` valida la salida por chunks contra `output.weight` sin cargar
el tensor completo. En el modelo 27B probado, `output.weight` es F16 y el full
vocab requiere leer 2,542,796,800 bytes; con `--limit-rows 1024 --chunk-rows
128` solo lee 10 MiB y el mayor chunk decodificado queda en 2.5 MiB.

Comandos para diagnostico:

```powershell
cargo run -p ferrum-cli -- inspect --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf
cargo run --release -p ferrum-cli -- qwen35-embed --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --preview 4
cargo run --release -p ferrum-cli -- qwen35-lm-head --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --top 5 --chunk-rows 128 --limit-rows 1024
cargo run --release -p ferrum-cli -- qwen35-forward --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --top 5 --chunk-rows 128 --limit-rows 1024 --layer-prefix 0 --threads 4
cargo run --release -p ferrum-cli -- qwen35-forward --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --top 5 --chunk-rows 128 --limit-rows 1024 --layer-prefix 1 --threads 4 --write-logits target\qwen35-layer1-reference.csv
cargo run --release -p ferrum-cli -- qwen35-forward --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --top 5 --chunk-rows 128 --limit-rows 1024 --layer-prefix 1 --threads 4 --expect-logits-file target\qwen35-layer1-reference.csv --reference-tolerance 0.0005
cargo run --release -p ferrum-cli -- qwen35-generate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --max-new-tokens 1 --chunk-rows 128 --limit-rows 1024 --layer-prefix 1 --threads 4
cargo run --release -p ferrum-cli -- qwen35-generate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --max-new-tokens 2 --candidate-tokens 12,220,269,334,518 --layer-prefix 1 --threads 4
cargo run --release -p ferrum-cli -- qwen35-generate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --max-new-tokens 2 --chunk-rows 128 --limit-rows 1024 --bootstrap-candidates 5 --layer-prefix 1 --threads 4
cargo run --release -p ferrum-cli -- qwen35-lm-index --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --out target\qwen35-lm-index-8192x256-norm-q8.fidx --features 256 --feature-selection norm --index-quantization q8 --chunk-rows 128 --limit-rows 8192
cargo run --release -p ferrum-cli -- qwen35-generate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --max-new-tokens 2 --candidate-index target\qwen35-lm-index-8192x256-norm-q8.fidx --layer-prefix 1 --threads 4
cargo run --release -p ferrum-cli -- qwen35-lm-index --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --out target\qwen35-lm-index-fullx1-norm-q8.fidx --features 1 --feature-selection norm --index-quantization q8 --chunk-rows 128 --full-vocab
cargo run --release -p ferrum-cli -- qwen35-index-validate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --candidate-index target\qwen35-lm-index-fullx1-norm-q8.fidx --tokens 0 --top 10 --index-candidates-list 1,4,8,16,32 --chunk-rows 128 --full-vocab --layer-prefix 1 --threads 4
cargo run --release -p ferrum-cli -- qwen35-index-validate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --candidate-index target\qwen35-lm-index-fullx1-norm-q8.fidx --prompt hello --add-bos --top 10 --index-candidates-list 1,4,8,16,32,64,128 --chunk-rows 128 --full-vocab --layer-prefix 1 --threads 4
cargo run --release -p ferrum-cli -- qwen35-index-sweep --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --candidate-index target\qwen35-lm-index-fullx1-norm-q8.fidx --candidate-index target\qwen35-lm-index-fullx32-norm-q8.fidx --candidate-index target\qwen35-lm-index-fullx32-block-q8.fidx --tokens 0 --prompt hello --add-bos --top 10 --index-candidates-list 1,4,8,16,32,64,128 --chunk-rows 128 --full-vocab --layer-prefix 1 --threads 4 --out target\qwen35-index-sweep-smoke.csv
cargo run --release -p ferrum-cli -- qwen35-index-select --sweep target\qwen35-index-sweep-smoke.csv --show 6
cargo run --release -p ferrum-cli -- qwen35-generate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --tokens 0 --max-new-tokens 2 --candidate-index target\qwen35-lm-index-fullx1-norm-q8.fidx --index-candidates 8 --layer-prefix 1 --threads 4
cargo run --release -p ferrum-cli -- qwen35-generate --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --prompt hello --add-bos --max-new-tokens 2 --candidate-index target\qwen35-lm-index-fullx1-norm-q8.fidx --index-candidates 128 --layer-prefix 1 --threads 4
cargo run --release -p ferrum-bench -- profile-gguf --model models\Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-AMD-MTP-Q6_K.gguf --prompt hello --decode-tokens 1 --iterations 1 --warmup 0 --threads 4 --quantizations q4 --add-bos --csv
```

Resultado observado para `qwen35-embed`:

```text
estimated_recurrent_cache_bytes: 156893184
estimated_full_attention_cache_bytes_per_token: 131072
estimated_runtime_cache_bytes_for_one_token: 157024256
token_embedding_tensor: token_embd.weight [5120, 248320] Q6_K
token_embedding_internal_shape: [248320, 5120]
disk_read_bytes: 4200
resident_embedding_bytes: 20480
embedding_shape: [1, 5120]
embedding_checksum: e6f60b0f486fef13
```

Resultado observado para `qwen35-lm-head` con 1024 filas:

```text
output_tensor: output.weight F16
output_internal_shape: [248320, 5120]
processed_rows: 1024
disk_read_bytes: 10485760
max_raw_chunk_bytes: 1310720
max_decoded_chunk_bytes: 2621440
top_logits:
  token_id=118 logit=0.056610
  token_id=911 logit=0.051598
```

Resultado esperado para `qwen35-forward --layer-prefix 0 --limit-rows 1024`:

```text
layer_prefix: 0
base_layers: 64
estimated_cache_bytes: 0
allocated_cache_bytes: 0
hidden_shape: [1, 5120]
hidden_checksum: e6f60b0f486fef13
normalized_hidden_checksum: b033a81b782ed54e
processed_rows: 1024
disk_read_bytes: 10485760
top_logits:
  token_id=118 logit=7.619141
  token_id=911 logit=6.960595
```

Resultado observado para `qwen35-forward --layer-prefix 1 --limit-rows 1024`:

```text
layer_prefix: 1
elapsed_wall_time: 8.2s
estimated_cache_bytes: 3268608
allocated_cache_bytes: 3268608
hidden_checksum: bc768eede02e292b
normalized_hidden_checksum: cba6a2b731ce7902
processed_rows: 1024
disk_read_bytes: 10485760
top_logits:
  token_id=220 logit=5.796144
  token_id=269 logit=5.498411
  token_id=518 logit=5.377279
  token_id=12 logit=5.097236
  token_id=334 logit=4.999266
reference_logits_file: target\qwen35-layer1-reference.csv
reference_logits:
  token_id=220 expected=5.796144 actual=5.796144 abs_diff=0.000000 tolerance=0.000500
  token_id=269 expected=5.498411 actual=5.498411 abs_diff=0.000000 tolerance=0.000500
  token_id=518 expected=5.377279 actual=5.377279 abs_diff=0.000000 tolerance=0.000500
  token_id=12 expected=5.097236 actual=5.097236 abs_diff=0.000000 tolerance=0.000500
  token_id=334 expected=4.999266 actual=4.999266 abs_diff=0.000000 tolerance=0.000500
reference_validation: passed
```

Resultado observado para `qwen35-generate --layer-prefix 1 --limit-rows 1024
--max-new-tokens 1`:

```text
mode: experimental_qwen35_greedy
partial_vocab: true
prompt_tokens: 1
generated_tokens: [220]
final_seq_len: 2
estimated_cache_bytes: 3268608
allocated_cache_bytes: 3268608
total_lm_head_read_bytes: 10485760
```

Resultado observado para `qwen35-generate --layer-prefix 1 --candidate-tokens
12,220,269,334,518 --max-new-tokens 2`:

```text
mode: experimental_qwen35_greedy
partial_vocab: true
candidate_tokens: [12, 220, 269, 334, 518]
candidate_lm_head_cache_bytes: 102400
generated_tokens: [220, 220]
final_seq_len: 3
estimated_cache_bytes: 3268608
allocated_cache_bytes: 3268608
total_lm_head_read_bytes: 51200
```

Resultado observado para `qwen35-generate --layer-prefix 1 --limit-rows 1024
--bootstrap-candidates 5 --max-new-tokens 2`:

```text
mode: experimental_qwen35_greedy
partial_vocab: true
bootstrap_candidate_count: 5
bootstrap_candidate_tokens: [220, 269, 518, 12, 334]
candidate_lm_head_cache_bytes: 102400
prompt_tokens: 1
generated_tokens: [220, 220]
final_seq_len: 3
estimated_cache_bytes: 3268608
allocated_cache_bytes: 3268608
total_lm_head_read_bytes: 10536960
```

Resultado observado para `qwen35-lm-index --limit-rows 8192 --features 256
--feature-selection norm --index-quantization q8`:

```text
output_index_path: target\qwen35-lm-index-8192x256-norm-q8.fidx
vocab_size: 248320
indexed_rows: 8192
hidden_size: 5120
feature_count: 256
feature_selection: norm
index_quantization: q8
resident_index_bytes: 2136064
source_lm_head_read_bytes: 167772160
max_raw_chunk_bytes: 1310720
max_decoded_chunk_bytes: 2621440
```

Resultado observado para `qwen35-generate --candidate-index
target\qwen35-lm-index-8192x256-norm-q8.fidx --max-new-tokens 2`:

```text
mode: experimental_qwen35_greedy
partial_vocab: true
candidate_index_rows: 8192
candidate_index_features: 256
candidate_index_quantization: q8
candidate_index_resident_bytes: 2136064
index_candidate_count: 512
prompt_tokens: 1
generated_tokens: [220, 198]
final_seq_len: 3
estimated_cache_bytes: 3268608
allocated_cache_bytes: 3268608
total_lm_head_read_bytes: 10485760
generated_text: Ċ
```

Resultado observado para perfil full-vocab ultra-low `--features 1
--feature-selection norm --index-quantization q8`:

```text
output_index_path: target\qwen35-lm-index-fullx1-norm-q8.fidx
indexed_rows: 248320
feature_count: 1
index_quantization: q8
resident_index_bytes: 1241624
source_lm_head_read_bytes: 5085593600
```

Validacion exacta full-vocab del mismo perfil con `qwen35-index-validate
--tokens 0 --index-candidates-list 1,4,8,16,32`:

```text
candidate_index_rows: 248320
candidate_index_features: 1
candidate_index_quantization: q8
candidate_index_resident_bytes: 1241624
exact_processed_rows: 248320
exact_lm_head_read_bytes: 2542796800
verified_lm_head_read_bytes: 327680
verified_candidate_cache_rows: 32
recovered_top1: true
recovered_exact_top_count: 3
candidate_sweep:
  index_candidates=1 effective_candidates=1 recovered_top1=true recovered_exact_top_count=1 verified_top1_token_id=220 verified_top1_logit=5.796144
  index_candidates=4 effective_candidates=4 recovered_top1=true recovered_exact_top_count=2 verified_top1_token_id=220 verified_top1_logit=5.796144
  index_candidates=8 effective_candidates=8 recovered_top1=true recovered_exact_top_count=2 verified_top1_token_id=220 verified_top1_logit=5.796144
  index_candidates=16 effective_candidates=16 recovered_top1=true recovered_exact_top_count=3 verified_top1_token_id=220 verified_top1_logit=5.796144
  index_candidates=32 effective_candidates=32 recovered_top1=true recovered_exact_top_count=3 verified_top1_token_id=220 verified_top1_logit=5.796144
```

Validacion exacta full-vocab del mismo indice con `--prompt hello --add-bos`:

```text
tokens: [248044, 14556]
exact_lm_head_read_bytes: 2542796800
verified_lm_head_read_bytes: 1310720
verified_candidate_cache_rows: 128
recovered_top1: true
recovered_exact_top_count: 6
candidate_sweep:
  index_candidates=1 effective_candidates=1 recovered_top1=false recovered_exact_top_count=0 verified_top1_token_id=220 verified_top1_logit=3.386567
  index_candidates=4 effective_candidates=4 recovered_top1=false recovered_exact_top_count=0 verified_top1_token_id=13 verified_top1_logit=4.715038
  index_candidates=8 effective_candidates=8 recovered_top1=false recovered_exact_top_count=2 verified_top1_token_id=14 verified_top1_logit=5.881960
  index_candidates=16 effective_candidates=16 recovered_top1=false recovered_exact_top_count=4 verified_top1_token_id=14 verified_top1_logit=5.881960
  index_candidates=32 effective_candidates=32 recovered_top1=false recovered_exact_top_count=5 verified_top1_token_id=14 verified_top1_logit=5.881960
  index_candidates=64 effective_candidates=64 recovered_top1=false recovered_exact_top_count=5 verified_top1_token_id=14 verified_top1_logit=5.881960
  index_candidates=128 effective_candidates=128 recovered_top1=true recovered_exact_top_count=6 verified_top1_token_id=515 verified_top1_logit=6.015131
```

Smoke CSV observado con `qwen35-index-sweep` sobre dos entradas y tres indices:

```text
output_path: target\qwen35-index-sweep-smoke.csv
rows: 42
tokens[0], fullx1 norm q8: top1 recuperado desde 1 candidato
tokens[0], fullx32 norm q8: top1 recuperado desde 1 candidato
tokens[0], fullx32 block q8: top1 no recuperado con 128 candidatos
prompt hello, fullx1 norm q8: top1 recuperado con 128 candidatos
prompt hello, fullx32 norm q8: top1 recuperado con 128 candidatos
prompt hello, fullx32 block q8: top1 no recuperado con 128 candidatos
estimated_verified_lm_head_read_bytes: 10240 bytes por candidato F16
sweep_verified_lm_head_read_bytes: 1310720 bytes por entrada/indice para max=128
```

Generacion observada con ese indice, tokens `[0]` e `--index-candidates 8`:

```text
generated_tokens: [220, 198]
total_lm_head_read_bytes: 163840
generated_text: ÄŠ
```

Generacion observada con el mismo indice, `--prompt hello --add-bos` e
`--index-candidates 128`:

```text
generated_tokens: [515, 14]
total_lm_head_read_bytes: 2621440
generated_text: âĢĻ/
```

Comparacion negativa con `--feature-selection block-mean --index-quantization q8`
en full-vocab 32 features para `--prompt hello --add-bos`:

```text
feature_selection: block-mean
feature_count: 32
resident_index_bytes: 8940288
source_lm_head_read_bytes: 2542796800
index_candidate_count=128 -> recovered_top1: false, recovered_exact_top_count: 0
```

## Smoke compatible

```powershell
cargo run -p ferrum-cli -- inspect --model models\stories15M-q4_0.gguf
cargo run -p ferrum-cli -- llama-forward --model models\stories15M-q4_0.gguf --prompt hello --add-bos --top 8 --threads 1
cargo run -p ferrum-cli -- run --model models\stories15M-q4_0.gguf --prompt "Once upon a time" --add-bos --max-new-tokens 8 --temperature 0.0 --threads 1
cargo run -p ferrum-cli -- run --model models\stories15M-q4_0.gguf --prompt "Once upon a time" --add-bos --max-new-tokens 8 --temperature 0.0 --threads 1 --quantization q4
cargo run -p ferrum-cli -- run --model models\stories15M-q4_0.gguf --prompt "Once upon a time" --add-bos --max-new-tokens 8 --temperature 0.0 --threads 1 --quantization q8
```

Benchmark corto:

```powershell
cargo run -p ferrum-bench -- generation --model models\stories15M-q4_0.gguf --prompt "Once upon a time" --max-new-tokens 4 --iterations 1 --warmup 0 --threads 1 --quantizations f32,q4,q8 --add-bos --csv
```

Resultado observado en debug build:

```text
model_kind,model_name,quantization,threads,iterations,prompt_tokens,generated_tokens,elapsed_ms,tokens_per_second
gguf,stories15M-q4_0.gguf,f32,1,1,5,4,1211.063,3.303
gguf,stories15M-q4_0.gguf,q4,1,1,5,4,2815.002,1.421
gguf,stories15M-q4_0.gguf,q8,1,1,5,4,1309.540,3.055
```

## Smoke Q6_K

`tinyllama-1.1b-chat-v1.0.Q4_0.gguf` contiene:

```text
output.weight [2048, 32000] Q6_K
```

Comandos recomendados:

```powershell
cargo run -p ferrum-cli -- inspect --model models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf
cargo run -p ferrum-cli -- run --model models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf --prompt hello --add-bos --max-new-tokens 1 --temperature 0.0 --threads 1 --quantization q4
cargo run --release -p ferrum-bench -- generation --model models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf --prompt hello --max-new-tokens 1 --iterations 1 --warmup 0 --threads 1 --quantizations q4 --add-bos --csv
cargo run --release -p ferrum-bench -- generation --model models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf --prompt hello --max-new-tokens 1 --iterations 1 --warmup 0 --threads 4 --quantizations q4 --add-bos --csv
cargo run --release -p ferrum-bench -- profile-gguf --model models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf --prompt hello --decode-tokens 1 --iterations 1 --threads 1,4 --quantizations q4 --add-bos --csv
cargo run --release -p ferrum-bench -- profile-gguf --model models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf --prompt hello --decode-tokens 1 --iterations 1 --threads 4 --quantizations q8 --add-bos --csv
```

Resultado observado en debug build para el segundo comando: `rin`.

`inspect` sobre TinyLlama Q4 reporta:

```text
tensor_payload_bytes: 635990016
tensor_payload_mb: 606.527
tensor_f32_equivalent_bytes: 4400193536
tensor_f32_equivalent_mb: 4196.352
```

Perfil minimo observado en debug build con embedding cuantizado file-backed:

```text
model_name,quantization,threads,prompt_tokens,decode_tokens,file_bytes,model_resident_bytes
tinyllama-1.1b-chat-v1.0.Q4_0.gguf,q4,4,1,1,637699456,659681280
```

Perfil minimo observado en debug build con embedding, MLP lineales file-backed
y kernels directos GGUF:

```text
model_name,quantization,threads,prompt_tokens,decode_tokens,file_bytes,model_resident_bytes
tinyllama-1.1b-chat-v1.0.Q4_0.gguf,q4,4,2,1,637699456,183889920
```

Resultado observado en release build:

```text
model_kind,model_name,quantization,threads,iterations,prompt_tokens,generated_tokens,elapsed_ms,tokens_per_second
gguf,tinyllama-1.1b-chat-v1.0.Q4_0.gguf,q4,1,1,2,1,3826.033,0.261
gguf,tinyllama-1.1b-chat-v1.0.Q4_0.gguf,q4,4,1,2,1,1147.919,0.871
```

Perfil externo observado en release build:

```text
model_name,quantization,threads,iterations,prompt_tokens,decode_tokens,file_bytes,file_read_ms,gguf_parse_ms,tokenizer_ms,model_load_ms,cache_alloc_ms,prefill_ms,decode_ms_per_token,kv_cache_allocated_bytes,kv_cache_used_bytes,final_seq_len,checksum
tinyllama-1.1b-chat-v1.0.Q4_0.gguf,q4,1,1,2,1,637699456,252.574,7.355,10.603,900.294,0.194,3790.502,1901.713,92274688,135168,3,-26.296928
tinyllama-1.1b-chat-v1.0.Q4_0.gguf,q4,4,1,2,1,637699456,252.574,7.355,10.603,900.294,0.176,1114.743,571.698,92274688,135168,3,-26.296928
tinyllama-1.1b-chat-v1.0.Q4_0.gguf,q8,4,1,2,1,637699456,133.826,6.739,9.319,30957.750,0.212,988.982,506.413,92274688,135168,3,-26.305534
```

Perfil interno observado en release build, 4 threads:

```text
quantization,profile_total_ms,qkv_matmul_ms,attention_output_ms,mlp_gate_up_ms,mlp_down_ms,lm_head_ms
q4,1712.198,205.201,137.839,752.787,393.958,218.282
q8,1450.851,166.968,118.031,602.473,308.803,250.404
```

Nota: `Q6_K` esta soportado como dequantizacion a F32 para carga general y como
matmul CPU nativo para pesos lineales cuantizados cargados desde GGUF. En este
modelo, `--quantization q4` conserva `output.weight` como `Q6_K` nativo y usa
Q4 directo para los demas pesos compatibles. Con MLP file-backed, la memoria
residente baja de ~660 MB a ~184 MB. Los kernels directos redujeron el perfil
debug minimo de ~47.7s a ~19.9s:

```text
quantization,profile_total_ms,mlp_gate_up_ms,mlp_down_ms,lm_head_ms
q4,19921.689,7152.926,3638.479,4775.647
```

En release, el mismo perfil minimo queda de nuevo en el rango practico, pero con
la RAM residente baja:

```text
quantization,profile_total_ms,mlp_gate_up_ms,mlp_down_ms,lm_head_ms,model_resident_bytes
q4,1674.782,697.580,351.486,258.424,183889920
```

Con ventanas de filas de 4 MiB, el mismo perfil release mantiene la memoria
residente y reduce el pico temporal de lectura MLP. El costo observado fue
moderado:

```text
quantization,profile_total_ms,mlp_gate_up_ms,mlp_down_ms,lm_head_ms,model_resident_bytes
q4,1799.595,762.618,386.004,271.512,183889920
```

El siguiente afinamiento de mayor impacto es evitar lecturas repetidas desde
archivo con mmap o cache LRU de bloques calientes.
