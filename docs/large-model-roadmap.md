# Large Model Roadmap

Objetivo: permitir experimentar con modelos GGUF grandes (+50B) en equipos con
poca RAM, aceptando que el modo de bajo recurso extremo prioriza capacidad sobre
velocidad.

## Estado actual

- Parser GGUF incremental: `GgufFile::read_path` ya no requiere cargar todo el
  archivo para inspeccionar metadata y tensores.
- Loader file-backed inicial: `LlamaGgufLoader::load_path` y
  `load_quantized_path` leen cada tensor por rango desde archivo.
- CLI y benchmark ya usan la ruta por path para GGUF.
- Q4_0, Q6_K y Q8_0 estan soportados; Q6_K tiene matmul CPU nativo para pesos
  lineales cargados desde GGUF.
- `inspect` reporta payload GGUF y equivalente F32 sin cargar pesos.
- `profile-gguf` reporta `model_resident_bytes`, la memoria logica de pesos
  materializados despues de la carga.
- La ruta Llama cuantizada conserva `token_embd.weight` como embedding
  Q4_0/Q8_0/Q6_K cuando el GGUF lo trae cuantizado, y dequantiza solo las filas
  de tokens usadas.
- `load_quantized_path` mantiene `token_embd.weight` file-backed cuando el GGUF
  lo trae en Q4_0/Q8_0/Q6_K; `load_quantized_bytes` conserva la ruta residente.
- `load_quantized_path` tambien puede mantener los lineales MLP
  `ffn_gate.weight`, `ffn_up.weight` y `ffn_down.weight` file-backed cuando el
  GGUF trae el tensor en un formato nativo compatible (`Q4_0`, `Q8_0`, `Q6_K`).
- Los MLP file-backed usan kernels CPU directos sobre bloques GGUF crudos para
  `Q4_0`, `Q8_0` y `Q6_K`, sin reconstruir `Q4Tensor`/`Q8Tensor`/`Q6KTensor`
  completos en cada matmul.
- Los MLP file-backed alineados a bloque ya leen por ventanas de filas de hasta
  4 MiB, reduciendo la memoria temporal de matmul. Si una dimension no queda
  alineada al bloque del formato, se usa fallback de lectura completa para
  conservar exactitud.
- Hay una primera capa de soporte multi-arquitectura: `inspect` clasifica si un
  GGUF es ejecutable por el runtime actual o si solo es inspeccionable, y
  reporta bloqueadores por familia. `qwen35` ya se reconoce como arquitectura
  conocida.
- Qwen35 ya tiene un planner inicial en `ferrum-model`: agrupa capas por layout
  (`fused_qkv`, `split_qkv`), detecta bloques hibridos SSM, cuenta capas
  auxiliares `nextn` y reporta tensores faltantes antes de intentar ejecutar.
- Qwen35 ya tiene un loader minimo de inventario: abre el GGUF por path,
  valida el planner y crea referencias file-backed por capa sin materializar
  pesos. En el modelo Qwen35 27B probado referencia 866 tensores con
  `resident_bytes=0`.
- Qwen35 tiene una primera ruta de forward acotada para capas
  `full_attention` con layout `split_qkv`. Esta ruta lee pesos desde el
  inventario file-backed, ejecuta RMS norm, q/k norm por cabeza, RoPE, atencion
  causal agrupada y MLP SwiGLU. Esta cubierta con fixtures F32 pequenos y
  ya acepta el layout real `query + gate` donde `attn_q.weight` produce mas
  ancho que `attn_k/attn_v` y `attn_output.weight` consume solo el contexto de
  valores.
- Qwen35 tambien mapea la proyeccion hibrida `attn_qkv.weight`/`attn_gate.weight`:
  calcula las formas SSM desde metadata (`state_size`, `group_count`,
  `time_step_rank`, `inner_size`), valida tensores reales, ejecuta la
  convolucion causal depthwise con SiLU sobre `ssm_conv1d.weight` y separa los
  canales `q/k/v` sin materializar el GGUF completo.
- Qwen35 ya tiene una ruta de forward hibrida acotada para una capa
  `hybrid_ssm_attention`: ejecuta proyeccion fused-QKV, convolucion causal,
  normalizacion L2 de `q/k`, scan Gated Delta Net con estado inicial cero,
  norm gated, `ssm_out`, residual y MLP. Sigue pendiente integrarla al runtime
  de generacion con cache recurrente y validarla contra logits de referencia.
- Qwen35 ya tiene cache recurrente por capa hibrida para la convolucion causal
  y el estado SSM. `inspect` reporta una estimacion de bytes del cache sin
  asignarlo; en el Qwen35 27B probado el inventario sigue file-backed y la RAM
  nueva esperada para estado recurrente queda separada de los pesos.
- Qwen35 ya tiene KV cache para capas `full_attention` con layout `split_qkv` y
  una ruta incremental que coincide con el prefill completo en fixtures F32. En
  el Qwen35 27B probado, las 16 capas full-attention requieren 131,072 bytes por
  token para KV cache F32.
- Qwen35 ya tiene dispatcher incremental de capas base: parte de embeddings o
  `hidden`, recorre `base_layer_count`, despacha automaticamente capas hibridas
  por `forward_linear_attention_layer_with_cache` y capas full-attention por
  `forward_full_attention_layer_with_cache`, y excluye capas `nextn`. Esta
  cubierto por un fixture mixto que compara bloque completo contra decode token
  a token desde `token_ids`.
- Qwen35 ya tiene pipeline de top logits desde tokens: embeddings file-backed,
  dispatcher de capas base, `output_norm` y `output.weight` por chunks. Esta
  cubierto por un fixture F32 de cero capas que valida normalizacion final,
  chunks de lm-head, top-k y conteo de bytes leidos.
- Qwen35 ya puede ejecutar ese pipeline como diagnostico experimental con
  `qwen35-forward`. Por seguridad corre con `--layer-prefix 0` y
  `--limit-rows 1024` por defecto; permite subir capas gradualmente con
  `--layer-prefix N` y solo lee el vocabulario completo cuando se pide
  `--full-vocab`. Tambien acepta `--expect-logit TOKEN=LOGIT`,
  `--expect-logits-file PATH`, `--write-logits PATH` y
  `--reference-tolerance EPS` para convertir una corrida contra logits de
  referencia externos en una validacion automatica.
- Qwen35 ya tiene un loop greedy experimental en `qwen35-generate`: usa cache
  persistente, hace prefill del prompt y luego decode token a token. Con
  `--limit-rows` genera sobre vocabulario parcial para smoke barato; para una
  seleccion greedy real debe usarse `--full-vocab`, que lee todo `output.weight`
  en cada paso.
- `qwen35-generate` tambien acepta `--candidate-tokens`, que evalua solo esas
  filas de `output.weight`. Esto no es greedy real salvo que el conjunto de
  candidatos contenga el verdadero ganador, pero permite medir decode/caches con
  E/S de decenas de KB en vez de MiB/GB. Las filas candidatas se leen una vez al
  iniciar el loop y quedan cacheadas como F32 para los pasos siguientes.
- `qwen35-generate --bootstrap-candidates N` ya automatiza ese flujo: hace un
  primer escaneo top-N con `--limit-rows` o `--full-vocab`, cachea esas filas del
  `lm_head` y continua el decode contra el shortlist cacheado. Esto reduce el
  costo de varios pasos cuando no se quiere elegir candidatos manualmente.
- `qwen35-lm-index` construye un indice aproximado compacto del `lm_head`.
  Por default usa seleccion `norm`, que en el Qwen35 27B probado recupera el
  mismo primer shortlist exacto con `--index-candidates 512` y solo 10 MiB de
  lectura del `lm_head` para 2 tokens. El indice se guarda Q8 por default; el
  caso 8192x256 bajo de 8.39 MiB F32 a 2.14 MiB Q8 sin cambiar el resultado
  observado. Tambien acepta `--feature-selection spaced|norm|block-mean` y
  `--index-quantization f32|q8`: `block-mean` construye leyendo menos, pero
  requiere mas candidatos exactos para mantener calidad.
  `qwen35-generate --candidate-index PATH` usa ese indice para proponer
  candidatos baratos en cada paso y luego verifica logits exactos solo para ese
  shortlist.
- `qwen35-index-validate` compara un indice candidato contra logits exactos del
  `lm_head` para un prompt/tokens y reporta `recovered_top1`. Tambien acepta
  `--index-candidates-list` para barrer varios presupuestos de shortlist con una
  sola lectura exacta maxima de candidatos. Esto permite afinar perfiles
  ultra-bajos: full-vocab con 1 feature Q8 queda en 1.24 MiB residentes y, en
  las muestras actuales, recupero top-1 con 1 candidato para tokens `[0]` y con
  128 candidatos para `--prompt hello --add-bos`. Esa diferencia confirma que
  los defaults agresivos deben salir de una matriz de prompts, no de una sola
  corrida.
- `qwen35-index-sweep` ya automatiza esa matriz: acepta varios indices
  candidatos, varios prompts/tokens y archivos de prompts, calcula logits
  exactos una vez por entrada y emite CSV con recuperacion top-1/top-k,
  memoria residente del indice y bytes estimados de verificacion exacta por
  presupuesto.
- Los caches Qwen35 ahora se pueden crear por prefijo de capas, de modo que las
  pruebas parciales no reservan estado recurrente/KV para capas que aun no se
  van a ejecutar.
- Los lineales de capa Qwen35 (`attn_*`, `ssm_alpha/beta`, `ssm_out` y
  `ffn_*`) ya usan matmul file-backed por chunks de filas internas. Para
  `Q4_0`, `Q8_0` y `Q6_K` usan kernels directos sobre bytes GGUF crudos cuando
  la anchura interna esta alineada al bloque; F16/F32 y casos no alineados
  conservan fallback por chunk decodificado.
- Qwen35 ya puede leer `token_embd.weight` por filas desde el GGUF. El comando
  `qwen35-embed` valida tokens reales sin expandir el embedding completo; en el
  Qwen35 27B Q6_K probado cada token lee 4,200 bytes desde disco y materializa
  20,480 bytes F32.
- Qwen35 ya puede proyectar contra `output.weight` por chunks y conservar solo
  top-k logits. El comando `qwen35-lm-head` valida esta ruta; en el Qwen35 27B
  F16 probado, un smoke de 1024 filas lee 10 MiB y limita el chunk decodificado
  a 2.5 MiB. El full vocab sigue leyendo 2.54 GB por paso si no se cachea; el
  modo `--candidate-tokens` ya cachea solo las filas seleccionadas y
  `--bootstrap-candidates` puede derivarlas de un escaneo inicial. El indice
  aproximado permite evitar ese escaneo por token y pagar solo el shortlist
  exacto; el default de generacion con indice es 512 candidatos.

## Limites actuales

- En la ruta Llama, varios tensores de atencion, normas y `lm_head` todavia
  quedan residentes. En Qwen35, embeddings, lineales de capa y lm-head ya tienen
  lectura file-backed por filas/chunks; las normas y pesos pequenos siguen
  materializandose temporalmente.
- `token_embd.weight` ya no se expande a F32 en la ruta cuantizada y ya puede
  quedar file-backed cuando se carga desde path.
- Los lineales MLP Llama y lineales de capa Qwen35 file-backed reducen mucho la
  RAM residente, evitan el parseo intermedio y limitan la lectura temporal en
  la ruta alineada. Todavia no hay mmap ni cache de bloques reutilizable.
- El KV cache ya tiene modo paginado, pero no compresion cuantizada.
- La ejecucion real todavia esta limitada a arquitecturas compatibles con el
  runtime Llama. Familias como Qwen35 necesitan un adaptador propio para sus
  tensores, plan de bloques y kernels especificos.
- Qwen35 ya tiene entrada de tokens file-backed, dispatcher de capas base,
  `output_norm`, salida top-k por chunks/candidatos cacheados, diagnostico
  `qwen35-forward` con import/export CSV de logits de referencia y loop greedy
  experimental `qwen35-generate` con prefijo de capas e indice aproximado de
  candidatos. `qwen35-index-sweep` ya permite medir perfiles candidatos contra
  una matriz de prompts. Todavia falta convertirlo en runtime de generacion
  validado, con manejo de `nextn` y una suite de logits capturada desde un
  runtime independiente.

## Fases siguientes

1. Tensores cuantizados file-backed.
   Ya existe una primera version para embeddings y lineales MLP Llama, con
   kernels directos y ventanas de filas para MLP. Qwen35 ya usa kernels crudos
   directos para lineales `Q4_0`, `Q8_0` y `Q6_K` alineados. Falta reemplazar
   lecturas repetidas con mmap/cache de bloques y optimizar F16/F32.

2. Embeddings y `lm_head` de baja memoria.
   `token_embd.weight` ya evita expansion F32 completa y es file-backed en
   `load_quantized_path`. Falta cache opcional de filas calientes y revisar
   `lm_head`, especialmente cuando no exista `output.weight`.

3. Streaming por capas.
   Cargar una ventana pequena de capas, ejecutar, liberar y continuar. Esto
   permite correr modelos enormes con RAM baja a costa de mucha E/S.

4. KV cache comprimido.
   Agregar KV cache Q8/Q4 o pages descargables para contextos largos.

5. Politicas de memoria.
   Exponer flags de modo `resident`, `lazy`, `streaming` y limites de MB para
   que el runtime decida que conservar en RAM.

6. Validacion con modelo grande.
   Probar primero 7B/13B, luego 30B, y finalmente +50B con quant Q4/K-quants.
   Medir pico de RAM, E/S, tokens/s y degradacion por modo.

7. Adaptadores multi-arquitectura.
   Convertir el loader Llama en un dispatcher por arquitectura. La primera meta
   es Qwen35: mapear bloques mixtos atencion/SSM, soportar QKV fusionado,
   q/k norm, attention gates y decidir si `nextn` se ignora de forma segura o
   se implementa.

8. Loader Qwen35 minimo.
   Completado como inventario file-backed. Falta convertir esas referencias en
   operaciones de forward.

9. Forward Qwen35 incremental.
   La primera capa full-attention split ya existe como ruta guardada y ya
   maneja el split `query + gate` observado en el Qwen35 27B. La proyeccion
   fused-QKV de capas hibridas, su convolucion causal, el scan SSM zero-state,
   la salida `ssm_out`, el MLP y el cache recurrente por capa ya estan mapeados
   y probados con fixtures F32. El KV cache full-attention incremental ya
   coincide con prefill completo en fixtures F32. El dispatcher de capas base ya
   conecta embeddings/hidden con capas hibridas y full-attention usando caches.
   El pipeline tokens -> capas base -> `output_norm` -> top logits por chunks ya
   esta cubierto con fixture F32. La lectura file-backed de embeddings por token
   y la proyeccion top-k de `output.weight` por chunks ya estan validadas con el
   GGUF 27B real. El comando `qwen35-forward` expone esta ruta con
   `--layer-prefix` para subir la ejecucion por fases y con caches asignados
   solo para ese prefijo. Los lineales de cada capa ya se procesan por chunks
   file-backed, asi que subir `--layer-prefix` no decodifica pesos completos
   antes de cada matmul. `qwen35-generate` ya reutiliza esos caches para greedy
   decode experimental y puede cachear filas candidatas del `lm_head`, explicitas
   o derivadas por bootstrap, para no releerlas en cada token. Tambien puede usar
   un indice aproximado persistente para proponer candidatos dinamicos por paso y
   verificar solo esas filas exactas.
   La ruta ya puede comparar logits observados contra pares `TOKEN=LOGIT` o CSV
   externos desde el CLI, y tambien exportar el top-k observado como CSV. Falta
   capturar referencias de un runtime independiente, validar MRoPE por secciones,
   aplicar la ruta como runtime de generacion formal y decidir como manejar
   `nextn`.
   Mantener cada peso file-backed y leer por ventanas/bloques para no subir la
   RAM residente.

## Expectativa practica

Un +50B en 4 bits sigue pesando decenas de GB en disco. Con poca RAM se puede
buscar que arranque y genere, pero sera lento si depende de streaming desde SSD.
La meta realista del modo extremo es funcionalidad verificable; la velocidad
vendria despues con cache selectivo, mmap y kernels por bloque.
