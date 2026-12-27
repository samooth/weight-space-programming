# Rama `zig-native`: WSP sin PyTorch ni transformers

Branch creada: **`zig-native`** (desde `main`). Estado: **Z1–Z5 implementados**.
Verificación: `zig build test` (52 tests) y `bash zig/tests/parity.sh` (todas las
comparaciones contra el oráculo Python pasan).

## 1. Objetivo

Mantener el toolbench WSP actual (Python/NumPy) como **oráculo de referencia**,
y construir en paralelo un motor en **Zig 0.16 y 0.17** que lea pesos y ejecute
forwards sininstalar Python, torch, transformers ni safetensors en runtime.

Resultado esperado: un binario `wspz` que produce **el mismo JSON** que las
herramientas Python, de modo que `explore.html`, `microscope.html`, el tutorial
y el deploy sigan funcionando sin cambios.

## 2. Referencia: `samooth/zig-ai`

Repo: https://github.com/samooth/zig-ai · MIT · descripción: *“Motor de
inferencia de transformers en Zig con FlashAttention, matmul multi-backend y
cuantización.”*

- Un solo ejecutable: tokenizer, kernels, servidor y matmul compilados juntos.
- Lee **GGUF** (Qwen2/3.x, Qwen3.5 híbrido, Llama, Gemma, Mistral, MoE).
- 25+ formatos de cuantización con dequantización dentro del kernel.
- Backends: naive, SIMD, tiled, parallel, OpenBLAS, cuBLAS, Vulkan.
- `src/engine_api/contract.zig` define `MetricHooks` (`on_layer`, `on_token`,
  `on_log`, `on_metrics`) con `ctx` opaco: patrón a copiar para nuestras capturas.

### Dependencia `httpx.zig`

`zig-ai/build.zig.zon` declara exactamente una dependencia Zig:

```zig
.httpx = .{
    .url = "https://github.com/samooth/httpx.zig/archive/310bf66.tar.gz",
    .hash = "httpx-0.1.9-8qj2eho6IgC5gqQTBLFzpT8ibtkHDE17vcmOCxNzMsWM",
},
```

Sirve para descargas (sidecars de decodificación especulativa y modelos).
**Decisión de esta rama:** el núcleo de WSP es *local-files-only*, así que
`zig/build.zig.zon` se crea con `.dependencies = .{}` (**cero dependencias**).
Si más adelante se quiere soporte de descargas, se añade `httpx.zig` con el
commit y hash fijados anteriores, detrás de un flag `--allow-download`. Sigue
siendo una dependencia Zig, nunca Python.

## 3. Arquitectura de la rama

```
zig/
  build.zig
  build.zig.zon            # sin dependencias
  NOTICE.md                # atribución de módulos portados de zig-ai (MIT)
  src/
    main.zig               # CLI wspz
    wsp.zig                # bundles JSON/GGUF, fingerprint SHA-256, metadata
    gguf.zig               # lector/escritor GGUF v2/v3, puente de datos
    dequant.zig            # dequantizadores GGML (F32/F16/BF16/Q4_K/Q8_0/...)
    quantize.zig           # cuantización Q8_0 / Q4_K al escribir
    matmul.zig             # matmul vectorizado portable (@Vector)
    transformer.zig        # forward, RoPE/RMSNorm/SwiGLU/GQA, KV cache, muestreo, jspace
    tokenizer.zig          # adaptador de vocabulario GGUF
    tokenizer/             # BPE byte-level + pre-tokenización Unicode
    probe.zig              # forward MLP, softmax, comportamiento, Jacobiano
    hooks.zig              # WspHooks: on_logits/on_hidden/on_attention
    microscope.zig         # payload del microscopio + A/B
    ab_page.zig            # página HTML A/B de generación
    bench.zig              # suites JSON (diff/probe/search), score y reporte
    search.zig             # búsqueda de dirección project_out acotada
    mcp.zig                # servidor MCP stdio JSON-RPC
    serve.zig              # workbench HTTP localhost + SSE
    safe_path.zig          # allowlist de rutas
    tests.zig              # runner de tests unitarios
  tests/                   # paridad con Python + smoke tests
```

## 4. Comandos `wspz` (misma interfaz, motor Zig)

| Comando | qué hace |
|---|---|
| `wspz manifest FILE.gguf` | lista tensores + SHA-256 → esquema de `wsp manifest` |
| `wspz inspect FILE.gguf` | norma L2, RMS, media, std, sparsity |
| `wspz diff A.gguf B.gguf` | `changed_params`, `delta_norm`, `top_tensors` |
| `wspz edit ... --out new.gguf` | primitivas + manifiesto de procedencia |
| `wspz audit --against published.json` | reconciliación por tensor (SHA-256) |
| `wspz probe --max-passes N` | logits, top-k, entropía, margen, presupuesto |
| `wspz jspace --suggest N` | direcciones de máxima sensibilidad |
| `wspz search` | jspace → `project_out` → probe acotado, elige la mejor dirección |
| `wspz microscope --out page.html` | rellena la plantilla HTML existente |
| `wspz bench --tasks SUITE.json` | suites JSON con checks y puntuación |
| `wspz mcp` / `wspz serve` | servidor MCP stdio y workbench HTTP localhost |

## 5. Compatibilidad con la rama Python

1. **Python es el oráculo.** Cada milestone genera fixtures con `wsp ...` y
   compara la salida de `wspz` con tolerancia `1e-6`.
2. **Hash bit-exact.** El SHA-256 de Zig debe coincidir con
   `TensorBundle.fingerprint()` (nombres + shape + dtype + bytes row-major).
3. **JSON idéntico.** `meta`, `model`, `views`, `budget`, `verification`. El
   tutorial y el deploy no se modifican.
4. **Formato.** Python usa `.npz`/`.safetensors`; Zig usa **GGUF**. Z1 incluye un
   conversor del MLP diminuto a GGUF; modelos reales se convierten desde HF.

## 6. Hitos

| Hito | Entregable | Criterio de salida |
|---|---|---|
| **Z1 ✅** | Esqueleto Zig + loader GGUF + `manifest`/`fingerprint` | hash idéntico al Python en 3 bundles |
| **Z2 ✅** | `inspect` + `diff` + `audit --against` | mismos `changed_params` y `delta_norm` |
| **Z3 ✅** | `edit` primitives escribiendo GGUF + manifiesto | apply → audit → pass |
| **Z4 ✅** | `probe` con `WspHooks`, comportamiento y `--max-passes` | top-k/entropía/margen dentro de 1e-6 |
| **Z5 ✅** | `microscope` + `jspace` + laboratorio en el tutorial | HTML idéntico al generado por Python |

CPU primero; CUDA/Vulkan son opcionales y se activan por `--backend`.

## 7. Riesgos

- **GGUF vs safetensors**: se resuelve con conversor en Z1, no mezclando runtime.
- **Cuantización**: comparar siempre contra la versión f32 de referencia.
- **Hooks insuficientes**: `MetricHooks` solo da métricas; se añade `WspHooks`
  propio para capturar logits/estados sin alterar el engine registrado.
- **Atribución**: los módulos portados de `zig-ai` (dequantizadores y tokenizer)
  mantienen licencia MIT y créditos en `NOTICE.md`.
- **Sin entrenamiento**: la rama solo lee, edita y ejecuta; ningún gradiente
  usado para optimizar, solo análisis (Jacobiano) como en `main`.

## 8. Arranque

```bash
git switch zig-native
cd zig
zig build -Doptimize=ReleaseFast
./zig-out/bin/wspz manifest ../tools/examples/tiny_loop_mlp.gguf
zig build test
bash zig/tests/parity.sh
```

## 9. Implementado

`zig/src/` contiene `wsp.zig` (bundles, fingerprint SHA-256 compatible con
Python, escritura JSON y carga desde GGUF), `gguf.zig` (lector de cabecera,
carga de datos F32/F16/BF16/F64 y escritor GGUF v3), `probe.zig` (forward MLP,
softmax, comportamiento, presupuesto, Jacobiano y dirección de sensibilidad),
`hooks.zig` (`WspHooks`: `on_layer`/`on_hidden`/`on_attention`/`on_logits` con
`ctx` opaco) y `main.zig` (CLI). `edit` soporta `merge` y `graft`;
`jspace --suggest N` devuelve el top-k por deflación; `microscope --compare`
genera la vista A/B. `edit --out *.gguf` escribe el checkpoint y un `.manifest.json`.

**Arquitecturas extendidas (2026-12):**

- **MoE `qwen3moe`**: router `ffn_gate_inp` + top-k expertos SwiGLU
  (`ffn_{gate,up,down}_exps`) en forward completo e incremental. `probe --json`
  incluye `router` por capa (expertos y pesos) cuando el modelo es MoE. Fixture
  determinista `tools/examples/tiny_moe.json` generado por
  `tools/cases/zig_tiny_moe.py` y verificado en `zig/tests/parity.sh`.
- **Qwen3.5 híbrido** (`qwen35`): dispatch por tipo de capa entre Gated DeltaNet
  (SSM: `attn_qkv`/`attn_gate`/`ssm_*`, conv causal + recurrencia delta-rule) y
  bloques GQA con Q+G fusionado, Q/K RMS norm y RoPE parcial
  (`rope.dimension_count`). Validado por ejecución con
  `Qwen3.5-0.8B-Q8_0.gguf` (24 capas: 18 SSM + 6 GQA). `generate` usa forward
  completo para modelos SSM (sin estado SSM/KV incremental todavía).

Comandos ya disponibles en `wspz`:

```
info FILE.gguf             # cabecera GGUF: versión, metadata y tensores
fingerprint FILE           # SHA-256 idéntico al Python
manifest FILE              # manifiesto mínimo
inspect FILE               # norma, media, std, sparsity
diff A B                   # changed_params y delta_norm por tensor
audit FILE --against JSON  # reconciliación por tensor
probe FILE INPUT|--text TEXT [--max-passes N] [--top-k K] [--json]
tokenize FILE --text TEXT | detokenize FILE --ids IDS
generate FILE (--ids IDS|--text TEXT) [-n N] [--temperature T]
         [--top-k-sample K] [--seed S] [--compare OTHER] [--out PAGE]
edit FILE --op scale|prune|rank1|project_out|merge|graft --tensor NAME --out OUT
jspace FILE INPUT --suggest N
search FILE INPUT|--text TEXT [--tensor NAME] [--axis input|output]
       [--candidates K] [--goal margin|entropy] [--dim N] [--max-passes N]
       [--out PATH] [--quant f32|q8_0|q4_k] [--json]
microscope FILE INPUT [--compare OTHER] --out page.html
bench [--tasks SUITE.json] [--reveal-hidden] [--json]
mcp --allow-root DIR     # servidor MCP stdio JSON-RPC
serve --allow-root DIR [--port P]  # workbench HTTP localhost
```

Cualquier comando que reciba un modelo acepta `.gguf` o el JSON del bundle WSP.

`zig/tests/parity.sh` valida Z1–Z5 contra la implementación Python: puente
GGUF→fingerprint, edit en GGUF + manifiesto, behavior, audit y una comparación
de identidad HTML entre el microscopio generado por Zig y por Python.

El tutorial incluye `labs/tiny_mlp_zig_microscope.html` y un enlace en el hub.
`WspHooks` expone `on_layer`, `on_hidden`, `on_attention` y `on_logits` con
contexto opaco, siguiendo el patrón de `zig-ai/src/engine_api/contract.zig`.

Forward transformer implementado en `transformer.zig`:

- **GPT-2**: embeddings de token y posición aprendidos, LayerNorm, MLP GELU (erf).
- **Llama/Qwen**: RoPE (rotate-half, `rope_theta` desde metadata) cuando no hay
  `pos_emb`, RMSNorm cuando la norma no tiene bias, y SwiGLU cuando existe
  `mlp.gate.weight`.
- Atención causal multi-cabeza con GQA, norma final y cabeza de salida.
- `wspz microscope --capture ...attention` emite los mapas de atención por
  capa/cabeza a través de `WspHooks.on_attention`.

Paridad verificada contra modelos diminutos reales de `transformers`:
GPT-2 (1,5e-6 de diferencia máxima de logits) y Llama (3,7e-6), con los
fixtures `tools/examples/tiny_transformer.json` y `tiny_llama.json`, generados
por `tools/cases/zig_tiny_transformer.py` y `zig_tiny_llama.py`.

También se carga un GGUF real de llama.cpp mapeando nombres (`token_embd`,
`blk.N.attn_q/k/v`, `ffn_gate/up/down`, `output_norm`) al IR, con q/k/v separadas
(sin fusionarlas en memoria). Verificado con SmolLM2-135M-Instruct-F16
(diferencia máxima de logits 2,8e-4 contra un forward NumPy independiente en
`tools/cases/gguf_llama_reference.py`, mismo argmax).

El lector Zig dequantiza tipos GGML en CPU (`dequant.zig`, portado de zig-ai):
F32/F16/BF16/F64, enteros, Q4_0/1, Q5_0/1, Q8_0/1, Q2_K–Q6_K, Q8_K, MXFP4 y
NVFP4. Verificado con SmolLM2-135M en F16 y Q8_0. Los tipos IQ/TQ (que
necesitan tablas de búsqueda grandes) aún no se soportan.

Tokenizer byte-level BPE portado de zig-ai (`tokenizer/`): vocabulario y merges
desde GGUF, pre-tokenización GPT-2, encode/decode. Paridad exacta con el
tokenizer GPT-2 de Hugging Face en 10 textos (incluye código, acentos y emoji)
más roundtrip de detokenización. `wspz probe --text`, `wspz tokenize` y
`wspz detokenize` ya lo usan.

Generación autoregresiva con KV cache propia (`KvCache` por capa/posición,
GQA, reutilización del prompt): `wspz generate`. Greedy, con presupuesto de
pasadas. Verificado contra la generación greedy de `transformers` (mismos
tokens) y con la prueba de que el prompt no se recalcula (`cached_tokens`).

`wspz generate FILE --text ... --compare OTHER.gguf --out page.html` produce una
página A/B autocontenida (CSP, sin red) con el mismo prompt en ambos modelos;
ejemplo en `tools/artifacts/ab_generate.html`.

Muestreo opcional con `--temperature`, `--top-k-sample`, `--top-p`, `--min-p`,
`--repetition-penalty` y `--seed` (PRNG SplitMix64 determinista); sin ellos el
modo es greedy. `edit --out *.gguf`
conserva la metadata de arquitectura (`n_head`, `n_head_kv`, `n_ctx`,
`rope_theta`, `rms_eps`, `head_dim`...), necesaria para que el modelo editado
siga funcionando; la salida JSON de `edit` y `search` conserva las claves
numéricas de metadata (`META_KEYS`).

Rendimiento: matmul vectorizado portable (`matmul.zig`, `@Vector` de 8 carriles).
La generación A/B de 16 tokens baja de 18,5 s (Debug) a 3,8 s (ReleaseFast),
con salida idéntica.

Writer GGUF con cuantización Q8_0 opcional (`edit --quant q8_0`): los tensores
2-D se cuantizan por bloques de 32 y los vectores (normas, sesgos) se mantienen
en F32, como hace llama.cpp. Medido en SmolLM2 editado: 137 MB frente a 514 MB,
coseno de logits 0,99994, mismo top-5 y generación idéntica con la misma semilla.

`edit --quant q4_k` escribe Q4_K para matrices 2-D (y Q8_0 para el embedding
atado, que es el tensor más sensible). Verificado contra el lector Python
independiente. Es más lossy que Q8_0: en SmolLM2 el coseno de logits baja a
0,9956 y puede cambiar el argmax, así que se recomienda Q8_0 salvo que el
tamaño sea crítico. El layout Q4_K está validado; la calidad no iguala al
algoritmo optimizado de ggml.

KV cache paged: bloques de 16 posiciones asignados bajo demanda, truncado y
liberación, y almacenamiento K/V opcional en Q8_0 (`--kv-quant q8_0`).
Verificado que reduce a la mitad la memoria por bloque y que la generación
greedy coincide con el cache F32.

`head_dim` puede diferir de `hidden / n_head` (se lee de `*.attention.key_length`
o de la metadata `head_dim`), validado contra un Llama diminuto de
`transformers` con `head_dim=2`, `n_head=2`, `n_head_kv=1` y `hidden=8`
(diferencia máxima 1,95e-6). Otros detalles de Gemma (escalado de embeddings,
GeGLU, ventana deslizante) siguen pendientes.

El microscopio Zig emite también activaciones (`--capture activations`) y
logit lens (`--capture logit_lens`): estados ocultos por capa vía
`WspHooks.on_hidden`, proyección con la norma final y la cabeza de salida, y
top-k con etiquetas de token legibles. Verificado en SmolLM2 (30 capas).

`jspace` en transformer: Jacobiano de los 8 logits más probables respecto al
embedding del último token por diferencias centrales, con `--dim N` para acotar
las coordenadas exploradas (por defecto 64; `passes = 1 + 2*N`) y direcciones de
máxima sensibilidad por iteración de potencias. Verificado en tiny_llama
(shape [8,8], 17 pasadas) y en SmolLM2.

`search` en Zig (`search.zig`): búsqueda determinista de dirección para edits.
Mide el base con 1 pasada acotada, obtiene direcciones de sensibilidad con el
mismo Jacobiano que `jspace` (MLP: `1 + 2*cols` pasadas; transformer:
`1 + 2*min(dim, n_embd)`), aplica en memoria `project_out` sobre `--tensor`
(por defecto `layer1.weight` en MLP y `tok_emb.weight`/`token_embd.weight` en
transformer) para cada candidata, mide con `probe` acotado y elige la mayor
mejora (`--goal margin` maximiza margen; `--goal entropy` minimiza entropía).
`--max-passes` cubre el total (`base + jspace + candidatas`) y falla con
`BudgetExceeded` si no cabe; los empates los gana la candidata de mayor valor
singular. `--out` escribe el mejor edit (JSON con metadata o GGUF +
`.manifest.json` con `verification.status = not_run`). Verificado en
`tiny_loop_mlp` (margen `2.98e-8` → `0.588325`, entropía `0.693147` →
`0.651684`, 9 pasadas) y `tiny_llama` (jacobiano [8,8], 17 pasadas); la suite
`tools/cases/search_suite.json` pasa 3/3 tareas y 14/14 checks.

`bench` portado a Zig (`bench.zig`): suites JSON (diff/probe/search), checks
ocultos, puntuación y registro JSON. Paridad con el runner Python verificada
(4/4 tareas, 7/7 checks); la suite de búsqueda se valida aparte en
`zig/tests/parity.sh` (3/3 tareas, 14/14 checks).

MCP en Zig (`mcp.zig`): servidor stdio JSON-RPC con `initialize`, `tools/list`,
`tools/call` y `ping`, allowlist de rutas (`--allow-root`, `--allow-any`) y
herramientas `fingerprint_model`, `list_tensors`, `probe`, `diff_weights`,
`audit_against` y `bench_run`. Arena por petición para sesiones largas.

`serve` en Zig (`serve.zig`, stdlib): HTTP localhost con `/api/health`,
`/api/csrf`, `/api/models`, `/api/tensor`, `/api/probe`, `/api/microscope`, `/api/compare/stream`
(SSE) y `/files`; allowlist de rutas, límite de body, token CSRF obligatorio en
POST y arena por petición. Smoke test en `zig/tests/serve_smoke.sh`.

Se evaluó `httpx.zig` (fork del usuario) para `serve`, pero su dependencia
transitiva `treesitter` no compila en Zig 0.17 (`b.args` eliminado), así que se
usó la stdlib y el core sigue sin dependencias.

Limitaciones restantes: los tipos IQ/TQ no están soportados; `jspace` en
transformer explora las primeras `--dim` coordenadas del embedding del último
token y topa con 8 logits; `search` solo aplica `project_out` sobre un tensor
2-D y evalúa una única entrada; no hay batching ni arquitecturas MoE/híbridas;
otros detalles de Gemma (escalado de embeddings, GeGLU, ventana deslizante)
siguen pendientes.
