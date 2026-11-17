# Plan: `probe` — forward passes, activations, attention and causal tracing

Status: **P1-P3 implemented for the scoped adapters.** The NumPy MLP adapter
(forward pass, activations, logits, behavior, neuron/layer/direction ablation,
disk cache), the optional transformer adapter (attention, logit lens, head
ablation), the CLI (`wsp probe`, `wsp probe-hf`) and the server endpoints
(`POST /api/probe`, `POST /api/probe-hf`) are implemented. Microscope M1
(behavior snapshot) is implemented in [`13-microscope.md`](13-microscope.md);
M2-M6 remain planned.

## 1. Objetivo

Añadir a WSP la capacidad de **ejecutar el modelo** sobre inputs pequeños y observar activaciones, atención y logits, vinculándolos con la vista de pesos. El objetivo no es entrenar ni evaluar benchmarks completos, sino **formar y probar hipótesis causales** sobre circuitos.

`probe` completa la cadena:

```
pesos -> activaciones -> atención -> logits -> comportamiento
```

y permite responder preguntas como:

- ¿qué cabezas se activan para este input?
- ¿qué dirección en activaciones corresponde a una clase?
- ¿ablacionar una cabeza cambia el output?
- ¿un edit de pesos altera el circuito esperado?

---

## 2. Principios

1. **Sin gradientes.** Solo forward passes y ablaciones.
2. **Presupuesto explícito.** Número de inputs, capas, cabezas y tokens acotados.
3. **Cache agresivo.** Activaciones y atención se cachean por (modelo, input, capa).
4. **Vinculación con pesos.** Cada vista de activación se enlaza con el tensor o cabeza correspondiente.
5. **Causalidad por ablación.** No basta con correlación; se mide el efecto de intervenir.
6. **Seguridad.** No se ejecutan modelos arbitrarios ni código del usuario; solo checkpoints cargados por el registry.

---

## 3. Alcance Phase 3

### Incluido
- Forward pass en CPU (y GPU si disponible) para modelos pequeños.
- Captura de activaciones por capa/bloque.
- Captura de mapas de atención por cabeza.
- Logit lens: proyección de estados intermedios al vocabulario.
- Ablación de cabezas/neuronas/capas.
- Panel de comportamiento: top-k logits, entropía, margen.
- Cache de resultados por (modelo fingerprint, input hash, configuración);
  implementado para el adaptador MLP.
- Integración con `wsp serve` (implementada) y con el explorador (P4).

### Excluido (Phase 4+)
- Training o fine-tuning.
- Evaluación de benchmarks completos.
- Modelos grandes (>~100M params) en esta fase.
- Optimización de kernels o compilación.

---

## 4. Arquitectura

```
CLI / Server
   └─ probe engine
        ├─ model adapter (torch/transformers optional)
        ├─ forward runner (CPU/GPU)
        ├─ activation cache (disk/memory)
        ├─ attention extractor
        ├─ ablation controller
        └─ result serializer (JSON)
   └─ UI (explorer / microscope)
```

Dependencias opcionales:
- `torch` (ya extra opcional).
- `transformers` (nuevo extra opcional `hf`) para modelos HF.
- Para modelos numpy puros (tiny MLP), implementar forward manual.

---

## 5. Modelo de datos

### ProbeRequest
```json
{
  "root": 0,
  "path": "examples/tiny_mlp.json",
  "input": [1, 0, -1],
  "layers": [0],
  "capture": ["activations", "logits"],
  "ablate": ["neuron:0:2"],
  "cache": true
}
```

`probe-hf` accepts `text` or `input_ids` instead of `input`, plus `heads`,
`device` and `max_tokens`.

### ProbeResult
```json
{
  "model_fingerprint": "sha256:...",
  "architecture": {"type": "mlp", "layer_count": 2},
  "input": [1, 0, -1],
  "layers": [{"index": 0, "name": "layer1", "shape": [4, 3]}],
  "activations": [{"layer": 0, "pre_activation": {"shape": [4]}, "post_activation": {"shape": [4]}}],
  "attention": [{"layer": 0, "head": 1, "original_shape": [12, 12]}],
  "logit_lens": [{"layer": 0, "top_k": [{"index": 3, "logit": 2.1}]}],
  "logits": [0.45, -0.34],
  "probabilities": [0.69, 0.31],
  "behavior": {"predicted": 0, "entropy": 0.62, "margin": 0.79},
  "ablations": [{"spec": "neuron:0:2", "delta_norm": 0.32}],
  "notes": [],
  "cache": {"enabled": true, "hit": false, "key": "sha256:..."}
}
```

Los arrays grandes se muestrean y se marcan con `"sampled": true` y `"total"`.

---

## 6. Componentes técnicos

### 6.1 Model adapter
- Interfaz común `ProbeModel` con:
  - `forward(inputs, capture=...) -> ProbeResult`
  - `ablate(targets) -> ProbeModel` (copia con pesos anulados)
  - `fingerprint()`
- Adapters:
  - `NumpyMLPAdapter` para los bundles actuales.
  - `TorchAdapter` para checkpoints torch.
  - `HFAdapter` para modelos Hugging Face (opcional).

### 6.2 Forward runner
- CPU por defecto; GPU si disponible y solicitado.
- Batch size 1 en Phase 3.
- Captura selectiva de capas para ahorrar memoria.
- `torch.no_grad()` siempre.

### 6.3 Activation cache
- Clave: hash(model fingerprint + input hash + capture config + ablation config).
- Almacenamiento implementado para el adaptador MLP: JSON en
  `~/.cache/wsp/probe` (configurable con `--cache-dir` o `WSP_PROBE_CACHE`).
- `probe-hf` no cachea todavía; cada llamada ejecuta el forward pass.
- Eviction por tamaño (LRU) y por antigüedad: pendiente.

### 6.4 Attention extractor
- Captura por cabeza y por capa.
- Downsampling para UI (max 64×64).
- Agregación (mean/max) cuando hay muchas cabezas.

### 6.5 Ablation controller
- Tipos: head, neuron, layer, direction (proyección).
- El adaptador MLP no muta el modelo: recalcula con la intervención aplicada.
- El adaptador HF anula temporalmente las columnas de salida de una cabeza y las
  restaura en un bloque `finally`; no deja el modelo modificado.
- Mide delta en logits y, si hay eval, delta en métrica.

### 6.6 Logit lens
- Proyecta estados intermedios con la matriz de salida (unembedding).
- Devuelve top-k tokens por capa.

---

## 7. Integración con el toolbench

### CLI

The implemented NumPy MLP adapter accepts numeric vectors:

```bash
cd tools

# Forward pass, activations, logits and behavior.
python -m wsp probe examples/tiny_mlp.json --input "1,0,-1" --top-k 2

# Machine-readable output.
python -m wsp probe examples/tiny_mlp.json --input "[1, 0, -1]" --json

# Ablate one hidden neuron and compare logits.
python -m wsp probe examples/tiny_mlp.json --input "1,1,1" \
  --ablate neuron:0:2 --top-k 2

# Ablate a direction in a hidden layer.
python -m wsp probe examples/tiny_mlp.json --input "1,1,1" \
  --ablate direction:0 --direction artifacts/direction.npy
```

The optional transformer adapter is a separate command because it requires
`torch` and `transformers` and a local Hugging Face model directory:

```bash
# Text input uses the model's tokenizer.
python -m wsp probe-hf /path/to/local/model --text "hello" \
  --layers 0,1 --heads 0,1 --top-k 5

# Token ids skip the tokenizer.
python -m wsp probe-hf /path/to/local/model --input-ids 1,2,3 \
  --capture attention,logit_lens --ablate-head head:0:1 --json
```

Models are loaded with `local_files_only=True`, `trust_remote_code=False` and
eager attention, so attention tensors are available even on implementations that
default to SDPA.

### Server

`POST /api/probe` is implemented for the NumPy MLP adapter:

```json
{
  "root": 0,
  "path": "examples/tiny_mlp.json",
  "input": [1, 0, -1],
  "top_k": 2,
  "ablate": ["neuron:0:2"],
  "cache": false
}
```

It returns the same result object as the CLI. Cache keys include the model
fingerprint, input, capture configuration and ablations. Limits: one input
vector, finite numbers only, bounded capture elements, and the server's normal
allow-root and CSRF controls.

`POST /api/probe-hf` accepts the same request shape plus a local model directory
and transformer-specific options:

```json
{
  "root": 0,
  "path": "tiny-gpt2",
  "text": "hello",
  "layers": [0],
  "heads": [0, 1],
  "capture": ["activations", "attention", "logit_lens"],
  "ablate": ["head:0:1"],
  "device": "cpu",
  "max_tokens": 64
}
```

It rejects paths outside the allowlisted roots, non-`cpu`/`cuda` devices, and
requests above the token/capture limits. Models are never downloaded and remote
code is never executed.

### Explorer / Microscope (P4, M1 done)
- M1 "Behavior" panel: implemented as `wsp microscope` (static HTML snapshot with
  input selector, top-k logits, entropy, margin and JSON export). See
  [`13-microscope.md`](13-microscope.md).
- Pending (M2-M6): heatmap de atención por cabeza, activaciones por neurona con
  selección, ablación interactiva con antes/después de logits, vinculación con el
  explorador de pesos.

---

## 8. UI propuesta (microscope)

Layout:

```
┌─────────────────────────────────────────────────────────────┐
│ input · tokens · logits top-k · entropía · margen          │
├──────────────┬──────────────────────────────┬───────────────┤
│ capas/cabezas│ atención / activaciones       │ pesos         │
│ (árbol)      │ heatmap vinculado             │ (explorer)    │
├──────────────┴──────────────────────────────┴───────────────┤
│ ablaciones · efectos · causalidad · verificación           │
└─────────────────────────────────────────────────────────────┘
```

Interacciones:
- Click en una cabeza → resalta sus pesos y su mapa de atención.
- Toggle de ablación → recalcula logits y muestra delta.
- Hover en activación → muestra neurona, capa, valor.
- “Predicción antes de revelar” para entrenamiento.

---

## 9. Seguridad

- **No se ejecuta código del usuario.** Solo modelos cargados por el registry;
  `probe-hf` usa `local_files_only=True` y `trust_remote_code=False`.
- **Allowlist de modelos** (`--allow-root`).
- **Límites de input**: tokens máximos, batch size 1, capas seleccionadas.
- **Timeout por forward pass** (pendiente; hoy el servidor asume modelos
  pequeños en roots aprobados).
- **Memoria acotada**: captura selectiva, downsampling, eviction.
- **GPU opcional y explícita** (`--device cpu|cuda`).
- **No se guardan inputs sensibles** sin consentimiento; cache local.

---

## 10. Testing plan

- Unit tests para adapters (NumPy MLP y transformer opcional).
- Tests de cache (hit/miss, eviction).
- Tests de ablación (delta esperado).
- Tests de atención y logit lens.
- Tests de API (`/api/probe`, `/api/probe-hf`).
- Tests de límites (tokens, capas, timeout).
- Browser smoke tests para el panel de atención (P4).

---

## 11. Milestones

| Milestone | Entregable | Exit condition |
|---|---|---|
| P1 | Forward pass + activaciones (numpy MLP) | Un input produce activaciones y logits correctos |
| P2 | Attention + logit lens (HF adapter) | Atención y logit lens serializados por CLI/API; visualización en P4 |
| P3 | Ablación de cabezas (HF) | `head:LAYER:HEAD` cambia logits y devuelve delta por CLI/API |
| P4 | Microscope v1 | Panel interactivo integrado con explorer y serve | M1 done (static snapshot); M2-M6 pending |

---

## 12. Riesgos

- **Complejidad de adapters**: HF y torch tienen APIs cambiantes. Mitigación: adapter mínimo y tests.
- **Memoria**: activaciones completas son grandes. Mitigación: captura selectiva y downsampling.
- **GPU no disponible**: todo debe funcionar en CPU, aunque más lento.
- **Overclaim causal**: ablación no prueba causalidad completa. Mitigación: etiquetar resultados como “efecto de intervención”, no causalidad.

---

## 13. Próximo paso propuesto

P1-P3 están implementados para los adaptadores acotados. El siguiente paso es
**P4**: el microscopio descrito en [`13-microscope.md`](13-microscope.md), que
conecta los resultados de `probe` con el explorador de pesos y añade controles de
intervención en la UI.

### Implementación actual

**P1 — adaptador NumPy MLP**

- `tools/wsp/probe.py`: inferencia de capas MLP, forward pass NumPy, captura de
  activaciones pre/post, logits, softmax, entropía, margen, top-k, ablaciones
  `neuron`, `layer` y `direction`, y caché en disco.
- `wsp probe`: CLI con `--input`, `--input-file`, `--layers`, `--capture`,
  `--activation`, `--ablate`, `--direction`, `--labels`, `--json`, `--out`,
  `--cache-dir` y `--no-cache`.
- `POST /api/probe`: mismo motor bajo allow-root, CSRF y límites del servidor.

**P2-P3 — adaptador transformer opcional**

- `tools/wsp/probe_hf.py`: carga local (`local_files_only=True`,
  `trust_remote_code=False`, atención eager), captura de estados ocultos,
  atención por cabeza, logit lens y ablación de cabezas.
- `wsp probe-hf`: CLI con `--text`, `--input-ids`, `--layers`, `--heads`,
  `--capture`, `--ablate-head`, `--device`, `--max-tokens` y `--json`.
- `POST /api/probe-hf`: mismo motor con validación de path, device y límites.
- `tools/tests/test_probe.py`, `tools/tests/test_probe_hf.py` y
  `tools/tests/test_server.py`: cobertura de forward pass, comportamiento,
  ablaciones, caché, atención, logit lens, CLI y API.

Limitaciones actuales:

- el adaptador MLP solo acepta MLPs secuenciales con tensores
  `<prefijo>N.weight`/`.bias`;
- el adaptador transformer solo soporta LMs causales con salidas estándar de
  `hidden_states` y `attentions`; no descarga modelos ni ejecuta código remoto;
- una intervención aislada por resultado; no hay búsqueda combinatoria;
- no hay caché para `probe-hf` (sí para `probe` MLP);
- el panel interactivo del microscopio sigue pendiente (P4).