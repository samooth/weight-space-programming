# Plan: `microscope` — circuito, activaciones y edición contrafactual

Status: **M1-M5 implemented (0.4.2).** Static, offline, self-contained microscope
snapshot with behavior panel, input selector and JSON export. Depends on `probe`
(see [`12-probe.md`](12-probe.md)). M2-M6 remain planned.

## 1. Objetivo

Convertir el explorador de pesos en un **microscopio de circuitos**: una vista que
conecta un input, las activaciones que produce, las cabezas/neuronas que participan y
los pesos que las implementan. El objetivo es pasar de "este tensor tiene esta forma" a
"este circuito produce este comportamiento, y esta intervención lo cambia".

La cadena completa:

```
input -> tokens -> activaciones -> atención -> logits -> comportamiento
                              \-> pesos / tensores
```

El microscopio no entrena ni ajusta nada. Ejecuta forward passes acotados, permite
intervenir y compara el antes/después.

---

## 2. Principios

1. **Una sola hipótesis a la vez.** Cada ablación aísla un componente.
2. **Presupuesto visible.** Tokens, capas, cabezas y elementos de captura acotados.
3. **Sin cajas negras.** Cada panel declara qué se capturó, qué se agregó y qué se
   omitió.
4. **Vinculación bidireccional.** Click en una cabeza resalta sus pesos; click en un
   tensor muestra qué activaciones lo usan.
5. **Causalidad moderada.** Una ablación mide un efecto de intervención, no prueba una
   explicación completa.
6. **Offline primero.** La vista debe funcionar con un HTML estático exportado o con
   `wsp serve` en localhost, sin CDN.

---

## 3. Layout propuesto

```
┌──────────────────────────────────────────────────────────────────────────┐
│ input · tokens · fingerprint · presupuesto · estado de verificación      │
├──────────────────┬───────────────────────────────────┬───────────────────┤
│ capas / cabezas  │ atención + activaciones           │ pesos / tensor    │
│ árbol navegable  │ heatmap, series, logit lens        │ heatmap + stats   │
├──────────────────┴───────────────────────────────────┴───────────────────┤
│ intervenciones · delta de logits · predicción · export · manifiesto      │
└──────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Barra superior

- Input editable (texto o IDs de tokens).
- Tokenizador y longitud de secuencia.
- Fingerprint del modelo.
- Presupuesto: capas, cabezas, tokens y elementos capturados.
- Indicador `sin verificar` / `verificado` (un edit de pesos no es evidencia).

### 3.2 Árbol de capas y cabezas

- Capas del transformer o del MLP.
- Cabezas por capa, con norma y entropía media de atención.
- Neuronas o dimensiones ocultas cuando el modelo es un MLP.
- Búsqueda por nombre de tensor.
- Estado abierto/cerrado persistente durante la sesión.

### 3.3 Panel central: atención y activaciones

Dos modos conmutables:

**Atención**
- Heatmap `seq_len × seq_len` por cabeza.
- Agregación mean/max cuando hay muchas cabezas.
- Downsampling explícito a 64×64 como máximo.
- Hover: query token, key token, peso exacto.
- Click: fija la cabeza y resalta su proyección de salida en el panel de pesos.

**Activaciones**
- Serie por capa para el token seleccionado.
- Mapa de neuronas con magnitud y signo.
- Comparación base vs. intervención.
- Logit lens: top-k tokens que el estado intermedio "predice".
- Indicador de valores recortados o muestreados.

### 3.4 Panel derecho: pesos

- Reutiliza el heatmap del explorador (`base`, `edited`, `delta`).
- Al seleccionar una cabeza, resalta las filas/columnas de su proyección.
- Al seleccionar una neurona, resalta su fila de pesos y su sesgo.
- Inspector: norma, media, sparsity, rank, condición, top rows/cols.
- Enlace "abrir en explorador" para conservar la vista de pesos completa.

### 3.5 Barra inferior: intervenciones

- Añadir ablación: `head:LAYER:HEAD`, `neuron:LAYER:NEURON`, `layer:LAYER`,
  `direction:LAYER`.
- Antes/después de logits y probabilidades.
- Delta de norma, delta máximo, cambio de predicción, entropía y margen.
- Historial de intervenciones de la sesión.
- Exportar JSON con input, configuración, resultados y fingerprint.

---

## 4. Flujo de interacción

1. El usuario escribe un input o elige un ejemplo del dataset.
2. El sistema ejecuta un forward pass y muestra tokens, logits y atención.
3. El usuario formula una predicción: "la cabeza 3 de la capa 1 debería importar".
4. El usuario activa la ablación de esa cabeza.
5. El sistema recalcula y muestra el delta.
6. El usuario compara con un control aleatorio o una cabeza distinta.
7. El usuario documenta: hipótesis, intervención, efecto, limitaciones.
8. El resultado se exporta con fingerprint y presupuesto.

Este flujo implementa "predicción antes de revelar" y evita que el usuario confunda
correlación con causalidad.

---

## 5. Modelo de datos

### 5.1 `MicroscopeView`

```json
{
  "model": {"fingerprint": "sha256:...", "adapter": "numpy-mlp|hf"},
  "input": {"kind": "tokens|vector", "values": [1, 2, 3]},
  "budget": {"max_tokens": 64, "max_layers": 12, "max_heads": 12},
  "captures": ["activations", "attention", "logits", "logit_lens"],
  "selected": {"layer": 1, "head": 3, "token": 5},
  "result": {"logits": [], "attention": {}, "activations": {}},
  "interventions": [
    {"spec": "head:1:3", "delta_logits": [], "prediction_changed": true}
  ],
  "verification": {"status": "not_run"}
}
```

### 5.2 `MicroscopeSession`

- Lista de vistas y comparaciones.
- Historial de intervenciones.
- Notas del usuario.
- Exportable a JSON y validable en el hub.

---

## 6. Componentes técnicos

### 6.1 `probe` como motor

El microscopio no implementa forward passes propios. Consume `probe_bundle` (MLP) o
`probe_hf_model` (transformer). La interfaz común devuelve:

- activaciones por capa;
- atención por cabeza;
- logits y comportamiento;
- logit lens;
- delta de ablaciones.

### 6.2 Exportador estático

`wsp microscope` (futuro) genera un HTML autocontenido con:

- payload JSON embebido;
- heatmaps precalculados;
- una selección de capas/cabezas;
- sin dependencias externas.

Para modelos grandes, `wsp serve` expone `/api/probe` y el microscopio carga datos
bajo demanda.

### 6.3 Sincronización con el explorador

- Un `postMessage` o `BroadcastChannel` entre iframes permite seleccionar un tensor
  en el explorador y resaltarlo en el microscopio.
- El estado se serializa en la URL (`#layer=1&head=3&token=5`) para compartir vistas.
- El hub puede abrir ambos paneles lado a lado.

### 6.4 Caché

- Clave: fingerprint + input + configuración de captura + intervención.
- Resultados en `~/.cache/wsp/probe`.
- El microscopio muestra si el resultado vino de caché.
- Eviction por tamaño y antigüedad.

---

## 7. Integración con `wsp serve`

Endpoints propuestos:

| Método | Ruta | Uso |
|---|---|---|
| `POST` | `/api/probe` | forward pass y capturas |
| `POST` | `/api/probe/ablate` | intervención y delta |
| `GET` | `/api/probe/cache` | estado de caché |
| `POST` | `/api/microscope/export` | HTML o JSON de la vista |

Controles:

- allowlist de modelos;
- límites de tokens, capas, cabezas y elementos;
- timeout por forward pass;
- CSRF en todas las escrituras;
- sin ejecución de código remoto (`trust_remote_code=False`).

---

## 8. Milestones

| Milestone | Entregable | Exit condition | Status |
|---|---|---|
| M1 | Panel de comportamiento | input → top-k logits, entropía y margen | **Done** (0.4.0) |
| M2 | Atención | heatmap por cabeza, downsampling y hover | **Done** (0.4.1): canvas heatmap, head selector, average toggle, hover tooltip |
| M3 | Activaciones | serie por capa y logit lens | **Done** (0.4.1): per-layer activation stats table, logit lens table |
| M4 | Ablación | head/neuron/layer/direction con delta visible | **Done** (0.4.1): ablation delta table |
| M3 | Activaciones | serie por capa y logit lens |
| M4 | Ablación | head/neuron/layer/direction con delta visible |
| M5 | Vinculación | click en cabeza resalta pesos y viceversa | **Done (0.4.2)**: nominal tensor-name linking in the weights panel |
| M6 | Export | vista JSON/HTML con fingerprint y presupuesto |

M1-M2 pueden implementarse sobre `probe_hf_model`; M3-M4 sobre el adaptador NumPy y
GPT-2 pequeño; M5-M6 requieren el explorador actual como base.

---

## 9. Testing

- Unit tests del adaptador MLP y del adaptador HF.
- Tests de atención: forma, suma por fila, downsampling.
- Tests de logit lens: forma y top-k.
- Tests de ablación: delta esperado en un modelo diminuto.
- Tests de API: `/api/probe`, límites, CSRF, timeout.
- Tests de UI: selección de cabeza, cambio de capa, export.
- Tests de accesibilidad: teclado, `aria-live`, contraste, movimiento reducido.

---

## 10. Riesgos

- **Atención no es explicación.** Un mapa de atención alto no implica causalidad.
  Mitigación: mostrar siempre la ablación y el control.
- **Costo de memoria.** Las activaciones completas son grandes. Mitigación: captura
  selectiva, último token, downsampling y caché.
- **Compatibilidad de arquitecturas.** Cada transformer nombra mal las cabezas.
  Mitigación: adaptador mínimo, tests y errores explícitos.
- **Falsa confianza.** El microscopio puede producir narrativas convincentes.
  Mitigación: `verification.status = not_run`, controles y lenguaje probabilístico.
- **Modelos grandes.** Phase 3 se limita a modelos pequeños; el servidor debe rechazar
  lo que no puede ejecutar.

---

## 11. Estado de implementación

### M1 — Panel de comportamiento (done, 0.4.0)

Implemented as a static, offline, self-contained HTML snapshot:

- `tools/wsp/microscope.py`: `view_from_probe`, `parse_capture`, `build_microscope_data`,
  `build_microscope_html`, `write_microscope`.
- `tools/wsp/templates/microscope.html`: CSP-locked page with input selector, model
  summary, prediction, entropy/margin/logit-norm stats, top-k table with probability bars,
  `#view=` hash state and JSON export buttons.
- `wsp microscope PATH --out ...`: auto-detects a Hugging Face model directory
  (`config.json`) versus a weight bundle; repeated `--input`/`--text`/`--input-ids`;
  `--capture` defaults to `behavior`; `--top-k`, `--labels`, `--layers`, `--heads`,
  `--max-tokens`, `--device`, cache flags.
- `MAX_VIEWS = 16`, `MAX_TOP_K = 50`, `MAX_ATTENTION_CAPTURES` (HF) respected.
- Tests: `tools/tests/test_microscope.py`.

### M2-M4 — Atención, activaciones y ablaciones (done, 0.4.1)

- Attention: canvas heatmap per head, head selector, average-all toggle, hover tooltip
  with q/k/weight, shape and downsample notice, row-sum/entropy stats.
- Activations: per-layer pre/post summary table (mean, std, norm).
- Logit lens: per-layer top-k table (HF).
- Ablations: delta norm, max |delta|, prediction-changed table.

### M5 — Vinculación (done, 0.4.2)

Nominal tensor-name linking inside the snapshot:

- `ProbeResult` layer payloads now include `tensors` (weight/bias names for MLP;
  `named_parameters()` names for HF).
- `view_from_probe` embeds `layers` in each view result.
- Weights panel lists per-layer tensor names; the layer of the selected attention
  head is highlighted, and clicking a tensor name selects an attention head of
  that layer (bidirectional nominal link).
- Full value-level linking with the weight explorer remains a future integration
  with `wsp explore`/`wsp serve`.

### Próximo paso

M6 (export) already covered by the JSON buttons. Further work: value-level
weight linking via `wsp serve`, sharded checkpoints, tokenizer-exact budgets.
