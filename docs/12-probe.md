# Plan: `probe` — forward passes, activations, attention and causal tracing

Status: **Phase 3 proposal (not implemented).**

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
- Cache de resultados por (modelo fingerprint, input hash, configuración).
- Integración con `wsp serve` y el explorador.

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
  "model": {"root": 0, "path": "model.pt"},
  "inputs": ["text or token ids"],
  "layers": [0, 1, 2],
  "capture": ["activations", "attention", "logits"],
  "ablate": [{"type": "head", "layer": 1, "head": 3}],
  "budget": {"max_tokens": 64, "max_layers": 12}
}
```

### ProbeResult
```json
{
  "model_fingerprint": "sha256:...",
  "inputs": [...],
  "activations": {"layer_0": {"shape": [1, 12, 64], "values": [...]}},
  "attention": {"layer_1_head_3": {"shape": [12, 12], "values": [...]}},
  "logits": {"topk": [{"token": "x", "logit": 2.1}]},
  "ablations": [{"target": "head 3", "delta_logit": -1.2}],
  "cache_key": "sha256:...",
  "notes": []
}
```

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
- Almacenamiento: disco (`.npz` o `.pt`) bajo `~/.cache/wsp/probe` o directorio configurable.
- Eviction por tamaño (LRU) y por antigüedad.

### 6.4 Attention extractor
- Captura por cabeza y por capa.
- Downsampling para UI (max 64×64).
- Agregación (mean/max) cuando hay muchas cabezas.

### 6.5 Ablation controller
- Tipos: head, neuron, layer, direction (proyección).
- Aplica ablación creando una copia del modelo (no muta el original).
- Mide delta en logits y, si hay eval, delta en métrica.

### 6.6 Logit lens
- Proyecta estados intermedios con la matriz de salida (unembedding).
- Devuelve top-k tokens por capa.

---

## 7. Integración con el toolbench

### CLI
```bash
python -m wsp probe model.pt --input "hello" --layers 0,1,2 --capture activations,attention --ablate head:1:3
```

### Server
- `POST /api/probe` con `ProbeRequest`.
- Cache por clave; reutiliza resultados.
- Límites de tokens, capas, cabezas.

### Explorer / Microscope
- Panel “Behavior” vinculado al tensor seleccionado.
- Heatmap de atención por cabeza.
- Activaciones por neurona con selección.
- Ablación interactiva con antes/después de logits.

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

- **No se ejecuta código del usuario.** Solo modelos cargados por el registry.
- **Allowlist de modelos** (`--allow-root`).
- **Límites de input**: tokens máximos, batch size 1, capas seleccionadas.
- **Timeout por forward pass**.
- **Memoria acotada**: captura selectiva, downsampling, eviction.
- **GPU opcional y explícita** (`--device cpu|cuda`).
- **No se guardan inputs sensibles** sin consentimiento; cache local.

---

## 10. Testing plan

- Unit tests para adapters (numpy MLP).
- Tests de cache (hit/miss, eviction).
- Tests de ablación (delta esperado).
- Tests de logit lens.
- Tests de API (`/api/probe`).
- Tests de límites (tokens, capas, timeout).
- Browser smoke tests para el panel de atención.

---

## 11. Milestones

| Milestone | Entregable | Exit condition |
|---|---|---|
| P1 | Forward pass + activaciones (numpy MLP) | Un input produce activaciones y logits correctos |
| P2 | Attention + logit lens (HF adapter) | Mapas de atención visualizados y vinculados a pesos |
| P3 | Ablación interactiva | Ablacionar una cabeza cambia logits y se muestra delta |
| P4 | Microscope v1 | Panel completo integrado con explorer y serve |

---

## 12. Riesgos

- **Complejidad de adapters**: HF y torch tienen APIs cambiantes. Mitigación: adapter mínimo y tests.
- **Memoria**: activaciones completas son grandes. Mitigación: captura selectiva y downsampling.
- **GPU no disponible**: todo debe funcionar en CPU, aunque más lento.
- **Overclaim causal**: ablación no prueba causalidad completa. Mitigación: etiquetar resultados como “efecto de intervención”, no causalidad.

---

## 13. Próximo paso propuesto

Implementar **P1**: adapter numpy para el MLP de ejemplo, forward pass, captura de activaciones y logits, con CLI `wsp probe` y endpoint `/api/probe`. Esto valida la cadena sin depender de transformers.