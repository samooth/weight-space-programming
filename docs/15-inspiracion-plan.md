# Plan: cerrar brechas frente a WSP (Sparks / demo)

Estado: **H1-H9 implementados** (v0.7.0). Inspiración: [blog](https://rikiyat.github.io/blog/weight-space-programming/),
[checkpoint editado](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming) y
[demo A/B](https://huggingface.co/spaces/ML-Intern-lab/weight-space-programming-demo).

## 1. Qué enseña la demo

La demo de Gradio no muestra pesos: muestra **comportamiento en paralelo**. Carga dos
checkpoints (base y editado) con el mismo prompt, el mismo muestreo
(temp 0,6 / top_p 0,95 / top_k 20, thinking on) y transmite ambos paragraph a
paragraph en dos paneles. El usuario ve el bucle del modelo base y la respuesta del
editado. Incluye una pestaña de *grabaciones verificadas* con el protocolo completo
(32.768 tokens, `math-verify`) porque el hardware del Space no siempre puede ejecutar
el protocolo real, y un presupuesto explícito de GPU (`@GPU(duration=300)`).

Lecciones trasladables:

1. **A/B es la unidad de evidencia**, no un modelo aislado.
2. **Mismo prompt, mismo sampling, dos pesos** — el diff debe ser solo de pesos.
3. **Streaming**: el comportamiento se observa mientras ocurre.
4. **Modo grabado**: separar ejecución en vivo de resultado verificado.
5. **Presupuesto visible**: tokens y duración se muestran, no se ocultan.

## 2. Brechas actuales (del análisis anterior)

| # | Brecha | Impacto |
|---|---|---|
| G1 | `diff` es estructural, no causal | No sabemos qué cambio explica qué conducta |
| G2 | `project_out`/ablación de dirección solo en MLP | No podemos reproducir el experimento 8 en HF |
| G3 | Presupuesto de forward passes no es moneda explícita | No comparable con el paper (10/25/50) |
| G4 | `audit` verifica bundle completo, no reconciliación tensor-a-tensor | No podemos afirmar "bit-exact contra checkpoint publicado" |
| G5 | Sin caso de estudio sobre modelo real | Todo el examples es un MLP de 26 parámetros |

## 3. Plan por hitos

### H1 — Presupuesto de forward passes como moneda (cierra G3) · 1 día

- Añadir `ForwardBudget` a `wsp.probe`: contador `passes`, `tokens`, `max_passes`, `max_tokens`.
- `probe_bundle` y `probe_hf_model` devuelven `budget_used` en `ProbeResult`.
- Rechazar el forward pass cuando se excede el límite con `WspError` explícito.
- `bench` registra `passes` por trial y permite `budget: {"max_passes": N}`.
- Criterio: dos ejecuciones con 10 y 50 passes producen registros comparables.

### H2 — Ablación de dirección en HF (cierra G2) · 2 días

- Extender `probe_hf_model` con `ablations` de tipo `direction:LAYER:MODULE:VECTOR`:
  resta `strength * d (dᵀ W)` de las columnas de salida de un `down_proj` (o `c_proj`).
- `--ablate-direction` en `wsp probe-hf` y `wsp microscope`; vector desde archivo o JSON.
- Verificar que solo los tensores declarados cambian (fingerprint por tensor antes/después).
- Test con GPT-2 diminuto: la ablación cambia logits y no muta el modelo original.
- Criterio: posible editar `down_proj` de una capa sin entrenar y medir el delta.

### H3 — Reconciliación bit-exact (cierra G4) · 1 día

- Extender `wsp audit` con `--against MANIFEST`: compara hash SHA-256 **por tensor**,
  lista `added`/`removed`/`modified` y emite `status: pass|fail`.
- Soporte para manifest con `{"tensors": [{"name", "sha256"}]}`.
- Criterio: un edit de un solo tensor produce exactamente un `modified`.

### H4 — Caso de estudio local (cierra G5 y G1) · 2 días

- Nuevo example `examples/tiny_loop_mlp.json` con un patrón de bucle simulado
  (salida que se repite) y un gemelo editado por dirección.
- Script `tools/cases/wsp_case.sh` que ejecuta: diff → audit → probe base/twin →
  microscope, con presupuesto fijo de passes.
- Documentar en `docs/16-caso-wsp.md`: qué cambió, qué conducta cambió y qué no.
- Criterio: reproducible en CPU sin torch pesado; 131.072 pesos escalados al ejemplo.

### H5 — Vista A/B estilo demo (cierra G1 y adopta lecciones 1-5) · 2 días

- `wsp microscope` acepta `--compare` para generar **dos vistas lado a lado**
  (base vs editado) con mismo input y mismo sampling.
- Mostrar `passes_used`, `tokens` y `truncated` en la barra superior.
- Modo "grabado": el HTML incluye `verification.status` y, si existe, un bloque de
  resultados precomputados (como la pestaña de la demo).
- Criterio: un solo HTML permite ver el antes/después con el mismo prompt.

### H6 — Streaming A/B en `wsp serve` · 1 día

- Endpoint `/api/compare/stream` que emite chunks SSE de ambos modelos en paralelo.
- Reutilizar `/api/microscope` para generar el snapshot A/B y devolver la URL.
- Criterio: `/api/microscope` con `compare` genera la vista dual.

### H7 — J-space MLP (`wsp probe --capture jacobian`) · 1 día

Derivación analítica de `J = ∂logits/∂input` mediante la regla de la cadena, con
derivadas de activación (relu/tanh/sigmoid/gelu/identity). Serializa matriz
completa, valores singulares, norma de Frobenius, número de condición, rango
efectivo, sensibilidad por entrada y Jacobianas acumuladas por capa. El cálculo
cuenta como un forward pass adicional y respeta `--max-passes`. Verificado
contra diferencias finitas (~1e-12).

### H8 — Panel J en `microscope` · 1 día

Heatmap de `J` (verde positivo/rojo negativo), espectro, sensibilidad de entrada,
normas por capa y, en modo A/B, `ΔJ` Frobenius y similitud coseno entre las
linealizaciones locales de base y editado.

### H9 — `wsp jspace` · 1 día

Direcciones de máxima sensibilidad (vectores singulares derechos de `J`,
equivalentes a autovectores de `JᵀJ`) y predicción de primer orden `J·δx`.
Salida explícitamente marcada como aproximación local y efecto de intervención.

Adaptación del kit J-Space: se adoptan los ítems 1, 2, 5, 7 y 9 del documento
`jacobian_debug_tools_es.md`; se descartan los que requieren entrenamiento
(3), optimización pesada (6, 8) o stacks externos (10).

## 4. Priorización

Orden sugerido: **H1 → H2 → H3 → H4 → H5 → H6**. H1 y H2 son la base; H3 da
credibilidad; H4 demuestra el concepto; H5/H6 lo hacen enseñable.

## 5. Riesgos

- **Sobrecorrer el alcance**: no entrenar, no ejecutar código del usuario, modelos locales.
- **GPU**: todo debe funcionar en CPU con modelos diminutos; CUDA es opcional.
- **Sycophancy negativa**: el paper muestra que no todo se puede arreglar editando pesos;
  documentar fallos esperados.
- **Causalidad**: una ablación mide un efecto de intervención, no prueba una explicación.

## 6. Criterio de éxito

Poder responder, con un comando y un HTML: *"editamos esta dirección (0,016% de los pesos),
con este presupuesto de forward passes, y esta conducta cambió — el resto no"*, con
verificación SHA-256 por tensor y un A/B visible.
