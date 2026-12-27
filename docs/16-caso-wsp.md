# Caso de estudio local: análogo del experimento 8 de WSP

Este caso reproduce, en un MLP de 26 parámetros, la estructura del hallazgo de
*Sparks of Weight-Space Programming*: un modelo base indeciso (logits casi
empatados, comportamiento "de bucle") y un gemelo editado eliminando **una
dirección** de una capa, sin entrenamiento.

## Generación

```bash
cd tools
python cases/generate_case.py
bash cases/wsp_case.sh artifacts/wsp_case
```

Genera `examples/tiny_loop_mlp.json` y `examples/tiny_loop_mlp_edited.json`.

## El edit

Se elimina la dirección `d = [1, 0, 0, 0]` del espacio de salida de
`layer1.weight` (eje output):

```
W <- W - d (dᵀ W)
```

Esto equivale a desactivar la neurona oculta que escribía la casi-indecisión.
Solo cambia **1 de los 4 tensores** y **4 de los 26 parámetros** (15,4%).

## Resultado medido

Con input `[1, 0, -1]`, `--capture behavior --top-k 2`, `--max-passes 1`:

| Modelo | Entropía | Margen | Predicción | Passes |
|---|---|---|---|---|
| Base | 0,6931 | 0,000 | 1 | 1 |
| Editado | 0,6628 | 0,500 | 1 | 1 |

La edición no cambia la etiqueta ganadora pero **rompe el empate**: el margen
pasa de 0 a 0,5. Es el análogo local de "el modelo deja de dar vueltas y llega
a una respuesta".

## Cadena de evidencia

El script produce:

- `diff.json` — qué tensor cambió y cuánto.
- `published.json` + `audit.json` — reconciliación SHA-256 byte-a-byte; solo
  `layer1.weight` aparece como modificado.
- `base_probe.json` / `edited_probe.json` — conducta con presupuesto explícito.
- `microscope.html` — vista A/B con el mismo input, métricas y panel J (ΔJ).
- `jspace.json` / `jspace_delta.json` — direcciones de máxima sensibilidad y `J·δx`.
- `bench.json` — baseline con `passes_used` por trial.

## Límites

Es un análogo didáctico, **no** una réplica del modelo Qwen3.5-0.8B: los 131.072
pesos del paper se reducen aquí a 4. La ablación mide un **efecto de
intervención**, no prueba una explicación causal completa. Sin prueba conductual
con controles, el manifiesto sigue en `not_run`.

El experimento controlado con 5 semillas, controles aleatorios e intervalos de
confianza vive en
[`experiments/007-loop-direction`](../experiments/007-loop-direction/README.md)
(claim level C1, tarea sintética).
