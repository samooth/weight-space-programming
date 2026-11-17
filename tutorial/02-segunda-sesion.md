> Versión interactiva: [sessions/02-diff-edicion.html](sessions/02-diff-edicion.html).

# Segunda sesión: leer la diferencia y editar con precisión

*“El diff no te dice la verdad; te dice dónde mirar.”*

En la primera sesión aprendiste a mirar un modelo. Hoy aprenderás a **comparar dos modelos gemelos** y a **editar un peso con intención**, sin perder de vista que el manifiesto no es una prueba.

---

## Recordatorio del juramento

- El comportamiento es la verdad.
- Sin control, no hay historia.
- Presupuesto explícito.
- Proveniencia por defecto.
- Los resultados negativos son resultados.

Hoy añadimos una regla nueva:

> **6. Localidad antes de causalidad.** Primero demuestra que tu edit cambió solo lo que pretendías; luego, si quieres, discute por qué.

---

## El concepto: gemelos contrafactuales

Un **gemelo contrafactual** es un modelo casi idéntico al original, salvo un cambio deliberado y conocido. Es el experimento más limpio que puedes hacer en weight space:

- base: el modelo original;
- editado: el mismo modelo con un cambio pequeño y conocido;
- tu tarea: localizar el cambio, describirlo y, si es posible, revertirlo o repararlo.

Sin gemelos, cualquier lectura es una historia. Con gemelos, tienes una verdad de referencia.

---

## Ejercicio 1: generar tu propio gemelo

Usa el ejemplo base y crea una edición pequeña:

```bash
cd tools
python -m wsp edit examples/tiny_mlp.json \
  --op scale \
  --tensor layer1.weight \
  --indices 0 \
  --factor 0.0 \
  --out artifacts/tiny_mlp_zeroed_row.npz
```

Acabas de poner a cero la primera fila de `layer1.weight`. Es un cambio burdo, pero perfecto para entrenar la mirada.

---

## Ejercicio 2: leer el diff como un mapa

```bash
python -m wsp diff examples/tiny_mlp.json artifacts/tiny_mlp_zeroed_row.npz
```

Lee el resultado con calma. Debes ver, al menos:

- `changed parameters: 3`
- `changed tensors: 1 / 4`
- `||delta||` mayor que cero solo en `layer1.weight`
- `delta_rank: 1`
- filas movidas: fila 0
- columnas movidas: todas las columnas

La lección: **un diff bien leído ya te dice dónde mirar**, antes de abrir el explorador.

---

## Ejercicio 3: confirmar con el explorador

```bash
python -m wsp explore examples/tiny_mlp.json \
  --compare artifacts/tiny_mlp_zeroed_row.npz \
  --out artifacts/tiny_mlp_zeroed_row.html
```

Abre el archivo y haz esto, en orden:

1. Selecciona `layer1.weight`.
2. Cambia a vista **Delta**.
3. Observa que solo una fila está activa.
4. Pasa el cursor por las celdas: los valores deben ser `-0.8, 0.4, -0.1` (el negativo de la fila original).
5. Abre la pestaña **Spectrum**: el espectro del delta debe tener rango 1.
6. Abre la pestaña **Histogram**: la distribución del delta debe tener 3 valores no cero.
7. Lee el panel **What the LLM sees**: la tarjeta del tensor debe mencionar el cambio.

Si algo no coincide, no asumas que el explorador está mal. Revisa primero tu comando y tu interpretación.

---

## Ejercicio 4: una edición con intención

Ahora hagamos algo más fino: quitar una dirección de salida.

```bash
printf '1 0 0 0\n' > artifacts/direction.txt
python -m wsp edit examples/tiny_mlp.json \
  --op project_out \
  --tensor layer1.weight \
  --direction artifacts/direction.txt \
  --axis output \
  --strength 1.0 \
  --out artifacts/tiny_mlp_projected.npz
```

Luego:

```bash
python -m wsp diff examples/tiny_mlp.json artifacts/tiny_mlp_projected.npz
```

Pregúntate:

- ¿Cuántos parámetros cambiaron?
- ¿La fila 0 se anuló o solo se redujo?
- ¿El resto de la matriz quedó intacto?
- ¿El delta tiene rango 1?

La respuesta correcta a la última pregunta es **sí**: `project_out` de una dirección en el eje de salida produce un delta de rango 1.

---

## Ejercicio 5: reparar con un gemelo

Imagina que el modelo editado (`tiny_mlp_edited.json`) es un “bug” y quieres revertirlo.

```bash
python -m wsp diff examples/tiny_mlp.json examples/tiny_mlp_edited.json
```

Identifica el tensor y el parámetro cambiado. Luego intenta revertirlo manualmente con `scale`:

```bash
python -m wsp edit examples/tiny_mlp_edited.json \
  --op scale \
  --tensor layer1.weight \
  --indices 0 \
  --factor 0 \
  --out artifacts/tiny_mlp_reverted.npz
```

Eso no es una reversión general; es un parche dirigido. Compáralo:

```bash
python -m wsp diff examples/tiny_mlp.json artifacts/tiny_mlp_reverted.npz
```

Pregunta clave: **¿el resultado es igual al original?** Probablemente no en todos los parámetros, porque el edit original cambió más de uno. Eso es la lección: **un parche local no es una reversión global**.

---

## Controles obligatorios

Antes de confiar en cualquier edit, ejecuta al menos uno de estos controles:

### Control A: edit aleatorio

Aplica el mismo operador con parámetros aleatorios y compara el tamaño del efecto. Si tu edit “especial” no se distingue de uno aleatorio, no tienes evidencia.

### Control B: permutación de pesos

Permuta filas o columnas del modelo y repite el edit. Si el resultado depende del orden de los pesos, tu lectura puede estar explotando artefactos de entrenamiento, no estructura.

### Control C: baseline de solo salida

Compara tu edit con un edit que solo toca la salida o un subconjunto trivial. Si no supera ese baseline, el edit no aporta.

No hace falta implementarlos todos hoy, pero debes saber que existen y que son parte del método.

---

## El manifiesto no es una prueba

Cada edit escribe un manifiesto con:

- fingerprints base y resultado;
- parámetros cambiados y fracciones;
- `verification.status = not_run`.

Ese `not_run` es una confesión honesta. El manifiesto dice **qué cambió**, no **si funcionó**. Para saber si funcionó necesitas una evaluación conductual, que en esta fase aún no tenemos.

---

## Ejercicio final: documenta tu sesión

Crea un archivo de notas con:

1. El comando exacto que ejecutaste.
2. El fingerprint base y el resultado.
3. El diff resumido.
4. Lo que esperabas y lo que observaste.
5. Una hipótesis sobre por qué.
6. El estado de verificación: `not_run`.

Si no puedes escribir esos seis puntos, la sesión no cuenta.

---

## La advertencia de la segunda sesión

No confundas **localizar un cambio** con **entenderlo**.  
No confundas **revertir un parámetro** con **reparar un modelo**.  
No confundas **un manifiesto completo** con **una causalidad demostrada**.

Hoy aprendiste a mirar la diferencia. La causalidad viene después, y exige pruebas.

---

## Hoja de ruta actualizada

1. **Sesión 1**: mirar, hashear, inspeccionar, renderizar. ✅
2. **Sesión 2**: comparar gemelos, leer diffs, editar con intención, documentar. ✅
3. **Sesión 3 (próxima)**: controles, baselines y primeras métricas de legibilidad.
4. **Sesión 4**: diseño de una tarea de lectura/edición sobre redes sintéticas.

*El diff ya no es un misterio. Ahora aprende a no confiar en él ciegamente.*
