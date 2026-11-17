# Primera sesión: iniciación al Laboratorio de Weight-Space Programming

*“Antes de mover un peso, aprende a mirarlo.”*

Versión interactiva: [sessions/01-iniciacion.html](sessions/01-iniciacion.html).

> Herramientas nuevas disponibles al terminar esta sesión: `wsp probe` (forward pass),
> `wsp microscope` (panel de comportamiento), `wsp audit` (verificación) y
> `wsp bench` (baseline reproducible). Se introducen en las sesiones 3 y 4.

Bienvenidos. Hoy no vamos a entrenar modelos ni a lanzar GPUs. Vamos a hacer algo más raro y más fundamental: **mirar directamente los números que forman una red neuronal** y aprender a leerlos como un texto.

Este laboratorio es un rito de paso. El objetivo no es ser rápido. Es ser **preciso, humilde y verificable**.

---

## El juramento del practicante

1. **El comportamiento es la verdad.** Un edit solo cuenta si cambia el comportamiento en pruebas reservadas.
2. **No hay historias sin control.** Permutaciones, baselines y edits aleatorios son obligatorios.
3. **Presupuesto explícito.** Tokens, parámetros y tiempo se miden, no se esconden.
4. **Proveniencia por defecto.** Cada cambio deja manifiesto.
5. **Los resultados negativos son resultados.**

Si aceptas, continúa.

---

## El primer portal: instalar sin magia

Desde la raíz del repositorio:

```bash
cd tools
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

Solo NumPy es obligatorio. El resto es opcional y se instala cuando lo necesites.

---

## El primer ejercicio: mirar un modelo

```bash
python -m wsp manifest examples/tiny_mlp.json
python -m wsp inspect examples/tiny_mlp.json
```

No esperes grandes revelaciones. Es un MLP de 26 parámetros. Pero aquí aprendes el gesto: **describir, hashear, inspeccionar**. Todo cambio futuro se compara contra esta huella.

---

## El segundo ejercicio: renderizar para una mente

```bash
python -m wsp render examples/tiny_mlp.json --mode cards --budget 2000
```

Estás traduciendo pesos a lenguaje. Ese es el puente entre humano y máquina: **una representación que ambos puedan leer**.

---

## El tercer ejercicio: comparar gemelos

```bash
python -m wsp diff examples/tiny_mlp.json examples/tiny_mlp_edited.json
```

Aquí aprendes a localizar la diferencia exacta. No “algo cambió”: **qué, cuánto, dónde y con qué rango**.

---

## El cuarto ejercicio: el explorador

```bash
python -m wsp explore examples/tiny_mlp.json \
  --compare examples/tiny_mlp_edited.json \
  --out artifacts/tiny_mlp_compare.html
```

Abre el archivo en tu navegador. Sin servidor. Sin red. Sin instalación.  
Mira el heatmap, pasa el cursor, selecciona filas, cambia a delta, abre la vista LLM.  
Ese es el primer momento en que el peso se vuelve **visual y navegable**.

---

## El quinto ejercicio: editar con humildad

```bash
printf '1 0 0 0\n' > artifacts/direction.txt
python -m wsp edit examples/tiny_mlp.json \
  --op project_out \
  --tensor layer1.weight \
  --direction artifacts/direction.txt \
  --out artifacts/tiny_mlp_projected.npz
```

Después, verifica:

```bash
python -m wsp diff examples/tiny_mlp.json artifacts/tiny_mlp_projected.npz
```

Has cambiado algo. Pero recuerda: **el manifiesto dice `verification.status = not_run`**. El edit no es éxito hasta que una prueba conductual lo confirme.

---

## La hoja de ruta del iniciado

1. **Semana 1**: reproducir los comandos, entender fingerprints y stats.
2. **Semana 2**: practicar diffs y edits pequeños; documentar cada uno.
3. **Semana 3**: usar el explorador para localizar cambios a ojo y comparar con el diff.
4. **Semana 4**: diseñar tu propia tarea de lectura/edición sobre una red sintética.

---

## La advertencia final

No confundas una demo con una ciencia.  
No confundas un heatmap bonito con una explicación.  
No confundas un manifiesto con una prueba.

El peso es legible, pero solo si lo tratas con respeto.

*Ahora, abre la terminal. El primer tensor te espera.*
