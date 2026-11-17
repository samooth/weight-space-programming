# Cuarta sesión: tarea sintética

*“De consumidor a diseñador: crea un gemelo, léelo, audítalo y documéntalo.”*

Versión interactiva: [sessions/04-tarea-sintetica.html](sessions/04-tarea-sintetica.html).

## Objetivo

Diseñar una tarea pequeña y verificable sobre `tiny_mlp`, con cambio conocido, y documentarla con evidencia.

## 1. Crear el gemelo

```bash
python -m wsp edit examples/tiny_mlp.json --op rank1 \
  --tensor layer2.weight --u artifacts/u.txt --v artifacts/v.txt --strength 0.2 \
  --out artifacts/tiny_mlp_task.npz
python -m wsp diff examples/tiny_mlp.json artifacts/tiny_mlp_task.npz
```

## 2. Localizar el cambio

```bash
python -m wsp explore examples/tiny_mlp.json --compare artifacts/tiny_mlp_task.npz \
  --out artifacts/tiny_mlp_task.html
```

## 3. Comportamiento

```bash
python -m wsp probe examples/tiny_mlp.json --input "1,0,-1" --top-k 2 --json
python -m wsp microscope examples/tiny_mlp.json \
  --input "1,0,-1" --input "1,1,1" \
  --out artifacts/tiny_mlp_microscope.html --top-k 2 --capture behavior,logits
```

El microscopio es un HTML autocontenido con selector de input, top-k, entropía, margen, atención, activaciones y pesos.

## 4. Auditoría y benchmark

```bash
python -m wsp audit examples/tiny_mlp.json --max-parameters 100 --json
python -m wsp bench
```

`audit` verifica huella, presupuesto y valores finitos. `bench` ejecuta un baseline determinista y guarda fingerprints y puntuaciones.

## 5. Documentación

Para cada sesión guarda: comando, fingerprint, diff, hipótesis y verificación. Si no hay prueba conductual, el estado sigue siendo `not_run`.

## Cierre

La diferencia entre **localizar un cambio** y **demostrar una causalidad** es la evidencia conductual con controles.
