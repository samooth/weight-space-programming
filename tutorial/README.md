# Tutorial del Laboratorio WSP

Serie de sesiones iniciáticas para aprender a leer, comparar y editar pesos de redes neuronales con `wsp-tools`.

## Sesiones

1. [Primera sesión: iniciación](01-primera-sesion.md) · [web](sessions/01-iniciacion.html)
2. [Segunda sesión: leer la diferencia y editar con precisión](02-segunda-sesion.md) · [web](sessions/02-diff-edicion.html)
3. [Tercera sesión: controles y baselines](sessions/03-controles.html)
4. [Cuarta sesión: tarea sintética](sessions/04-tarea-sintetica.html)

## Despliegue

Publicar el tutorial en un servidor propio:

```bash
npm run deploy:tutorial
```

Esto ejecuta `rsync -avz --delete tutorial/ user@server.com:/ruta/`.  
Configura tu clave SSH antes de usarlo.

## Regenerar laboratorios

```bash
bash tutorial/regenerate_labs.sh
```

- [Hub interactivo](index.html)
- [Laboratorios](labs/) (incluye `tiny_mlp_microscope.html`)
- [Plan web](PLAN.md)

## Cómo usar este tutorial

- Trabaja siempre desde `tools/`.
- Ejecuta cada comando tú mismo; no copies resultados sin verificar.
- Guarda tus manifiestos y outputs junto al comando que los generó.
- Si un edit no tiene prueba conductual, su estado sigue siendo `not_run`.

## Requisitos

- Python >= 3.9
- NumPy
- (Opcional) safetensors, torch
- Un navegador para el explorador HTML
