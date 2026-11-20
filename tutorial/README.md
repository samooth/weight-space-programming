# Tutorial del Laboratorio WSP

Serie de sesiones iniciáticas para aprender a leer, comparar y editar pesos de redes neuronales con `wsp-tools`.

## Sesiones

1. [Primera sesión: iniciación](01-primera-sesion.md) · [web](sessions/01-iniciacion.html)
2. [Segunda sesión: leer la diferencia y editar con precisión](02-segunda-sesion.md) · [web](sessions/02-diff-edicion.html)
3. [Tercera sesión: controles y baselines](03-tercera-sesion.md) · [web](sessions/03-controles.html)
4. [Cuarta sesión: tarea sintética](04-cuarta-sesion.md) · [web](sessions/04-tarea-sintetica.html)

> Nota de despliegue: si el servidor sirve los `.md` como
> `application/octet-stream` (descarga), configura el tipo MIME en el servidor,
> por ejemplo `AddType text/markdown .md` en Apache. Es configuración del host,
> no del HTML.

## Despliegue

Publicar el tutorial en un servidor propio:

```bash
npm run deploy:tutorial
```

Esto ejecuta `rsync -avz --delete tutorial/ user@server.com:/ruta/`.  
Configura tu clave SSH antes de usarlo.

## Laboratorios bajo demanda (Phase 2)

Con `wsp serve` en localhost se pueden generar labs sin ejecutar comandos a mano:

```bash
python -m wsp serve --allow-root ./models --port 7860
# POST /api/tutorial/labs  {"root":0,"path":"tiny.npz","input":[1,0,-1]}
# -> {"explore": "/files?path=labs/tutorial_explore_....html",
#     "microscope": "/files?path=labs/tutorial_microscope_....html"}
```

También están disponibles `/api/explore` y `/api/microscope` por separado.

## Regenerar laboratorios

```bash
bash tutorial/regenerate_labs.sh
```

- [Hub interactivo](index.html)
- [Glosario bilingüe ES/EN, dos niveles](glosario.html) · [fuente Markdown](glosario.md)
- [Microscopio Zig](labs/tiny_mlp_zig_microscope.html) — mismo experimento, motor sin Python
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
