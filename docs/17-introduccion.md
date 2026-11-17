# Weight-Space Programming — introducción

**Sitio:** https://bsv.direct/ai/wsp/ · **Código:** https://github.com/samooth/weight-space-programming

## 1. La idea en una frase

Un modelo de IA guarda lo que sabe en millones de números llamados **pesos**.
Normalmente esos números los escribe un algoritmo de entrenamiento. Aquí los
tratamos como **un programa que se puede leer y editar**: cambias unos pocos
números con intención y el comportamiento del modelo cambia, sin volver a entrenar.

A esto le llamamos **Weight-Space Programming (WSP)**.

La inspiración es el trabajo *Sparks of Weight-Space Programming* (MIT CSAIL,
nov 2026): un modelo de lenguaje editó 131.072 pesos (0,016%) de Qwen3.5-0.8B
para eliminar sus bucles de razonamiento y mejoró MATH-500 del 7,9% al 48,1%.

## 2. La pregunta de investigación

¿Pueden personas y agentes de IA **leer, comprender, editar y verificar** pesos
de forma fiable y reproducible? No basta con que el modelo "funcione": queremos
poder decir **qué cambió, por qué y con qué evidencia**.

## 3. Qué hay construido hoy

Un maletín de herramientas local, sin servidores externos ni descargas
automáticas (versión 0.6.0, 146 pruebas automáticas):

| Herramienta | Para qué sirve |
|---|---|
| `wsp inspect` / `manifest` / `fingerprint` | Mirar tensors, estadísticas y huella digital |
| `wsp explore` | Explorador HTML interactivo y offline |
| `wsp diff` | Comparar dos modelos y localizar cambios |
| `wsp edit` / `merge` / `graft` | Editar con manifiesto de procedencia |
| `wsp probe` / `probe-hf` | Ejecutar el modelo con presupuesto explícito y observar comportamiento |
| `wsp microscope` | Panel A/B: antes y después, con entropía, margen y pesos |
| `wsp audit` | Verificar huellas y reconciliación bit-exact por tensor |
| `wsp bench` | Baseline reproducible con pasos de forward contados |
| `wsp serve` / `wsp mcp` | Servidor local y conector para agentes |

Todo funciona primero en modelos pequeños y en CPU.

## 4. Cómo empezar (5 minutos)

```bash
git clone https://github.com/samooth/weight-space-programming.git
cd weight-space-programming/tools
python -m venv .venv && source .venv/bin/activate
pip install -e '.[all]'
python -m unittest discover -s tests        # debe dar 146 OK
bash cases/wsp_case.sh                      # caso de estudio
```

Abrir el resultado: **`tools/artifacts/wsp_case/microscope.html`**.
Todos los archivos generados viven dentro de `tools/artifacts/`, nunca en `/tmp`.

Guía paso a paso: `tutorial/index.html` (4 sesiones en español, offline).

## 5. Cómo trabajar en la etapa empírica

1. **Hipótesis** clara y pequeña (qué dirección/editar, qué conducta esperada).
2. **Mismo input y mismo muestreo** para base y editado; solo cambian los pesos.
3. **Presupuesto explícito** de forward passes (`--max-passes`).
4. **Controles**: aleatorio, permutación y baseline trivial.
5. **Artefactos** en `tools/artifacts/`: diff, audit, probes, microscope, bench.
6. **Lenguaje honesto**: una ablación mide un *efecto de intervención*, no prueba
   causalidad. Sin evidencia conductual, `verification.status = not_run`.

## 6. Enlaces

- Web: https://bsv.direct/ai/wsp/
- Repo: https://github.com/samooth/weight-space-programming
- Tutorial: `tutorial/index.html`
- Caso local: `docs/16-caso-wsp.md`
- Plan frente a la inspiración: `docs/15-inspiracion-plan.md`
