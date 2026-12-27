# TODO — WSP

Estado: `main` estable (Python, 182 tests) · `zig-native` experimental (motor Zig,
52 tests + paridad). Última actualización: 2026-12-27.

Historial completado (v0.5.0): safetensors fragmentados/HF checkpoints, `bench`,
MCP, presupuestos exactos por tokenizer, renders en streaming, UI/UX del tutorial,
`/api/microscope` en `serve`.

## P0 — corrección y deuda inmediata

- [x] `wspz inspect` debe imprimir la forma completa (`(4, 3)`, no `(4)`).
- [x] `--help` real por subcomando en `wspz`.
- [x] Tests de GGUF malformado (cabecera truncada, conteos gigantes, tipo
  desconocido, shard fuera de rango) sin pánicos.
- [x] Tests unitarios del transformer (GQA, RoPE, SwiGLU) en `zig build test`.
- [x] Limpiar artefactos GGUF temporales de `tools/artifacts/`.

## P1 — rendimiento y capacidad

- [x] Matmul vectorizado en Zig (`@Vector`, portable).
- [x] Writer GGUF cuantizado Q8_0 y Q4_K (`--quant`).
- [x] KV cache eficiente (bloques paged, K/V Q8_0 opcionales, truncado/liberación).
- [x] Muestreo completo (top-p, min-p, repetition penalty).
- [x] `head_dim` arbitrario (validado con un Llama de HF).
- [x] Activaciones y logit lens en el microscopio Zig.

## P2 — compatibilidad y ecosistema

- [ ] Tipos IQ/TQ (portar tablas con atribución).
- [x] `jspace` para transformer (Jacobiano respecto a embeddings, `--dim` acotado).
- [x] `serve` en Zig (HTTP + SSE + CSRF + allowlist + `/api/microscope`).
- [ ] Batching / varias secuencias.
- [x] MoE `qwen3moe` (router + top-k expertos) y Qwen3.5 híbrido 0.8B
  (Gated DeltaNet/SSM + GQA) en `probe`/`generate`; router MoE expuesto en
  `probe --json`; fixture/paridad `tiny_moe`.
- [ ] DeepSeek y MoE variantes/aditionales; KV cache SSE/SSM incremental y
  batching.
- [x] Búsqueda de dirección para edits (jspace → medir con bench): `wspz search`.

## Toolbench Python (`main`)

- [x] Sharded GGUF en Python (`open_gguf` multi-archivo; verificado con `tests.test_gguf`).
- [ ] MIME de `.md` en el servidor (config del host).
- [x] Endpoints `/api/gguf` y `/api/jspace` en `wsp serve`.
- [x] Más tests de `audit --against` con manifiestos reales.

## Investigación

- [x] Repetir el experimento 8 a nuestra escala (dirección que rompa un bucle): `experiments/007-loop-direction`.
- [x] Controles y semillas múltiples con intervalos de confianza (5 semillas, bootstrap 95%).
- [x] Escribir el caso completo en `experiments/`.
- [ ] Piloto humano del microscopio.

## Tutorial y documentación

- [ ] Sección sobre muestreo y demo A/B.
- [ ] Glosario: GGUF, KV cache, RoPE, RMSNorm, greedy, temperatura.
- [ ] Documentar la rama Zig en el README raíz al fusionar.

## Ops / repo

- [ ] Estrategia de ramas: `main` estable, `zig-native` experimental.
- [x] CI para `zig build test` y `parity.sh` (matriz Zig 0.16.0 / 0.17.0).

## En curso

- [x] Top 3: P0 (inspect/help/tests), matmul vectorizado, writer GGUF Q8_0.
