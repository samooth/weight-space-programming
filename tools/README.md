# wsp-tools

Practical, dependency-light tools for **Weight-Space Programming (WSP)**: inspecting,
rendering, diffing, and editing neural network weights without running the network.

The package is deliberately small. It treats a checkpoint as an ordered collection of
named tensors and gives both humans and LLM agents a common, reproducible surface for
looking at and changing those tensors.

This is a **research prototype**, not a training framework and not a behavioral
evaluator. Every edit is written with a provenance manifest and a
`verification.status` of `not_run`; a forward-pass panel is still required before
claiming that an edit works.

## Status

- Version: `0.8.0`
- Python: `>=3.9`
- Core dependency: `numpy`
- Optional: `safetensors`, `torch`, `transformers` (`hf` extra)
- Designed for tiny models first (the examples are a 26-parameter MLP). The core
  tools run on CPU; `probe-hf` can use `--device cuda` when available and the
  model fits.

The CLI covers inspection, rendering, diffing, edits, static reports, a
self-contained interactive explorer, a NumPy MLP probe, an optional transformer
probe (attention, logit lens, head ablation), a microscope M1 behavior snapshot,
and a localhost-only workbench server. A benchmark runner and microscope M2-M6
are still planned.

Nothing in this repository installs packages automatically. The commands below are
documentation; run them yourself in an environment you control.

## Install

From the repository root:

```bash
cd tools
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

The editable install provides the `wsp` console command. Without installing, run the
same commands as `python -m wsp ...` from the `tools/` directory.

Optional formats:

```bash
# Read/write .safetensors.
pip install -e ".[safetensors]"

# Read .pt/.pth/.bin checkpoints, and bfloat16 safetensors.
pip install -e ".[torch]"

# Optional transformer probe (attention, logit lens, head ablation).
# Installs torch and transformers.
pip install -e ".[hf]"

# All optional extras.
pip install -e ".[all]"
```

Development extras (tests and linting):

```bash
pip install -r requirements-dev.txt
```

`requirements.txt` contains only `numpy`. `requirements-optional.txt` is for
environments that prefer requirements files over `pyproject.toml` extras.

## Quick start

```bash
cd tools

# Describe the bundle and hash it.
python -m wsp manifest examples/tiny_mlp.json

# Activation-free statistics (norms, spectra, sparsity, outlier rows/columns).
python -m wsp inspect examples/tiny_mlp.json

# A compact card view for an LLM context window.
python -m wsp render examples/tiny_mlp.json --mode cards --budget 2000

# Compare a base model with an edited twin.
python -m wsp diff examples/tiny_mlp.json examples/tiny_mlp_edited.json

# Self-contained HTML report for a human.
python -m wsp report examples/tiny_mlp.json --out artifacts/tiny_mlp.html

# Interactive, offline weight explorer (single HTML file).
python -m wsp explore examples/tiny_mlp.json --out artifacts/tiny_mlp_explore.html

# Forward pass with activations, logits, behavior and an optional ablation.
python -m wsp probe examples/tiny_mlp.json --input "1,0,-1" --top-k 2
python -m wsp probe examples/tiny_mlp.json --input "1,1,1" \
  --ablate neuron:0:2 --json

# Optional transformer probe over a local Hugging Face model directory.
python -m wsp probe-hf /path/to/local/model --text "hello" \
  --layers 0 --heads 0,1 --ablate-head head:0:1 --top-k 5 --json

# Microscope M1 behavior snapshot (offline HTML, input selector, top-k, entropy, margin).
python -m wsp microscope examples/tiny_mlp.json --input "1,0,-1" --input "1,1,1" \
  --out artifacts/tiny_mlp_microscope.html --top-k 2

# Localhost workbench server (Phase 2).
python -m wsp serve --allow-root ./models --port 7860
python -m wsp explore examples/tiny_mlp.json \
  --compare examples/tiny_mlp_edited.json \
  --out artifacts/tiny_mlp_compare.html

# Remove one direction from a 4x3 weight matrix.
printf '1 0 0 0\n' > artifacts/direction.txt
python -m wsp edit examples/tiny_mlp.json \
  --op project_out \
  --tensor layer1.weight \
  --direction artifacts/direction.txt \
  --out artifacts/tiny_mlp_projected.npz
```

After installing, replace `python -m wsp` with `wsp`.

## Supported formats

Input formats are selected by suffix, or by directory contents:

| Format | Read | Write | Notes |
| --- | --- | --- | --- |
| `.json` | yes | yes | Nested lists, or `{"metadata": ..., "tensors": {...}}` with optional `dtype`, `shape`, `data` per tensor. |
| `.npz` | yes | yes | NumPy archive. Recommended for tiny models and tests. Metadata is stored under the reserved key `__wsp_metadata__`. |
| `.safetensors` | yes | optional | F32/F16/BF16/I/U/BOOL are read with NumPy alone (bfloat16 included). The `safetensors` extra adds the reference backend; `torch` adds exotic dtypes such as FP8. |
| `.gguf` | yes | no | GGUF v2/v3 (llama.cpp ecosystem), single file or a directory of shards. Dequantizes F32/F16/BF16, Q4_0/1, Q5_0/1, Q8_0/1, Q2_K–Q6_K, IQ4_NL and MXFP4 with NumPy. |
| `.pt`, `.pth`, `.bin` | optional | no | PyTorch checkpoint. Safe `weights_only=True` load by default. Requires `torch`. |
| `.npy` | yes | yes | A single tensor named `tensor`. A multi-tensor bundle cannot be saved as one `.npy`. |
| directory | yes | yes | Reads every `*.npy` recursively; tensor names are dotted relative paths. Writes flat sanitized filenames plus `tensor_index.json` to preserve names and order. |

Output format is inferred from the output suffix. For example:

```bash
python -m wsp merge a.json b.json --alpha 0.5 --out merged.npz
python -m wsp inspect merged.npz
```

`--unsafe-torch-load` exists only for trusted legacy checkpoints that cannot be loaded
with `weights_only=True`. Do not use it on untrusted files.

## Commands

| Command | Purpose | Important flags |
| --- | --- | --- |
| `manifest PATH` | Tensor inventory, sizes, and deterministic fingerprint. | `--json`, `--out`, `--no-hash` |
| `list PATH` | Compact list of names, shapes, dtypes, and parameter counts. | `--json`, `--out` |
| `inspect PATH` | Activation-free statistics: norms, mean/std, sparsity, spectra, top rows/cols. | `--top-k`, `--max-svd-elements`, `--no-svd`, `--json` |
| `render PATH` | Budget-aware text rendering for an LLM context window. | `--mode`, `--budget`, `--top-k`, `--sparse-quantile`, `--json` |
| `diff BASE EDITED` | Changed counts, delta norms, delta rank, and top-moving rows/cols. | `--top-k`, `--no-svd`, `--json` |
| `edit PATH` | Apply one structured edit and write a manifest. | `--op`, `--tensor`, `--out`, `--manifest`, `--json` |
| `merge BASE OTHER` | Interpolate or task-arithmetic merge. | `--alpha`, `--mode`, `--out`, `--manifest` |
| `graft BASE DONOR` | Copy named tensors from a donor. | `--tensors`, `--out`, `--manifest` |
| `report PATH` | Self-contained static HTML report. | `--out`, `--title`, `--max-heatmap`, `--top-k` |
| `explore PATH` | Self-contained interactive HTML explorer; optional edited twin. | `--out`, `--compare`, `--title`, `--top-k`, `--max-elements`, `--histogram-bins`, `--max-svd-elements` |
| `probe PATH` | NumPy MLP forward pass: activations, logits, behavior and ablations. | `--input`, `--input-file`, `--layers`, `--capture`, `--activation`, `--ablate`, `--direction`, `--top-k`, `--json`, `--no-cache` |
| `probe-hf DIR` | Optional transformer probe: attention, logit lens and head ablation. | `--text`, `--input-ids`, `--layers`, `--heads`, `--capture`, `--ablate-head`, `--device`, `--json` |
| `microscope PATH` | Self-contained behavior snapshot or A/B comparison: input selector, top-k, entropy, margin, JSON export. | `--out`, `--input`, `--compare`, `--text`, `--input-ids`, `--capture`, `--top-k`, `--labels`, `--layers`, `--heads`, `--max-tokens`, `--max-passes`, `--device` |
| `serve` | Localhost-only workbench server with lazy tensor slicing and edits. | `--allow-root`, `--host`, `--port`, `--output-root`, `--max-request-size` |
| `audit PATH` | Verify a bundle against a manifest, budget limits or a published tensor-hash manifest. | `--manifest`, `--against`, `--max-parameters`, `--max-bytes`, `--json`, `--out` |
| `gguf PATH` | Inspect a GGUF header, quantization profile and effective bits-per-weight without decoding tensors. | `--json`, `--out` |
| `jspace PATH` | Local Jacobian analysis: sensitivity directions and J·δx. | `--input`, `--suggest`, `--delta`, `--max-passes`, `--json`, `--out` |
| `bench` | Run the WSP-Bench scripted baseline suite. | `--tasks`, `--reveal-hidden`, `--json`, `--out` |
| `mcp` | Run a stdio MCP server exposing the WSP tools. | `--allow-root`, `--read-only`, `--allow-any` |
| `fingerprint PATH` | Print the deterministic bundle hash. | none |

Every command accepts `--help`.

## Render modes

Token counts are conservative estimates based on roughly four characters per token.
They are not tokenizer counts. The JSON/text result reports `estimated_tokens`,
`truncated`, `included_tensors`, and `total_tensors`.

| Mode | What it shows | Use when |
| --- | --- | --- |
| `auto` | Tries `full`, then `cards`, `summary`, `topk`, subject to budget. | Default. |
| `full` | Every value, capped at `--full-max-elements` parameters (default 200,000). | Tiny models; exact arithmetic. |
| `summary` | One line per tensor with shape, norm, moments, sparsity, effective rank. | Fast orientation. |
| `cards` | A short natural-language card per tensor. | LLM reasoning about roles and anomalies. |
| `topk` | Largest-magnitude values with flat and multidimensional indices. | Targeted inspection of outliers. |
| `sparse` | Values above a magnitude quantile, capped by `--top-k`. | Sparse or pruned models. |

Example:

```bash
python -m wsp render model.safetensors --mode auto --budget 8000
python -m wsp render model.safetensors --mode topk --top-k 128 --budget 16000
```

## Interactive explorer

`wsp explore` writes one offline HTML file for visual inspection:

```bash
python -m wsp explore examples/tiny_mlp.json --out artifacts/tiny_mlp.html
```

Open it in a browser. It needs no server, network access, CDN, or build step. The
page embeds the bundle, its statistics, spectra, histograms, budgeted LLM renders,
and the manifest in a JSON payload. It is read-only.

What is linked:

- the tensor tree filters names and selects a tensor;
- the heatmap has a hover lens, zoom, and row/column selection;
- the inspector shows norms, moments, sparsity, effective rank, condition number,
  outlier rows/columns, and the current row/column norms;
- the LLM panel shows the selected tensor card, the global summary, or the global
  cards, with estimated tokens and truncation state;
- the JSON button exports the current selection, statistics, fingerprints, and
  manifest; the manifest button exports the base manifest;
- the URL hash restores tensor, view, mode, zoom, row, and column.

With an edited twin, add the diff toggle:

```bash
python -m wsp explore examples/tiny_mlp.json \
  --compare examples/tiny_mlp_edited.json \
  --out artifacts/tiny_mlp_compare.html
```

Base, edited, and delta views share the same canvas. The delta view is edited
minus base. Spectra and histograms switch to the edited or delta distribution when
available. Shape mismatches and missing tensors are labelled rather than guessed.

Keyboard: `+`/`-` zoom, `0` resets zoom, `j`/`k` move through tensors.

Phase 1 limits:

- the default cap is 200,000 embedded elements across base and compare bundles
  (`--max-elements`); larger bundles need the planned streaming server;
- display grids downsample to at most 512 x 512 and label the aggregation;
- 1-D, 3-D, and higher tensors are shown as an explicitly labelled flattened
  preview;
- SVD is skipped above `--max-svd-elements` (default one million elements);
- the page has a restrictive CSP, makes no network requests, and inserts tensor
  names as text rather than HTML.

The design and Phase 2-4 plan are in
[`../docs/10-web-studio.md`](../docs/10-web-studio.md).

## Edit operators

The toolbox exposes low-level primitives, not semantic guarantees.

| Operator | Operation | Required inputs |
| --- | --- | --- |
| `project_out` | Remove a normalized direction from a 2-D tensor. Output axis: `W <- W - s d (d^T W)`. Input axis: `W <- W - s (W d) d^T`. | `--tensor`, `--direction`, `--axis output\|input`, `--strength` |
| `scale` | Multiply selected rows, columns, or a 1-D slice by a factor. | `--tensor`, `--factor`, `--indices`, `--axis rows\|cols` |
| `rank1` | Add a rank-one update: `W <- W + s u v^T`. | `--tensor`, `--u`, `--v`, `--strength` |
| `prune` | Zero the smallest-magnitude weights by fraction. | `--tensor`, `--fraction` |

Directions and vectors can be `.npy`, `.json` (a list or an object with `data`,
`vector`, or `values`), or whitespace/comma-separated text.

Merge and graft:

```bash
# 50/50 interpolation.
python -m wsp merge base.npz other.npz --alpha 0.5 --out merged.npz

# Task arithmetic: base + alpha * (other - base).
python -m wsp merge base.npz other.npz --alpha 0.3 --mode task_arithmetic --out shifted.npz

# Copy two tensors from a donor.
python -m wsp graft base.npz donor.npz \
  --tensors layer1.weight,layer2.bias \
  --out grafted.npz
```

Integer tensors are edited in floating point and cast back; fractional results are
truncated, and the manifest records this.

## Manifests and reproducibility

Every `edit`, `merge`, and `graft` writes a JSON manifest next to the output by default
(`<out>.manifest.json`). A manifest contains:

- tool name and version, UTC timestamp, operator, and parameters;
- base and result fingerprints, parameter counts, and output byte counts;
- changed tensors with changed parameter counts and fractions;
- a `verification` block with status `not_run`;
- notes such as missing donor tensors or integer truncation.

Recommended logging for an experiment:

1. Pin the base model fingerprint before the edit.
2. Keep the command line, manifest, and output bundle together.
3. Record the behavioral panel, random seeds, and evaluation code separately.
4. Use `diff` to confirm the edit changed only what you intended.
5. Treat a manifest as provenance, not as evidence of success.

Fingerprints are SHA-256 over tensor names, shapes, dtypes, and raw row-major bytes.
They are deterministic for the same bundle contents. Manifests intentionally include a
timestamp, so manifest files themselves are not bit-identical across runs.

## LLM integration

The `llm/` directory contains:

- `tool_schemas.json`: OpenAI-style function-calling schemas for all nine tools;
- `wsp_tools.py`: a JSON-in/JSON-out adapter around the same implementation;
- `system_prompt.md`: a system prompt for a careful weight-space agent;
- `README.md`: integration notes, budgets, and guardrails.

Minimal example, run from `tools/`:

```python
import json
import sys

sys.path.insert(0, "llm")
from wsp_tools import run_tool

schemas = json.load(open("llm/tool_schemas.json"))
result = run_tool(
    "render_weights",
    {"path": "examples/tiny_mlp.json", "mode": "cards", "budget": 2000},
)
print(result["text"])
```

The adapter is **not a sandbox**. The harness must enforce path allowlists, output
directories, token budgets, step limits, and the no-training constraint. See
[`llm/README.md`](llm/README.md).

## Design principles

- **LLM-first rendering.** Weights are rendered under an explicit token budget, with
  truncation reported rather than silent.
- **Activation-free first.** Norms, spectra, sparsity, and deltas are cheap and often
  enough to form a hypothesis before spending a forward pass.
- **Small, explicit edits.** The primitives are easy to audit and compose.
- **Provenance by default.** Every write records what changed and what did not.
- **No hidden dependencies.** Core functionality needs only NumPy.
- **Deterministic text.** Ordering and formatting are stable for the same inputs.

## Testing

The test suite uses only the standard library and NumPy:

```bash
cd tools
python -m unittest discover -s tests -v
```

It covers JSON/NPZ/directory round-trips, fingerprints, statistics, diffs, all edit
operators, merge/graft, rendering budgets, the HTML report, the interactive
explorer payload and HTML, and the LLM adapter dispatch.

## Limitations

- **No behavioral evaluation.** The tools cannot tell you whether a model still works.
- **No training.** WSP edits here are structured weight transformations, not gradient
  descent.
- **The NumPy probe is an MLP adapter.** `wsp probe` runs forward passes for
  sequential MLPs; it does not infer arbitrary architectures.
- **The transformer probe is optional and narrow.** `wsp probe-hf` requires
  `torch` and `transformers`, loads only local model directories, supports causal
  LMs with standard hidden-state/attention outputs, and runs one input at a time.
  Attention capture is capped at 256 layer-head maps per request; select fewer
  layers or heads for larger models. It does not prove causality; head ablation
  measures an intervention effect.
- **Approximate token budgets.** Character-based estimates can differ from a real
  tokenizer by a factor of two or more on numeric text.
- **SVD is capped.** By default, tensors above one million elements skip spectral
  statistics; full rendering is capped at 200,000 parameters.
- **No sharded checkpoint resolution.** Index files and multi-file safetensors shards
  must be assembled first.
- **Quantization is not modeled.** Integer tensors are cast through floating point.
- **`.npz` metadata is a convention.** It lives under the reserved key
  `__wsp_metadata__`; other readers may expose it as a tensor unless they know the
  convention.
- **Directory output is not a generic `.npy` tree.** It includes `tensor_index.json`
  (and `metadata.json` when present); other readers should skip those files.
- **The HTML report is static.** No JavaScript, no external assets, no interactivity.
- **The explorer is a snapshot, not a live server.** It embeds values into one HTML
  file, defaults to a 200,000-element cap, downsamples large grids, and cannot run
  forward passes or apply edits.
- **The adapter is not a security boundary.** Sandboxing and path policy belong to the
  agent harness.

## Roadmap

Implemented:

- `serve`: localhost-only workbench with lazy tensor slices, edit preview, apply,
  on-demand explorer generation, validation and SSE sync (Phase 2 of
  [`../docs/10-web-studio.md`](../docs/10-web-studio.md));
- `probe` (P1): NumPy MLP forward passes, activations, logits, behavior, simple
  ablations and cache;
- `probe-hf` (P2-P3): optional transformer adapter with attention capture, logit
  lens and head-level ablation (Phase 3 of
  [`../docs/12-probe.md`](../docs/12-probe.md));
- `microscope` (M1-M5): self-contained snapshot with behavior panel, attention
  heatmaps, activation/logit-lens tables, ablation deltas, weight heatmaps and
  bidirectional linking; also available through `/api/microscope` on `wsp serve`
  ([plan](../docs/13-microscope.md));
- `audit`: manifest verification, budget accounting and finiteness checks;
- sharded safetensors and local Hugging Face checkpoint resolution (`load_bundle`
  reads `model.safetensors.index.json` / `pytorch_model.bin.index.json`);
- tokenizer-exact render budgets (`--tokenizer` on `wsp render`);
- stdio MCP wrapper (`wsp mcp --allow-root ...`) exposing the LLM adapter with
  path allowlists and an optional `--read-only` mode;
- streaming renders (`wsp render --stream`) and `bench` (WSP-Bench scripted
  baseline suite with hidden checks).

- H1-H6 of the WSP inspiration plan ([plan](../docs/15-inspiracion-plan.md)):
  explicit forward-pass budgets, direction ablations on HF, bit-exact tensor
  reconciliation (`audit --against`), a reproducible local case study
  ([case](../docs/16-caso-wsp.md)), A/B microscope snapshots (`--compare`) and
  a streaming comparison endpoint (`/api/compare/stream`).

Planned, not implemented:

- value-level linking between the served microscope and the live weight explorer
  (currently linked nominally via tensor names and embedded weight heatmaps).

See `../docs/04-toolbench.md` for the research specification and the representation
ladder these tools are meant to support.

## Repository map

```text
tools/
  wsp/                 core package and CLI
  llm/                 function schemas, adapter, agent prompt
  examples/            tiny synthetic weights and commands
  tests/               standard-library test suite
  pyproject.toml       packaging and optional extras
  requirements*.txt    dependency lists
```
