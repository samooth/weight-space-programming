# LLM integration

This directory makes the WSP tools usable by an LLM agent without giving the model
raw filesystem or Python access.

| File | Role |
| --- | --- |
| `tool_schemas.json` | OpenAI-style function-calling schemas for nine tools. |
| `wsp_tools.py` | JSON-in/JSON-out adapter that dispatches to the `wsp` package. |
| `system_prompt.md` | A system prompt for a careful weight-space agent. |

## The tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `list_tensors` | `path` | Tensor names, shapes, dtypes, sizes. |
| `inspect_weights` | `path`, `top_k`, `max_svd_elements`, `compute_svd` | Per-tensor statistics and a bundle summary. |
| `render_weights` | `path`, `mode`, `budget`, `top_k`, `full_max_elements` | Budgeted text plus token/truncation metadata. |
| `diff_weights` | `base`, `edited`, `top_k`, `compute_svd` | Changed counts, delta norms, delta rank, top movers. |
| `apply_edit` | `path`, `op`, `tensor`, `out`, plus operator arguments | Output path, manifest path, and manifest. |
| `merge_models` | `base`, `other`, `out`, `alpha`, `mode` | Output path, manifest path, and manifest. |
| `graft_tensors` | `base`, `donor`, `out`, `tensor_names` | Output path, manifest path, and manifest. |
| `write_html_report` | `path`, `out`, `title`, `max_heatmap`, `top_k` | HTML path. |
| `fingerprint_model` | `path` | Deterministic SHA-256 fingerprint. |

All tools accept `unsafe_torch_load` (default `false`). Keep it `false` unless the
checkpoint is trusted and the harness has explicitly approved the exception.

## Minimal dispatch

Run from the `tools/` directory, or install the package first:

```python
import json
import sys

sys.path.insert(0, "llm")
from wsp_tools import run_tool

with open("llm/tool_schemas.json", encoding="utf-8") as handle:
    schemas = json.load(handle)

result = run_tool(
    "inspect_weights",
    {"path": "examples/tiny_mlp.json", "top_k": 4},
)
print(result["summary"]["total_parameters"])
```

`run_tool` raises `wsp.errors.WspError` for an unknown tool, a bad argument name, or a
user-facing failure. A harness should catch it and return a structured error to the
model instead of crashing the episode.

## Agent loop

The harness owns the loop; the model only chooses tools and arguments.

```python
messages = [
    {"role": "system", "content": open("llm/system_prompt.md").read()},
    {"role": "user", "content": task},
]

for step in range(max_steps):
    response = model.chat(messages, tools=schemas)
    messages.append(response.message)

    if not response.tool_calls:
        break

    for call in response.tool_calls:
        try:
            output = run_tool(call.name, call.arguments)
            messages.append(tool_result(call.id, output))
        except Exception as exc:
            messages.append(tool_error(call.id, str(exc)))
```

## Harness guardrails

The adapter is deliberately **not** a sandbox. Enforce these in the harness:

1. **Path allowlist.** Only allow reads from a frozen input directory and writes to an
   empty, per-episode output directory. Resolve symlinks and reject `..` escapes.
2. **No `unsafe_torch_load`.** Remove it from the schema or force it to `false`.
3. **Budget limits.** Cap `budget` (for example 32k estimated tokens per render), cap
   `top_k`, and cap the number of tool calls per episode.
4. **Step and time limits.** Abort loops that repeat the same inspection or diff.
5. **Output review.** Before accepting an edit, require `diff_weights` and a
   behavioral evaluation selected by the harness, not by the model.
6. **Artifact logging.** Record every call, argument, result, manifest, and output
   fingerprint. The manifest is part of the result.
7. **Frozen evaluator.** The model must not see or modify the evaluation set or the
   scoring code.
8. **No training APIs.** The adapter contains no optimizer step and no data loader.

## Recommended agent workflow

1. `fingerprint_model` the base bundle and record it.
2. `list_tensors` to learn the layout.
3. `render_weights` in `summary` or `cards` mode at a small budget.
4. Form one explicit hypothesis about a tensor, row, column, direction, or scale.
5. `inspect_weights` on the relevant tensors with a tighter `top_k`.
6. Choose the **smallest** edit that could test the hypothesis.
7. `apply_edit` to a new output path; never overwrite the base.
8. `diff_weights` base against the output and check the changed fraction.
9. Hand the output to the harness's behavioral panel. The tools cannot do this.
10. Report the result with the claim level, budget, fingerprint, and manifest.

If the first edit is null or harmful, prefer a smaller strength, a different axis, or a
different tensor over a larger blind edit.

## Budget ladder

| Budget | Appropriate use |
| --- | --- |
| 1k-2k | One-line tensor summary; name the model and major blocks. |
| 4k-8k | Cards for a small model, or summaries plus targeted top-k rows. |
| 16k-32k | Multiple targeted tensors; top-k values with indices. |
| 64k+ | Full weights for a tiny model or a narrow tensor slice. |

`full` mode refuses bundles above `full_max_elements` (default 200,000 parameters).
Rendering reports `truncated` and `estimated_tokens`; never assume the model saw all
weights.

## Claim discipline

The tools produce **observations**, not behavioral claims. Use the repository's claim
ladder:

- C0: a weight statistic or a one-off edit;
- C1: a measurable behavioral change on a held-out panel;
- C2: a dose-response or counterfactual control;
- C3: replication across seeds or checkpoints;
- C4: a mechanism that predicts new edits;
- C5: a general, transferable programming recipe.

A manifest with `verification.status = "not_run"` supports only C0. Do not let the
model describe it as a working edit.

## Security and failure modes

- **Path traversal:** the adapter passes paths straight through; the harness must
  resolve and allowlist them.
- **Resource exhaustion:** large SVDs, full renders, and directory scans can be
  expensive. Cap sizes and use `max_svd_elements`.
- **Malicious checkpoints:** prefer `.npz`, `.json`, and `.safetensors`; PyTorch
  pickles can execute code. Keep safe loading on.
- **Silent dtype loss:** integer tensors truncate fractional edits; read the manifest
  notes.
- **False confidence:** activation-free statistics cannot establish that a behavior
  changed. Always run the panel.

See `../../docs/06-safety.md` for the research safety posture and
`../../docs/05-rigor.md` for the controls expected around an edit.
