# 007 — Loop-direction removal at tiny scale

**Status:** complete
**Research line:** R3 (Editing)
**Claim level:** C1 (existence; synthetic instances, full logs)
**Owner:** unassigned

---

## Question

Does a direction found by bounded J-space search (`wspz search`) and removed
with `project_out` break a near-tie "loop" pathology in a tiny network, more
effectively than a norm-matched random direction? Does the edit generalize to
held-out inputs without changing unrelated behavior?

This is a local, controlled analogue of WSP Experiment 8 (removing a looping
direction from Qwen3.5-0.8B). It is **not** a replication of that model or its
benchmark gains.

## Hypothesis

- **H7.1:** On held-out loop inputs, the `wspz search` edit increases the logit
  margin and reduces entropy more than a norm-matched random `project_out` edit.
- **H7.2:** The search direction recovers the injected loop direction, and the
  edit is confined to one tensor.
- **H7.3:** Predictions on inputs where the model is already decisive
  (side-effect panel) are unchanged.

## Design

Model family: 5 seeds of a two-layer ReLU MLP (input 8, hidden 32, output 2;
354 parameters) constructed with an injected loop pathology:

- A unit direction `u` defines a one-dimensional "loop region".
- Hidden unit 0 is the only active unit on `x = t·u`; both output logits tie at
  `t = 1` (margin ~2e-7, entropy ~0.693).
- Other hidden rows are orthogonal to `u` and biased off.
- The loop unit has opposite output weights, so removing hidden unit 0's input
  projection leaves a margin of `a·alpha` for all scales.

Conditions per seed (all evaluated with `wspz probe --max-passes 1`):

| Condition | Edit |
| --- | --- |
| `base` | none |
| `search` | `wspz search` on `x = u`, goal `margin`, 3 candidates, **19 passes** (1 base + 17 jspace + 1 candidate) |
| `random_direction` | `project_out` on `layer1.weight` with a norm-matched random unit direction |
| `oracle` | `project_out` with the injected direction `u` (ground truth) |

Evaluation inputs: held-out loop scales `t ∈ {0.9, 0.95, 1.05, 1.1}` plus two
side-effect inputs where the model is already decisive (`-u` and a random
vector with negative `u` component). Primary metric: mean held-out margin
improvement over base. Secondary: entropy reduction, prediction agreement on
side-effect inputs, changed-parameter count, and direction alignment with `u`.
Confidence intervals: paired percentile bootstrap over seeds
(5000 resamples, 95%).

## Results

| Seed | Base margin at `t=1` | Search Δmargin | Random Δmargin | Oracle Δmargin | Alignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 2.4e-7 | 3.194 | -0.000 | 3.194 | 1.000000 |
| 101 | 2.4e-7 | 2.529 | 0.125 | 2.529 | 1.000000 |
| 102 | 4.8e-7 | 2.931 | 0.600 | 2.931 | 1.000000 |
| 103 | 2.4e-7 | 3.466 | -0.002 | 3.466 | 1.000000 |
| 104 | 4.8e-7 | 3.076 | -0.006 | 3.076 | 1.000000 |

Mean over 5 seeds, bootstrap 95% CI (Δmargin on held-out scales):

| Metric | Mean | 95% CI |
| --- | ---: | --- |
| Search `project_out` | **3.0394** | [2.7703, 3.3032] |
| Random direction control | 0.1433 | [-0.0034, 0.3839] |
| Oracle injected direction | 3.0394 | [2.7703, 3.3032] |
| Search − random (paired) | **2.8962** | [2.5105, 3.2819] |
| Search entropy reduction | 0.5255 | [0.4908, 0.5563] |

Additional observations:

- Search direction alignment with the injected `u`: **0.9999997** (recovers the
  loop direction from one probe input and 19 forward passes).
- Side-effect predictions: **100% agreement** with base on the 2 clear inputs per
  seed; max margin delta 7.0e-4 (f32 rounding on orthogonal rows).
- `changed_params` in `wspz search` report: 250–256 of 354 total parameters
  (all near-orthogonal `layer1.weight` coordinates pick up tiny f32 projection
  residuals; mathematically the edit is rank-one on one tensor).

## Decision

**Continue.** The bounded search pipeline finds and removes the injected loop
direction at toy scale, and the random-direction control does not explain the
effect. Next step: repeat with a natural loop behavior in a small real LM
(e.g. SmolLM2-135M-Instruct) and a pre-registered behavioral panel; this
synthetic task cannot support claims beyond C1 or about the original experiment.

## Reproduce

```bash
cd zig
zig build
cd ..
python3 experiments/007-loop-direction/run.py
```

Artifacts:

- `config.json` — pre-registered parameters.
- `logs/run.json` — run environment/budget record.
- `logs/results.jsonl` — one row per seed.
- `analysis/summary.json` — aggregates, bootstrap CIs and per-seed metrics.
- `artifacts/seed_*/` — base, search, random and oracle bundles plus search
  reports (small JSON files).

## Limits

- Synthetic MLP with an injected, known loop direction; not a found circuit.
- One probe input (`t=1`) chooses the direction; held-out scales share the same
  `u` axis, so generalization here is across scale, not across tasks.
- Margin/entropy on a single forward pass; no open-ended generation or benchmark
  evaluation, and no claim of causal mechanism beyond this intervention.
- The "loop" is a near-tie in output logits, not a token-level repetition loop.
