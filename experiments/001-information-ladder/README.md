# 001 — Information ladder

**Status:** proposed
**Research line:** R1 (Reading)
**Claim level targeted:** C2 (generality)
**Owner:** unassigned

---

## Question

Which representations of a neural network carry behavior-relevant information, and what is a reader actually using when it identifies a behavior?

## Hypothesis

- **H1.1:** Readers exploit coordinate-aligned structure (channel roles, row/column semantics, output-layer layout) more than permutation-invariant summaries.
- **H1.4:** Weight-only accuracy degrades with model size, but inspection and probing tools flatten the curve at a fixed budget.

**Prediction:** accuracy stays high through function-preserving permutation only if the reader uses invariant structure; it collapses at permutation if the reader uses coordinate semantics. Survival at summary-statistics-only means the task is too easy.

## Why it matters

This is the foundation of every reading claim. If behavior identification works only because the output layer leaks the answer, or because tensor names contain the task, the capability is much narrower than it appears.

## Design

### Tasks

1. **Game identification:** four policies with identical architecture, trained on four different games.
2. **Shape identification:** three diffusion models trained on circle, triangle, and square.
3. **Language identification:** three tiny transformers trained on three synthetic languages; input and output layers removed.
4. **Truth-table prediction:** tiny MLPs implementing Boolean functions; exhaustive evaluation.

### Conditions

| Level | Condition | What it tests |
| --- | --- | --- |
| L0 | Full weights | Baseline |
| L1 | Architecture + weights, metadata stripped | Leakage from names/config |
| L2 | Middle layers only | Reliance on input/output layers |
| L3 | Function-preserving hidden-unit permutation | Coordinate semantics |
| L4 | Function-preserving orthogonal rotation | Coordinate alignment vs geometry |
| L5 | Quantization to 8/4/2 bits | Precision requirements |
| L6 | Summary statistics only (norms, spectra, means) | Task difficulty / leakage |
| L7 | Random network with matched spectra | Prior and format controls |

### Transform notes

- **Permutation:** permute hidden units and the corresponding rows/columns of adjacent layers so the function is unchanged. For transformers, permute residual-stream dimensions consistently across all read/write matrices, or permute heads within a layer.
- **Rotation:** apply a consistent orthogonal transform `Q` to a hidden space and `Qᵀ` to the next layer's input. The function is unchanged; coordinate alignment is destroyed.
- **Quantization:** per-tensor symmetric quantization with a reported scale; evaluate at 8, 4, and 2 bits.
- **Summary statistics:** norms, means, standard deviations, singular values, sparsity, and per-layer aggregates only.
- **Random network:** same architecture and matched singular-value spectra, random directions.

### Readers

- At least two open models under different prompting regimes.
- One API model if available.
- A logistic-regression baseline on weight statistics.
- A human subset (3–5 participants) for a qualitative comparison.

### Budget

- In-context regime: one prompt, a fixed token budget (record exact count).
- Tool regime: a sandbox with chunked access, a fixed wall-clock limit, and no forward passes.
- No metadata, no evaluation access, no training.

## Metrics

- Behavior-identification accuracy and calibration (Brier, ECE).
- Truth-table exact match and per-input accuracy.
- Tokens, tool calls, and wall-clock.
- Accuracy versus representation level (the information curve).

## Controls

- Metadata stripping.
- Architecture-only baseline.
- Output-layer-only baseline.
- Label permutation.
- Random-network control.
- Multiple seeds and prompt variants.
- No-tools audit.

## Baselines

- Logistic regression / gradient-boosted trees on weight statistics.
- A human expert given the same representation.
- Chance.

## Analysis

Mixed-effects logistic regression of accuracy on representation level, task, and reader, with random intercepts for task instance. Bootstrap confidence intervals. Report the full curve, not just the endpoint.

## Deliverable

- A representation-information curve for each task family.
- A public read-task suite.
- A short report: which representations preserve which information, and which controls matter most.

## Kill criterion

- If L6 (summary statistics only) matches L0 on every task, the tasks are too easy. Redesign them before drawing conclusions.
- If L3 (permutation) destroys all accuracy, that is a finding about coordinate dependence, not a failure. Report it and adjust the claim.

## Dependencies

- Task suite for games, shapes, languages, and Boolean functions.
- `wsp.render` and `wsp.inspect`.
- Logging standard and a scripted baseline runner.

## Open questions

- How do we make function-preserving transforms for transformers without changing behavior numerically?
- What is the right token budget for a fair comparison across model sizes?
- Can a reader succeed with a representation it has never seen during prompting?
