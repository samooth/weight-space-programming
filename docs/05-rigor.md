# Rigor: controls, baselines, statistics, and logging

Weight-space programming is unusually easy to overinterpret. The model can produce a confident, plausible story about a circuit that does not exist. A single impressive edit can be cherry-picked. A benchmark task can leak its answer through tensor names. This document defines the lab's evidentiary standard.

---

## 1. The claim ladder

Not every result supports the same claim. We classify claims into six levels and require the corresponding design.

| Level | Claim | Minimum design |
| --- | --- | --- |
| **C0. Anecdote** | "Look at this example" | One run, clearly labeled exploratory |
| **C1. Existence** | "This is possible" | Multiple seeds, at least two task instances, full logs |
| **C2. Generality** | "This works beyond the example" | Held-out tasks/architectures, pre-registered metrics |
| **C3. Mechanism** | "This is why it works" | Causal intervention, ablation, mediation analysis |
| **C4. Efficiency** | "This is better" | Budget-matched baselines, Pareto front, variance |
| **C5. Teachability** | "Humans can learn it" | Controlled study, transfer, retention, pre-registration |

A paper should state its highest claim level explicitly. A C1 result presented as C4 is a red flag.

---

## 2. Mandatory controls

### 2.1 Leakage controls

- **Metadata stripping:** remove tensor names, config names, training logs, file names, and comments that reveal the task.
- **Label permutation:** permute class labels consistently across weights and evaluation. A reader that relies on semantic labels should fail.
- **Architecture-only baseline:** give the reader the architecture but not the weights. If it succeeds, the task is leaking through the architecture.
- **Model-card baseline:** give the reader the model card or training description. If it matches weight-only performance, the weights add nothing.

### 2.2 Weight-transform controls

- **Function-preserving permutation:** permute hidden units and the corresponding rows/columns of adjacent layers. The function is unchanged; coordinate semantics are destroyed.
- **Function-preserving rotation:** apply a consistent orthogonal transform across adjacent layers. The function is unchanged; coordinate alignment is destroyed.
- **Quantization:** 8, 4, and 2 bits. Measures precision dependence.
- **Random network with matched spectra:** same shapes and singular-value distributions, random directions.
- **Shuffled weights:** permute weights within a tensor. Destroys structure but preserves the marginal distribution.

### 2.3 Edit controls

- **Random edit matched for sparsity and norm:** the most important baseline. If a random edit of the same size works, the "understanding" claim is unsupported.
- **Sham edit:** change weights in a way that should not affect the target behavior.
- **Original-network ceiling:** the best possible repair is the original network. Report the gap.
- **Fine-tuning baseline:** at matched compute or matched parameter change.
- **Ablation baseline:** zero or mean the component to see whether the edit is better than deletion.

### 2.4 Agent controls

- **Tool audit:** verify that the agent did not train, compute gradients, access the network, or read the evaluation.
- **No-tools condition:** the same prompt with tools disabled.
- **Budget-matched condition:** same tokens/forward passes as the baseline.
- **Prompt sensitivity:** at least two prompt variants; report the spread.
- **Model sensitivity:** at least two models when possible; do not generalize from one.

### 2.5 Human-study controls

- **Parallel test forms:** different items, matched difficulty.
- **Counterbalancing:** tool-condition order.
- **Held-out architecture:** transfer test.
- **Retention test:** one week later.
- **Blind scoring:** where possible.
- **Pre-registration:** hypotheses, tasks, and analysis plan before data collection.

---

## 3. Baselines

Every empirical claim needs at least the relevant baselines from this table.

| Baseline | What it controls for | When required |
| --- | --- | --- |
| Random edit (matched sparsity/norm) | "Any perturbation works" | Every edit claim |
| Random search | "Blind search is enough" | Every writing/edit claim |
| CMA-ES / ES | "Black-box optimization is enough" | Every efficiency claim |
| Bayesian optimization | "Sample-efficient search is enough" | Small-budget claims |
| Fine-tuning / LoRA | "Gradients are better" | Every practical edit claim |
| Activation steering | "Activation edits are easier" | Every behavior-removal claim |
| Logistic regression on weight stats | "Simple statistics are enough" | Every reading claim |
| Output-layer-only heuristic | "The answer is in the last layer" | Every reading claim |
| Architecture-only | "The architecture gives it away" | Every reading claim |
| Human expert | "A person could do this" | Human-comparison claims |

---

## 4. Statistics

- **Seeds:** at least 5 for generated tasks; report every seed, not the best.
- **Confidence intervals:** bootstrap 95% CIs for primary metrics.
- **Paired comparisons:** use paired tests when the same task instances are used across conditions.
- **Multiple comparisons:** Holm–Bonferroni or a pre-registered hierarchical model.
- **Effect sizes:** report Cohen's *d*, odds ratios, or risk differences, not just p-values.
- **Variance decomposition:** separate task variance, model variance, and run variance.
- **Failure taxonomy:** categorize failures; do not report only the mean.
- **Power:** for human studies, run a pilot and power the full study.
- **Pre-registration:** for confirmatory studies; exploratory work is labeled as such.

---

## 5. Logging standard

Every run must be replayable from its artifacts. The minimum set:

```text
run/
  README.md          # question, result, decision, limitations
  run.json           # model, version, seed, budget, environment, audit
  prompt.md          # exact prompt(s)
  events.jsonl       # messages, reasoning summaries, tool calls, outputs
  tool_calls.jsonl   # input, output, duration, allowed/forbidden
  weights/           # base and edited weights + manifest
  edits/             # patch and rationale
  eval/              # results, per-item outcomes, hidden data excluded
  notes.md           # anomalies, deviations, failed attempts
```

Rules:

- Log the **first** run, not only the final one.
- Log failed attempts and abandoned branches.
- Never edit a log after the fact; append a correction note.
- Include the exact model version and decoding parameters.
- Include the evaluation code and data hash.
- Redact secrets and personal data, not results.

---

## 6. Pre-registration template

For confirmatory experiments, fill this in before collecting data:

```text
Question:
Hypothesis (directional):
Primary metric:
Secondary metrics:
Task set and generation procedure:
Sample size and power justification:
Inclusion/exclusion criteria:
Conditions and randomization:
Analysis plan:
Stopping rule:
Known confounds:
Deviation log:
```

For human studies, add consent, recording, and data-management details.

---

## 7. Red-flag checklist

Before believing a WSP result, ask:

- [ ] Is the evaluation hidden from the agent?
- [ ] Are tensor names and metadata stripped?
- [ ] Is there an architecture-only baseline?
- [ ] Is there an output-layer-only baseline?
- [ ] Is there a random-edit baseline matched for sparsity?
- [ ] Is the budget matched against search and fine-tuning?
- [ ] Are there at least 5 seeds?
- [ ] Are all runs reported, including failures?
- [ ] Is the claimed circuit validated by ablation?
- [ ] Is the behavior measured on held-out inputs?
- [ ] Are side effects measured?
- [ ] Is the model version pinned?
- [ ] Can the run be replayed from the artifacts?
- [ ] Is the claim level stated honestly?
- [ ] For human studies: is there transfer, retention, and pre-registration?

If any box is unchecked, downgrade the claim.

---

## 8. Publication norms

- **Negative results:** publish them; they are the map's edges.
- **Compute reporting:** report tokens, forward passes, GPU-hours, and human-hours.
- **Artifacts:** release weights, prompts, logs, and evaluation code, subject to safety review.
- **Limitations:** a dedicated section, not a sentence.
- **Safety:** dual-use review before release; no turnkey harmful recipes.
- **Replication:** invite external replication; release the hidden-test API.
- **Authorship:** contributors who meet the standard criteria; tools and data have their own credits.

---

## 9. Reviewer checklist

Reviewers of WSP work should ask:

1. What is the claim level, and does the design support it?
2. What is the task-generation procedure, and could the model have seen it?
3. What is the budget, and is it matched?
4. What are the controls, and are they reported in the main paper?
5. Is the mechanism claim causal or narrative?
6. Are the edits sparse because they are precise, or because the task is easy?
7. Do the edits generalize beyond the reported benchmark?
8. Are side effects measured?
9. Can the result be reproduced from the artifacts?
10. Is the safety release appropriate?

The lab should apply this checklist to its own work before submission.
