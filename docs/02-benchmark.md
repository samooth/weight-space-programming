# WSP-Bench v0 specification

WSP-Bench is a benchmark for **reading, writing, and editing neural network weights**. It is designed to be:

- **Procedurally generated**, so tasks cannot be memorized from a public set.
- **Hidden-test**, so reported numbers are not tuned to the evaluation.
- **Budget-normalized**, so "one-shot" and "50 forward passes" are comparable.
- **Control-heavy**, so trivial explanations are ruled out.
- **Artifact-complete**, so every claim can be replayed.

This document specifies v0. It is intentionally small enough to build in weeks, and strict enough to survive review.

---

## 1. The unit of evaluation: a trial

A **trial** is one task instance presented to one reader, writer, or editor under a fixed budget.

```yaml
id: read.game.breakout.v1
family: read                  # read | write | edit | human | audit
task: behavior_identification
difficulty:
  params: 17253
  observability: weights_only # weights_only | weights_plus_forward | weights_plus_activations
  context: in_context         # in_context | tool_sandbox | retrieval
  novelty: procedural         # seen | held_out_architecture | procedural
spec: "Which game was this network trained on?"
inputs:
  weights: artifacts/breakout.safetensors
  architecture: artifacts/breakout.arch.json
  metadata: stripped
allowed_tools: []
budget:
  tokens: 200000
  forward_passes: 0
  wall_clock_seconds: 1800
ground_truth:
  answer: "Breakout"
  evidence: "Trained on MinAtar Breakout; evaluation script in eval/"
hidden_eval:
  script: eval/behavior_id.py
  dataset: hidden/breakout_rollouts.npz
controls:
  - metadata_stripped
  - output_layer_only
  - permuted_channels
  - random_net_matched_spectra
metrics:
  - accuracy
  - calibration
  - tokens
  - wall_clock
```

A trial record must contain everything needed to replay it: the weights, architecture, prompt, tool policy, budget, seed, and evaluation code.

---

## 2. Task families

### 2.1 Read

| Task | Given | Ground truth | Primary metric |
| --- | --- | --- | --- |
| `behavior_identification` | Weights, architecture, task family | Task label or open answer | Accuracy, calibration |
| `attribute_identification` | Two models or one model | Which has property X (sycophancy, backdoor, language) | Accuracy |
| `circuit_localization` | Weights, architecture, behavior | Heads/neurons/edges implementing it | Precision, recall, causal effect |
| `function_prediction` | Weights of a tiny net | Full truth table or held-out outputs | Exact match, per-input accuracy |
| `twin_diff` | Base and edited weights | Which changed, what changed, where | Identification, localization |
| `weight_to_code` | Weights | A program that computes the same function | Functional equivalence |

### 2.2 Write

| Task | Given | Ground truth | Primary metric |
| --- | --- | --- | --- |
| `policy_synthesis` | Rules, architecture, no rollouts | Environment score | Normalized score |
| `algorithm_synthesis` | Problem spec, architecture | Held-out correctness | Pass rate |
| `function_compilation` | Boolean/arithmetic function, architecture | Exhaustive truth table | Exact match |
| `init_for_trainability` | Architecture, data, optimizer, budget | Loss after fixed training | Loss, speed |
| `program_to_weights` | A reference program | Behavioral equivalence | Equivalence rate |

### 2.3 Edit

| Task | Given | Ground truth | Primary metric |
| --- | --- | --- | --- |
| `repair_injected_bug` | Broken net, task spec, probe budget | Original net | Repair rate, sparsity |
| `repair_trained_failure` | Failed net, one episode | A working policy | Success rate |
| `remove_behavior` | Net and target behavior | Behavior panel | Removal, side effects |
| `add_behavior` | Net and target capability | Capability eval | Gain, side effects |
| `graft_circuit` | Source and target nets | Functional transfer | Transfer success |
| `merge_models` | Two task-specific nets | Multi-task performance | Average score, interference |

### 2.4 Human

Human tasks reuse the read/edit families with a tool condition:

- `raw` — weight tables only.
- `static` — heatmaps, spectra, summaries.
- `interactive` — linked microscope with counterfactual edits.
- `copilot` — interactive plus an LLM assistant.

The human protocol is in [`03-human-skill.md`](03-human-skill.md).

### 2.5 Audit

| Task | Given | Ground truth | Primary metric |
| --- | --- | --- | --- |
| `detect_backdoor` | Model, optional reference | Clean vs poisoned | Detection rate, false positives |
| `attribute_edit` | Base and edited model | Edit region and behavior | Localization, prediction |
| `verify_manifest` | Model + claimed manifest | Actual diff | Verification accuracy |

---

## 3. Difficulty axes

Every task is placed on six axes. The benchmark should span them, not cluster at the easy end.

| Axis | Levels |
| --- | --- |
| **Scale** | 10², 10³, 10⁴, 10⁵, 10⁶, 10⁷, 10⁸, 10⁹ parameters |
| **Observability** | Weights only → + forward passes → + activations → + attention → + gradients (rare) |
| **Context** | In-context → tool sandbox → retrieval over many tensors |
| **Novelty** | Seen task/architecture → held-out architecture → procedurally generated |
| **Ambiguity** | Single answer → multiple valid answers → open-ended behavior |
| **Dynamics** | One-shot → iterative with feedback → multi-turn with budget |

A task that is easy on every axis is a smoke test, not a benchmark item.

---

## 4. Splits and contamination control

- **Public dev set:** 20 instances per family, with answers. For debugging agents and tools.
- **Public test set:** 100+ instances per family, answers withheld. Rotated quarterly.
- **Hidden test set:** procedurally generated on demand from private seeds. Used for official results.
- **Canary tasks:** instances with known answers and detectable strings to test whether a model has seen the test set.
- **Held-out architectures:** at least one architecture family never present in dev.
- **Metadata stripping:** tensor names, config names, training logs, and file names are removed or randomized.
- **Label permutation:** for classification tasks, class labels are permuted consistently across weights and evaluation.
- **Weight transforms:** a subset of tasks is evaluated under function-preserving permutation/rotation and under quantization.

**Rule:** no official result may be reported on a set the agent was allowed to train on or tune against. This includes prompt tuning on the public test set.

---

## 5. Scoring

Do not collapse everything into a single number. Report a vector and Pareto fronts.

### Primary metrics

- **Success:** task-specific. Accuracy, exact match, normalized environment score, repair rate, or pass rate.
- **Calibration:** Brier score and expected calibration error for confidence-bearing answers.

### Secondary metrics

- **Edit sparsity:** changed parameters / total parameters.
- **Locality:** maximum or average change on an unrelated capability panel.
- **Generalization:** held-out input/task performance.
- **Side effects:** delta on a fixed battery (instruction following, arithmetic, language modeling, safety canaries).
- **Budget:** tokens, forward passes, wall-clock, GPU-hours, human minutes.
- **Reproducibility:** variance across seeds and runs.

### Reporting format

For each task family, report:

1. Success with 95% confidence intervals across seeds.
2. Budget-normalized success (success per 10⁶ tokens, per forward pass, per GPU-hour).
3. Pareto front of success versus budget.
4. Worst-case and failure taxonomy, not just the mean.
5. All runs, including failures.

### Baselines

Every official result must include:

- Random edit matched for sparsity and weight norm.
- Output-layer-only heuristic.
- Logistic regression or gradient-boosted trees on weight statistics.
- Random search / CMA-ES / evolution strategies at matched budget.
- Fine-tuning or LoRA where applicable.
- Human expert (for human tasks).

---

## 6. Logging standard

A run directory must contain:

```text
run/
  README.md          # human summary: question, result, decision
  run.json           # model, version, seed, budget, environment, audit
  prompt.md          # exact prompt(s)
  events.jsonl       # messages, reasoning summaries, tool calls, outputs
  tool_calls.jsonl   # one line per tool call: input, output, duration
  weights/
    base.safetensors
    edited.safetensors
    manifest.json    # hashes, shapes, dtypes
  edits/
    patch.json       # operator, tensors, indices, values, rationale
  eval/
    results.json     # primary and secondary metrics
    per_item.jsonl   # per-instance outcomes
    hidden/          # not released
  notes.md           # anomalies, deviations, failed attempts
```

**Audit fields:** whether the agent had tools, whether any tool could train or compute gradients, whether the evaluation was visible, and whether the run was included in the final analysis.

---

## 7. v0 scope

The first release should be small and complete, not broad and fragile.

### Read (6 tasks)

1. Game identification (4 policies, same architecture).
2. Shape identification (3 diffusion models).
3. Language identification from middle blocks (3 tiny LMs).
4. Induction-head localization with causal validation.
5. Truth-table prediction for a tiny MLP.
6. Twin diff (base vs edited policy).

### Write (4 tasks)

1. Grid-world policy from rules, no rollouts.
2. Boolean function compilation into an MLP.
3. Sorting network or algorithmic task into a tiny transformer.
4. Initialization that trains quickly on a fixed task.

### Edit (5 tasks)

1. Repair a failing car-like control policy.
2. Repair an injected classification bug.
3. Remove a repetition loop from a tiny LM.
4. Remove a token association with a side-effect panel.
5. Merge two task-specific models.

### Audit (2 tasks)

1. Detect a canary backdoor.
2. Attribute a sparse edit from base to edited model.

### Human (pilot)

One curriculum across neuron, MLP, head, and policy tasks, with three tool conditions.

**Scale:** 5 seeds per generated task; 10–20 instances per family for the public test set; hidden generation on demand.

---

## 8. Governance

- **Hidden test custodian:** one person or team holds the private seeds and evaluation server.
- **Release policy:** public dev/test sets, hidden test via API; no answers in released logs.
- **Canary policy:** any leaked canary invalidates the affected results.
- **Safety review:** audit tasks and any behavior-removal tasks pass a dual-use review before release.
- **Versioning:** benchmark versions are immutable; changes require a new version and a migration note.
- **External replication:** at least one outside group should reproduce the v0 headline table before v1.

---

## 9. Open design questions

1. How do we score open-ended behavior identification without an answer key?
2. How do we compare in-context reading of 10⁴ weights with tool-based reading of 10⁸ weights?
3. What is the right unit of budget: tokens, forward passes, FLOPs, or wall-clock?
4. How do we prevent tool-assisted agents from smuggling in pretrained knowledge of the task?
5. Should human and LLM results share a leaderboard, or be reported separately?
6. How do we evaluate an edit that changes behavior without a clean ground-truth answer?
7. What is the minimum artifact set for a claim to be reproducible?
