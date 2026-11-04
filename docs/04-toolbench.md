# WSP Toolbench: tools for making weight space legible and editable

## Philosophy

A tool is a **representation plus an action**. A heatmap that only looks pretty is not a tool. A counterfactual that changes one weight and shows the behavioral result is.

The toolbench serves two users with the same interfaces:

- **LLM agents**, which need compact, structured, budget-aware representations and safe edit primitives.
- **Humans**, who need linked views, progressive disclosure, and causal feedback.

Designing for both is not a compromise. It forces us to separate what is essential to the computation from what is merely convenient for one kind of reader.

---

## 1. Design principles

1. **Causal over decorative.** Every view should support an intervention or a prediction.
2. **Linked views.** Behavior, computation, and parameters stay synchronized.
3. **Budget-aware.** Every representation has a token or pixel cost; the tool reports it.
4. **Diff-first.** Comparing models means showing the delta, not two dumps.
5. **Provenance by default.** Every edit produces a manifest with the operator, indices, values, base hash, and verification.
6. **Parity.** If an LLM can do it through the tool, a human should be able to do it too, and vice versa.
7. **Progressive disclosure.** Model → layer → head/neuron → weight, with summaries at each level.
8. **Uncertainty is visible.** Mark lossy summaries and unverified claims.
9. **No hidden state.** The tool never silently changes the model or the evaluation.
10. **Reproducible.** A tool call can be replayed from its recorded inputs.

---

## 2. The representation ladder

Reading and writing weights requires choosing a representation. The ladder runs from raw numbers to interactive counterfactuals. Each level trades information for accessibility.

| Level | Representation | Typical use | Strength | Risk |
| --- | --- | --- | --- | --- |
| **L0** | Raw tensors | Full fidelity, small nets | No information loss | Does not fit context; hard for humans |
| **L1** | Statistics (norm, mean, std, sparsity, rank) | Screening, anomaly detection | Cheap, comparable | Loses structure |
| **L2** | Visual heatmaps and spectra | Human inspection | Reveals patterns | Misleading without labels |
| **L3** | Structural summaries (per-head, per-neuron, per-layer) | LLM context, human zoom | Compact, interpretable | Summaries can hide exceptions |
| **L4** | Diffs (changed tensors, subspaces, neurons) | Comparing models, auditing edits | Focuses attention | Needs a base model |
| **L5** | Natural-language hypotheses | Agent reasoning, human teaching | Accessible | Hallucination risk |
| **L6** | Interactive counterfactuals | Causal learning, debugging | Builds real understanding | Expensive; needs infrastructure |

**Hypothesis to test (R1):** the best representation depends on the task. Behavior identification may work at L3; circuit localization may require L0/L4 plus L6; auditing may work at L4.

---

## 3. Tool specifications

The command names below define the contract. The v0.1 implementation covers a subset;
the implementation note below and [`tools/README.md`](../tools/README.md) list what
exists today.

> **Implementation note (v0.1).** `tools/` now ships a dependency-light subset:
> canonical manifests, activation-free inspection, budgeted rendering, semantic
> diffs, four edit primitives (`project_out`, `scale`, `rank1`, `prune`), merge,
> graft, and a static HTML report. `probe`, `microscope`, `bench`, and `audit`
> remain specifications. See [`tools/README.md`](../tools/README.md).

### 3.1 `wsp.weights` — canonical model manifest

**Job:** describe a model in a way that both humans and agents can reason about.

**Inputs:** checkpoint files, optional architecture definition.

**Outputs:**

- Tensor tree: names, shapes, dtypes, parameter counts, hashes.
- Architecture graph: layers, connections, parameter sharing.
- Optional provenance: training data, optimizer, seed, parent model.
- Rendering costs: token count for each representation level.

**First milestone:** load a `state_dict`-like artifact and emit a deterministic manifest.

**Risks:** name conventions vary across frameworks; the manifest must not assume PyTorch.

---

### 3.2 `wsp.inspect` — structural and statistical inspection

**Job:** answer "what is in these weights?" without running the model.

**Outputs:**

- Per-tensor: norm, mean, std, min/max, sparsity, effective rank, spectral entropy, top singular values.
- Per-neuron/head: incoming/outgoing norms, dead units, outlier channels, head summary cards.
- Anomalies: unusually large rows, collapsed subspaces, duplicated neurons, rank-deficient layers.
- Cross-layer: residual-stream alignment, weight similarity, layer-wise effective rank.

**Human view:** sortable tables, heatmaps, spectra.

**Agent view:** JSON with stable keys and short natural-language summaries.

**First milestone:** a report that ranks tensors by "interestingness" (deviation from architecture-matched random initialization).

**Risks:** statistics can be misleading; always pair with a behavioral probe.

---

### 3.3 `wsp.render` — budgeted representations for LLM context

**Job:** turn weights into text an LLM can read, under a token budget.

**Modes:**

- `full` — all weights, for tiny networks.
- `quantized` — fixed-point or logarithmic quantization.
- `summary` — per-tensor and per-head statistics.
- `sparse` — top-k weights by magnitude or by deviation from initialization.
- `diff` — only the delta between two models.
- `structured` — natural-language cards per layer/head/neuron.
- `adaptive` — allocate the budget to the tensors most likely to matter for the query.

**Requirements:**

- Deterministic ordering.
- Explicit precision and rounding.
- Token count reported before generation.
- A "lossiness" note describing what was omitted.
- No metadata leakage unless requested.

**First milestone:** render a 17k-parameter policy in full and in three budgeted modes; verify that a reader can still identify the task in the full mode.

**Risks:** adaptive rendering can encode the answer through selection. Controls must compare against random allocation at the same budget.

---

### 3.4 `wsp.diff` — semantic weight diff

**Job:** explain what changed between two models.

**Outputs:**

- Changed tensors and fraction of parameters changed.
- Per-tensor delta norm, relative delta, sparsity pattern.
- SVD of ΔW: top directions, singular values, subspace angles.
- Neuron/head ranking by contribution to the delta.
- Alignment with known directions (e.g., a candidate behavior direction).
- Behavioral correlation: which changes co-occur with which behavior deltas.

**Human view:** side-by-side heatmaps, delta ghost, ranked list of changed substructures.

**Agent view:** compact JSON plus a short narrative.

**First milestone:** given a base and an edited model, recover the edited tensors and rank the changed neurons correctly.

**Risks:** a large delta can be behaviorally irrelevant; a tiny delta can be causal. Always pair with a behavioral panel.

---

### 3.5 `wsp.edit` — safe edit primitives

**Job:** apply a structured weight change and produce a verifiable manifest.

**Operators (v0):**

| Operator | What it does | Typical use |
| --- | --- | --- |
| `project_out` | Remove a direction from a weight matrix | Remove a behavior direction |
| `rank1_patch` | Add a rank-1 update | Amplify or suppress a feature |
| `scale_rows` / `scale_cols` | Scale selected neurons | Adjust gain |
| `add_path` | Add connections through existing units | Create a new routing path |
| `prune` | Zero selected weights/neurons | Ablate a component |
| `graft` | Copy a substructure from another model | Transfer a circuit |
| `interpolate` | Blend two models | Task arithmetic / merging |
| `quantize` | Reduce precision | Audit robustness |

**Every edit returns:**

- The edited weights (or a patch).
- A manifest: operator, target tensors, indices, values, base hash, rationale.
- A predicted effect (optional).
- A verification plan: behavioral panel, causal check, side-effect battery.
- A rollback handle.

**First milestone:** implement three operators and verify that `project_out` reproduces a known direction-removal result on a toy model.

**Risks:** silent shape/broadcast errors; edits that pass the target eval but break unrelated behavior. The manifest and side-effect panel are mandatory.

---

### 3.6 `wsp.probe` — instrumented evaluation with a budget

**Job:** let a reader or editor observe the model under a controlled budget, without training.

**Capabilities:**

- Forward passes with a fixed batch size.
- Activation capture at selected layers.
- Attention-pattern capture.
- Logit lens / tuned lens.
- Causal tracing: corrupt an input, restore an activation, measure the effect.
- Ablation: zero, mean, or resample a component.
- Behavioral panels: target task, unrelated capabilities, safety canaries.

**Budget enforcement:**

- Count forward passes and tokens.
- Refuse gradient computation and training loops.
- Log every call.
- Enforce a wall-clock limit.

**First milestone:** a probe that captures attention patterns for a tiny transformer and exports them in a human- and agent-readable format.

**Risks:** the probe can leak the evaluation; the agent must not see hidden test items.

---

### 3.7 `wsp.microscope` — human interactive UI

**Job:** make weight space learnable and debuggable for a person.

**Views:**

- **Behavior pane:** input, output, rollout, logits, side-effect panel.
- **Computation pane:** activations, attention patterns, causal trace.
- **Parameters pane:** tensor tree, heatmaps, spectra, neuron/head cards, diff view.

**Interactions:**

- Click to link across panes.
- Semantic zoom.
- Prediction mode with confidence.
- Counterfactual edit with undo/redo and branch comparison.
- Diff ghost: overlay base and edited behavior.
- Hint ladder.
- Export: a run manifest and a shareable snapshot.

**First milestone:** a read-only prototype for a tiny transformer that links a selected head to its attention pattern and its QK/OV weights.

**Risks:** visual clutter; misleading color scales; too much freedom without guidance. Usability testing is required before the human study.

---

### 3.8 `wsp.bench` — task runner and scorer

**Job:** run WSP-Bench trials reproducibly.

**Capabilities:**

- Load a task spec.
- Enforce observability and budget.
- Run an agent or a human session.
- Score with hidden evaluation.
- Write the logging standard from [`02-benchmark.md`](02-benchmark.md).
- Produce Pareto fronts and failure taxonomies.

**First milestone:** run the read-task suite with a scripted baseline and a random baseline.

**Risks:** evaluation leakage; non-deterministic scoring; agent-specific adapters that are not comparable.

---

### 3.9 `wsp.audit` — detection and provenance

**Job:** detect, attribute, and verify weight-level manipulation.

**Capabilities:**

- Hash and manifest verification.
- Diff audit: flag unusual sparsity patterns, outlier rows, subspace edits.
- Backdoor scan: canary probes, anomaly detection, behavioral panels.
- Safety side-effect battery.
- Report generation for release review.

**First milestone:** detect a canary backdoor in a tiny LM from weights plus a small probe set.

**Risks:** false confidence; a clean audit is not proof of safety. Reports must state coverage and limitations.

---

## 4. Agent harness requirements

An agent using the toolbench must be:

- **Sandboxed:** no network, restricted filesystem, no package installation.
- **Budgeted:** explicit tokens, forward passes, wall-clock, and disk.
- **Audited:** every tool call logged with input, output, duration, and whether it could train or compute gradients.
- **Non-training:** no optimizer steps, no gradient accumulation, no fine-tuning. If a task allows training, it is a different task family.
- **Reproducible:** model version, seed, prompt, and tool versions pinned.
- **Interruptible:** a human can stop a run and inspect the state.

The harness should be model-agnostic: it can drive a local open model, an API model, or a human via the microscope.

---

## 5. Human–agent parity

The same primitives should be exposed to both users:

| Primitive | Agent interface | Human interface |
| --- | --- | --- |
| Inspect | JSON report | Sortable table / heatmap |
| Render | Text under token budget | Zoomable visualization |
| Diff | Structured delta | Side-by-side + ghost |
| Edit | Manifest-producing function | Slider / direct manipulation |
| Probe | Budgeted forward passes | Run button + activation pane |
| Verify | Automated panel | Side-effect dashboard |

Parity has a research benefit: it lets us compare humans and agents on the same task, with the same information and budget. That is the core of R4/R7.

---

## 6. Open design questions

1. What is the right **unit of explanation** for an LLM: a tensor, a neuron, a head, a circuit, or a natural-language card?
2. How do we render a 10⁸-parameter model without adaptive selection leaking the answer?
3. Can a diff be **causally ranked** without running the model?
4. What visual encoding best conveys a high-dimensional subspace to a human?
5. How do we show **uncertainty** about a circuit claim without overwhelming the user?
6. Should the microscope be a notebook, a web app, or both?
7. How do we make edits **reversible and attributable** across tools and file formats?
8. What is the minimum viable toolset for an outside group to replicate a WSP result?

---

## 7. Build order

1. `weights` + `inspect` + `render` (read path).
2. `diff` (compare and audit path).
3. `probe` (causal path).
4. `edit` (write path, with manifests).
5. `bench` (evaluation path).
6. `microscope` (human path).
7. `audit` (safety path).

The first three are enough to run R1. The fourth is enough for R3. The sixth is needed for R4. The seventh should be designed alongside the fourth, not after it.
