# Research agenda

This document defines the lab's research lines. Each line is a portfolio, not a promise. Each has a core question, falsifiable hypotheses, a first experiment, metrics, controls, a deliverable, and a **kill criterion** — the observation that would make us stop or reframe the line.

The lines are deliberately coupled:

- **R0** builds the shared foundation.
- **R1–R3** study reading, writing, and editing.
- **R4** tests whether humans can learn the skill.
- **R5** tries to explain the results with measurable network properties.
- **R6** studies detection and attribution.
- **R7** keeps us honest with matched baselines.

---

## R0. Foundations: can we reproduce the core results with open models and clean controls?

**Question.** Which of the blog's findings survive when we replace the frontier model with open models, strip metadata, proceduralize the tasks, and apply the controls in `docs/05-rigor.md`?

**Why it matters.** Every later claim depends on a trustworthy baseline. If open models cannot read weights above chance, the lab's agent work needs API access or a different scale. If they can, we have a reproducible platform.

**First experiments.**

- **E0.1 — Behavior identification replication.** Train four small policies with identical architecture on four tasks. Ask open models to name the task from weights alone. Conditions: full weights, first/last layer only, middle only, metadata stripped.
- **E0.2 — Language identification replication.** Train three tiny transformers on three synthetic languages. Remove input and output layers. Ask for the language.
- **E0.3 — One-shot writing replication.** Ask an open model to write a small policy for a simple verifiable task (grid world or MinAtar) with no rollouts. Evaluate against a trained baseline.
- **E0.4 — Harness replication.** Rebuild the logging format: prompts, responses, tool calls, weights, evaluation, and audit fields.

**Metrics.** Accuracy versus chance, calibration, seed variance, token cost, tool-call count, and wall-clock.

**Controls.** Metadata stripping, label permutation, random network controls, and a "model card only" baseline.

**Deliverable.** A replication report with all runs, including failures, and a reusable tiny-task suite.

**Kill criterion.** If open models are at chance on every task after reasonable prompting and tool budgets, and API access is unavailable, pivot the first phase to the human-skill line (R4) and use trained humans as the primary readers.

---

## R1. Reading: what can be recovered from weights alone, and by what mechanism?

**Question.** What behavior-relevant information is present in weights, what representations expose it, and what is the reader actually using?

**Why it matters.** Reading is the foundation of auditing and debugging. If a reader can identify a hidden behavior from weights, we may not need to run the model. If it cannot, we need to know which additional observables are necessary.

### Hypotheses

- **H1.1 — Coordinate structure matters.** Readers exploit coordinate-aligned structure (channel roles, row/column semantics, output-layer layout) more than permutation-invariant summaries.
- **H1.2 — Localization predicts readability.** Behaviors implemented by a small, localized circuit are identified more accurately than distributed behaviors.
- **H1.3 — Causal validation separates reading from storytelling.** LLM-named circuits have above-chance causal effect under ablation; plausible-but-wrong circuits do not.
- **H1.4 — Tools change the scaling slope.** Weight-only accuracy degrades with parameter count; inspection and probing tools flatten the curve at a budget.

### Experiments

**E1.1 — The information ladder.**

Take the same behavior-identification tasks and evaluate readers under progressively degraded or transformed information:

| Level | Condition | What it tests |
| --- | --- | --- |
| L0 | Full weights | Baseline |
| L1 | Architecture + weights, metadata stripped | Leakage from names/config |
| L2 | Middle layers only | Reliance on input/output layers |
| L3 | Hidden-unit permutation (function-preserving) | Coordinate semantics |
| L4 | Consistent orthogonal rotation (function-preserving) | Coordinate alignment vs invariant geometry |
| L5 | Quantization to 8/4/2 bits | Precision requirements |
| L6 | Summary statistics only (norms, spectra, means) | Whether the task is too easy |
| L7 | Random network with matched spectra | Prior/format controls |

The shape of the accuracy curve is the result. Flat through L3–L5 means invariant structure; collapse at L3 means coordinate semantics; survival at L6 means the task leaks through gross statistics.

**E1.2 — Counterfactual twins.**

Train a base network, then create a twin that differs in exactly one behavior (e.g., one class is remapped, one game is swapped, one language is changed). Ask the reader: which twin changed, what changed, and where? Validate the localization by ablation. This is closer to debugging than to parlor tricks.

**E1.3 — Circuit claims must be causal.**

Ask readers to name induction heads in tiny transformers. Compare to activation-based ground truth. Then ablate each named head and measure the effect on copying. Report precision, recall, and causal effect. A reader that names the right heads for the wrong reason should fail this test.

**E1.4 — Weight-to-function.**

Use tiny networks with exhaustive input spaces (Boolean functions, small grid policies, modular arithmetic). Ask the reader to predict the full truth table from weights. Score exact-match and per-input accuracy. This removes natural-language ambiguity and gives a clean information-theoretic read task.

**E1.5 — Scale ladder.**

Repeat E1.1 at 10³, 10⁴, 10⁵, 10⁶, and 10⁷ parameters, with and without tools. Fit accuracy versus scale and versus token budget.

### Metrics

Behavior-identification accuracy; calibration (Brier, ECE); causal-validity rate; localization precision/recall; truth-table accuracy; tokens and forward passes.

### Controls

Metadata stripping; weight permutation; orthogonal rotation; quantization; label permutation; random-network controls; output-layer-only baseline; "no tools" audit.

### Deliverable

A representation-information curve and a public read-task suite. This is the empirical core of R1.

### Kill criterion

If behavior identification is fully explained by output-layer heuristics and metadata in every task, stop treating it as weight reading. Pivot to tasks where input and output layers are removed or randomized, and report the negative result.

---

## R2. Writing: when can a model write a functioning network from a specification?

**Question.** What makes a target function, architecture, and specification amenable to one-shot weight synthesis? When does writing beat search, and when does it lose?

**Why it matters.** One-shot synthesis is the most striking claim in the blog, and the easiest to overgeneralize. If it works only for small, compositional, verifiable tasks, that is still useful — but the boundary must be mapped.

### Hypotheses

- **H2.1 — Compositionality predicts success.** One-shot writing succeeds when the target function decomposes into local operations that map cleanly onto the architecture.
- **H2.2 — Explicit programs help.** Asking for an intermediate natural-language program before weights improves fidelity over direct weight emission.
- **H2.3 — WSP beats search only on structured tasks.** At equal budget, LLM synthesis beats CMA-ES/random search on compositional tasks and loses on tasks with no exploitable structure.
- **H2.4 — Written initialization is useful.** LLM-written initial weights improve training speed or final loss versus default initialization on small networks.

### Experiments

**E2.1 — Programmability ladder.**

Hold the function fixed (parity, sorting, grid policy, template matching) and vary the architecture: linear, MLP, CNN, transformer; ReLU/GELU/tanh; with/without normalization; float vs integer weights. Ask readers/writers to synthesize weights. Measure one-shot success and fidelity.

**E2.2 — Budget curves.**

For each task, measure success versus forward passes (0, 10, 25, 50) and versus tokens. Compare with:

- Random search matched for parameter count and edit sparsity.
- CMA-ES and evolution strategies.
- Bayesian optimization.
- Training from scratch.
- Fine-tuning or LoRA where applicable.

Report Pareto fronts, not a single winner.

**E2.3 — Program-first vs weights-first.**

Compare three conditions: (a) emit weights directly; (b) write a program, then compile it to weights; (c) write a program, emit weights, and verify with a small number of forward passes. Measure fidelity and token cost.

**E2.4 — Initialization for trainability.**

Ask the model to write initial weights for a small network, then train with a fixed optimizer and budget. Compare against default initialization, orthogonal initialization, and random search over initializations.

### Metrics

Task score; one-shot success rate; distance to a trained reference network; forward passes; tokens; wall-clock; trainability (loss after fixed steps).

### Controls

Equal-budget search; random-weight baseline; architecture-only baseline; training baseline; held-out inputs; multiple seeds.

### Deliverable

A programmability map: which (function × architecture × budget) combinations are writable, and which are not.

### Kill criterion

If LLM synthesis never beats matched black-box search on any task family, reframe R2 as an interpretability and initialization tool, not an optimizer. That is still valuable, but the claim must change.

---

## R3. Editing: what makes a weight edit causal, local, and general?

**Question.** Which behaviors can be surgically edited, with which operators, at what sparsity, and with what side effects?

**Why it matters.** Editing is the most practical near-term application: repair, unlearning, steering, and model merging. It is also the most safety-sensitive.

### Hypotheses

- **H3.1 — Linearity predicts editability.** Behaviors represented along a stable linear direction are easier to remove or amplify than distributed behaviors.
- **H3.2 — Sparse edits generalize better.** At matched behavioral success, sparse edits have fewer side effects than dense fine-tuning.
- **H3.3 — Removal is not free.** Subtracting a behavior direction also removes correlated behaviors; a side-effect panel is mandatory.
- **H3.4 — Grafting requires alignment.** Circuit grafts work when coordinate systems can be aligned (e.g., by permutation matching) and fail otherwise.

### Experiments

**E3.1 — Bug injection and repair.**

Take a trained network and inject a known failure: bias one class, break one feature detector, create a repetition loop in a tiny LM, or implant a simple backdoor. Give the editor the broken weights, a description of the task, and a limited probe budget. Ground truth is the original network. Measure repair rate, edit sparsity, distance to the original, held-out generalization, and side effects.

**E3.2 — Operator ablation.**

Compare edit primitives on the same failures:

- Project out a direction (`W ← W − λ d dᵀW`).
- Rank-1 patch.
- Row/column scaling.
- Neuron duplication or ablation.
- Path addition (new connections through existing units).
- Layer or circuit grafting.
- Weight interpolation / task arithmetic.

Measure dose-response curves and locality.

**E3.3 — Unlearning and steering with a side-effect panel.**

Remove a target behavior (a token association, a refusal, a sycophantic tendency, a memorized fact) and measure:

- Target behavior change.
- General capability change (a small battery: instruction following, arithmetic, language modeling).
- Correlated behavior change.
- Reversibility.

Compare with fine-tuning, LoRA, and activation steering.

**E3.4 — Cross-architecture grafting.**

Transplant a circuit (e.g., an induction head or a feature detector) from model A to model B with a different width or depth. Measure functional transfer and required alignment. This is a moonshot; a clean negative result is valuable.

### Metrics

Repair rate; edit sparsity (changed parameters / total); behavioral locality (change on unrelated tasks); held-out generalization; side effects; reversibility; distance to ground truth.

### Controls

Random edits matched for sparsity and norm; fine-tuning baseline; original-network ceiling; sham edits; multiple seeds.

### Deliverable

A bug-injection repair benchmark and an operator library with preconditions and manifests.

### Kill criterion

If edits only succeed on deliberately linear, injected bugs, say so explicitly and narrow the claim to "linear repair." Do not generalize to arbitrary behavior removal.

---

## R4. Teaching: can humans learn to read and edit weights with good tools?

**Question.** Can a motivated ML practitioner acquire a measurable weight-literacy skill, and which tool representations and practice regimes produce transfer?

**Why it matters.** Human oversight of weight-level changes requires humans who can verify them. If the skill is learnable, WSP becomes an engineering discipline. If it is not, we need to design institutions around LLM-only capability.

**Full protocol:** [`docs/03-human-skill.md`](03-human-skill.md).

### Core hypotheses

- **H4.1 — Interactive beats static.** Linked, counterfactual tools outperform static visualizations, which outperform raw weight tables.
- **H4.2 — Prediction-first practice transfers.** Asking learners to predict the effect of an edit before revealing it improves transfer more than free exploration.
- **H4.3 — Co-pilots trade speed for learning.** An LLM co-pilot improves time-to-solution but can reduce skill acquisition if used before prediction.
- **H4.4 — Skill transfers across architectures.** After 3–5 hours of deliberate practice, learners can read novel networks of a different architecture at above-chance accuracy.
- **H4.5 — Experts and novices use different cues.** Experts use invariant/spectral structure; novices use output-layer heuristics and surface statistics.

### First experiment

A pilot with 12 participants, within-subject, three tool conditions, pre/post tests, and a one-week retention test. Tasks span single neurons, MLPs, attention heads, and policy repair.

### Metrics

Accuracy; calibration; time-to-solution; hint usage; transfer accuracy; retention; cognitive load; qualitative mental models.

### Deliverable

A weight-literacy curriculum, a microscope prototype, and a pilot paper with effect sizes.

### Kill criterion

If humans remain at chance after a well-designed curriculum and transfer tests, publish the negative result and reframe the tool as a verification aid for LLM-proposed edits, not a skill.

---

## R5. Science: what properties predict legibility and editability?

**Question.** Can we define legibility and editability operationally and predict them from measurable properties of a network?

**Why it matters.** Without a predictive theory, every result is a one-off. With one, we can choose architectures, training regimes, and edit strategies deliberately.

### Operational definitions

- **Legibility(b, N):** the accuracy of a fixed reader, with a fixed budget, at recovering behavior `b` from network `N`.
- **Editability(b, N, E):** the success of a fixed editor `E`, with a fixed budget, at changing behavior `b` with an edit of at most `k` parameters and side effects below a threshold.

Both are relative to a reader/editor and a budget. That is a feature: it lets us compare humans, LLMs, and algorithms on the same axis.

### Candidate predictors

- **Localization:** fraction of parameters whose ablation changes the behavior.
- **Linear separability:** whether the behavior is linearly decodable from activations.
- **Effective rank / spectral gap** of the relevant weight matrices.
- **Modularity:** community structure in the weight graph or computation graph.
- **Superposition:** feature interference estimated by dictionary learning or activation statistics.
- **Training regime:** dropout, weight decay, data diversity, batch size, training duration.
- **Architectural affordances:** residual stream, normalization, activation sparsity, weight tying.

### Experiments

**E5.1 — Model grid.** Train a grid of small models varying architecture, regularization, data diversity, and training duration. Measure legibility and editability with fixed readers/editors.

**E5.2 — Predictive model.** Fit a model that predicts legibility/editability from the candidate predictors. Hold out architectures and tasks. Report predictive accuracy, not just correlations.

**E5.3 — Intervention.** Train networks with a property manipulated (e.g., stronger weight decay, added dropout, modular initialization) and test whether legibility/editability improves without a capability collapse.

**E5.4 — Scaling.** Repeat at 10⁴–10⁸ parameters. Look for power laws in legibility versus scale, budget, and tool access.

### Deliverable

A predictive metric, a public model grid, and a paper on the science of weight-space programmability.

### Kill criterion

If no measured property predicts reader/editor success beyond task identity and budget, drop the predictive theory and focus on benchmark and tools.

---

## R6. Audit: can we detect, attribute, and verify weight-level manipulation?

**Question.** Given a model and optionally a reference checkpoint, can we detect that its weights were manipulated, identify what changed, and predict the behavioral consequence?

**Why it matters.** Weight editing is a supply-chain attack surface. A method that improves math by removing a loop can remove a refusal by removing a direction. Auditing must advance with capability.

**Full threat model:** [`docs/06-safety.md`](06-safety.md).

### Hypotheses

- **H6.1 — Some behaviors are detectable from weights alone; most need activations.** Simple backdoors and biases leave weight signatures; subtle distributed behaviors do not.
- **H6.2 — Sparse edits leave detectable signatures.** Weight-diff statistics (sparsity pattern, subspace alignment, outlier rows) can flag edits even when the behavior is not obvious.
- **H6.3 — Safety behaviors are linearly represented and removable.** Defenses need redundancy, not a single direction.

### Experiments

**E6.1 — Backdoor detection.** Implant simple canary backdoors in tiny LMs and small policies. Test detection from weights alone, weights + activations, and weights + a small probe set.

**E6.2 — Edit attribution.** Given a base and an edited model, recover the edit region and predict the behavioral change. Measure localization and behavioral prediction.

**E6.3 — Safety removal and defense.** Measure how easily a safety-relevant behavior can be removed by sparse editing, and which defenses (redundancy, canaries, post-edit verification) detect or resist it. Publish defensive findings only; withhold turnkey harmful recipes.

**E6.4 — Provenance.** Design a weight manifest and signed-diff format: base hash, edit operator, changed tensors, verification results, author, and timestamp.

### Deliverable

A weight-audit protocol, a diff-audit tool, and a responsible-disclosure policy.

### Kill criterion

If weight-level manipulation is undetectable in every setting we test, publish that clearly; it is a strong safety warning and a direction for activation-based auditing.

---

## R7. Baselines and hybrids: is WSP actually better?

**Question.** At matched budgets, when does weight-space programming beat black-box search, training, and simple statistical readers? When does a hybrid win?

**Why it matters.** This line protects the lab from demo-driven reasoning. It is the skeptical conscience of the other six.

### Hypotheses

- **H7.1 — Structure is the moderator.** WSP beats search on compositional, verifiable tasks and loses on unstructured ones.
- **H7.2 — Hybrids dominate.** LLM-proposed structure plus optimizer-tuned continuous parameters beats either alone.
- **H7.3 — Warm starts save compute.** LLM-written initialization reduces training compute at matched final loss.

### Experiments

**E7.1 — Baseline shootout.** On a shared task suite, compare: random edit, random search, CMA-ES, ES, Bayesian optimization, fine-tuning, LoRA, activation steering, LLM WSP, and hybrid. Match tokens, forward passes, wall-clock, and parameter changes.

**E7.2 — Hybrid protocols.** Test: (a) LLM writes a scaffold, optimizer fills continuous weights; (b) LLM edits, optimizer locally repairs; (c) LLM proposes a direction, optimizer finds the magnitude; (d) LLM proposes a circuit, gradient descent trains it.

**E7.3 — Compute accounting.** Report FLOPs, tokens, forward passes, GPU-hours, and human-hours. Normalize by task success.

### Deliverable

A public leaderboard with Pareto fronts and an honest "when not to use WSP" guide.

### Kill criterion

Not applicable. This line exists to produce negative results.

---

## Cross-cutting metrics

| Metric | Definition | Why it matters |
| --- | --- | --- |
| **Success** | Task-specific correctness or score | Primary outcome |
| **Calibration** | Brier score / ECE of reader confidence | Distinguishes luck from knowledge |
| **Causal validity** | Effect of ablating/intervening on the claimed mechanism | Separates reading from storytelling |
| **Edit sparsity** | Changed parameters / total parameters | Practicality and side-effect risk |
| **Locality** | Behavioral change on unrelated tasks | Surgical precision |
| **Generalization** | Performance on held-out inputs/tasks | Whether the edit learned the right thing |
| **Side effects** | Capability panel deltas | Safety and quality |
| **Budget** | Tokens, forward passes, wall-clock, human minutes | Comparability |
| **Reproducibility** | Seed variance, artifact completeness | Trust |

## Sequencing

The recommended order is:

1. **R0 + R1** — get a trustworthy read baseline and the information ladder.
2. **R4 pilot** — start the human study early; it has the longest lead time.
3. **R3** — editing is the most practical and most safety-relevant.
4. **R2** — writing is the most striking but the easiest to overclaim; do it after the benchmark exists.
5. **R5** — needs data from R1–R3.
6. **R6** — runs in parallel from the start, with a review gate.
7. **R7** — continuous; every claim gets a matched baseline.

The 16-week roadmap with gates is in [`docs/07-roadmap.md`](07-roadmap.md).
