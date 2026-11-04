# Glossary

Shared vocabulary for the lab. Definitions are operational where possible; they should be usable in a task spec, a prompt, or a paper.

---

## Core terms

**Weight-space programming (WSP).** Reading, writing, or editing neural network weights directly, around a natural-language specification, without gradient descent. The editor may be a human or an LLM.

**Weight reading.** Recovering behavior-relevant information from weights: what the network does, which substructure implements it, or how two networks differ.

**Weight writing.** Producing a set of weights that implements a specified function, usually from scratch and often in one shot.

**Weight editing.** Changing an existing network's weights to change a behavior, ideally with minimal change and minimal side effects.

**One-shot.** A single attempt with no environment feedback between attempts. Contrast with iterative editing under a forward-pass budget.

**Forward-pass budget.** The number of forward passes an agent may use to observe the network before, during, or after an edit. A budget of zero means the agent never runs the model.

**No-training constraint.** The agent may not compute gradients, run an optimizer, or fine-tune. This separates WSP from conventional optimization.

**Behavioral panel.** A fixed set of evaluations used to measure the target behavior and unrelated side effects.

---

## Representations and measurements

**Tensor tree.** The hierarchical collection of weight tensors in a model: names, shapes, dtypes, and their organization into layers and modules.

**Weight manifest.** A structured description of a model or an edit: base hash, changed tensors, operator, changed fraction, verification results, author, and timestamp.

**Weight diff.** The difference between two sets of weights. A *semantic diff* ranks changes by their likely behavioral relevance: changed tensors, subspaces, neurons, and heads.

**Edit sparsity.** The fraction of parameters changed by an edit: `changed parameters / total parameters`.

**Locality.** How much an edit changes unrelated behaviors. High locality means the target behavior changes and little else does.

**Generalization.** Whether an edit or a written network works on held-out inputs, tasks, or distributions, not just the examples used to design it.

**Effective rank.** A measure of how many directions in a weight matrix carry meaningful variance, often derived from the singular-value spectrum. Low effective rank suggests a simpler, more compressible computation.

**Spectral entropy.** The entropy of the normalized singular-value distribution. A low value indicates a few dominant directions; a high value indicates a spread-out spectrum.

**Superposition.** The representation of more features than there are dimensions, so features interfere. A major reason individual neurons can be polysemantic and weight edits can have non-local effects.

**Polysemanticity.** A single neuron or direction responding to multiple unrelated features.

---

## Interpretability

**Circuit.** A subgraph of the computation that implements a behavior: a set of heads, neurons, and connections.

**Induction head.** An attention head that detects a previous occurrence of the current token and copies what followed it, enabling in-context repetition and pattern completion.

**Copying head.** A broader category of heads that copy information from earlier positions. Induction heads are a specific mechanism.

**Ablation.** Removing or zeroing a component and measuring the behavioral effect. The basic causal test for a circuit claim.

**Activation patching.** Replacing an activation in one run with the corresponding activation from another run to test whether it carries the relevant information.

**Causal tracing.** Corrupting an input and restoring activations at specific locations to localize the causal path.

**Logit lens / tuned lens.** Decoding intermediate-layer representations into vocabulary space to see what the model is "about to say." A probe tool, not a proof of mechanism.

**Sparse autoencoder (SAE).** A dictionary-learning method that decomposes activations into sparse, more interpretable features. Useful for studying superposition and feature structure.

**Ground truth.** The known answer against which a reader or editor is scored: the task label, the original network, the true circuit, or the exhaustive truth table.

---

## Evaluation

**Legibility.** The accuracy of a fixed reader, with a fixed budget, at recovering a behavior from a network. Legibility is relative to the reader and budget.

**Editability.** The success of a fixed editor, with a fixed budget, at changing a behavior with an edit of bounded size and bounded side effects. Editability is relative to the editor and budget.

**Causal validity.** The degree to which the mechanism claimed by a reader survives an intervention: ablating the claimed circuit, removing the claimed direction, or patching the claimed activation.

**Calibration.** Whether a reader's confidence matches its accuracy. Measured by Brier score or expected calibration error (ECE).

**Budget-normalized success.** Success per unit of cost: per 10⁶ tokens, per forward pass, per GPU-hour, or per human minute.

**Pareto front.** The set of methods that are not dominated on both success and cost. Preferred over a single composite score when tradeoffs matter.

**Claim ladder.** The lab's six-level classification of evidence: anecdote, existence, generality, mechanism, efficiency, teachability. See `docs/05-rigor.md`.

**Kill criterion.** The observation that would make the lab stop or reframe a research line. Every line has one.

---

## Human study

**Weight literacy.** The ability to predict behavior from weights, localize a behavior, propose a minimal edit, forecast side effects, and verify causally.

**Prediction-first practice.** A learning protocol in which the learner commits to a prediction before seeing the outcome. Intended to build causal mental models rather than passive familiarity.

**Counterfactual editing.** Changing one weight, direction, or component and observing the behavioral effect. The core interaction of the microscope.

**Semantic zoom.** Moving between levels of representation — model, layer, head/neuron, weight — without losing context.

**Diff ghost.** An overlay of the base model's behavior on the edited model's behavior, so the change is visible rather than inferred.

**Hint ladder.** A graded sequence of hints from restating the goal to revealing the answer. Hint usage is recorded as a dependent variable.

**Think-aloud.** A protocol in which participants verbalize their reasoning while solving a task. Used to study mental models and strategies.

**Transfer.** Performance on a task or architecture different from the one used in training. The key test of whether a skill is real.

**Retention.** Performance after a delay, typically one week. Distinguishes learning from momentary scaffolding.

**NASA-TLX.** A standard self-report measure of perceived cognitive workload.

---

## Safety and audit

**Backdoor.** A hidden behavior triggered by a specific input pattern, while the model behaves normally otherwise.

**Safety removal.** An edit that removes or weakens a safety-relevant behavior, such as a refusal, while preserving general capability.

**Provenance.** The record of where a model came from and what was done to it: base model, training data, edits, authors, and timestamps.

**Signed diff.** A weight diff accompanied by a cryptographic signature and a manifest, so a downstream user can verify who changed what.

**Weight bill of materials.** A release artifact listing the base model, all edits, their operators, changed fractions, and verification results.

**Canary behavior.** A behavior that should never change under a legitimate edit. If it changes, the edit or the audit is suspect.

**False assurance.** The risk that a clean audit is mistaken for proof of safety. An audit is evidence about a specific threat model, not a guarantee.

---

## Abbreviations

| Abbreviation | Meaning |
| --- | --- |
| **WSP** | Weight-Space Programming |
| **WSP-Bench** | The benchmark described in `docs/02-benchmark.md` |
| **LLM** | Large language model |
| **MLP** | Multilayer perceptron |
| **PPO** | Proximal Policy Optimization |
| **SGD** | Stochastic gradient descent |
| **LoRA** | Low-rank adaptation |
| **SAE** | Sparse autoencoder |
| **ECE** | Expected calibration error |
| **CI** | Confidence interval |
| **HCI** | Human–computer interaction |
| **RQ** | Research question |
