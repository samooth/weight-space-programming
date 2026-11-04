# Safety, audit, and responsible release

## Why this matters

Weight-space programming turns neural network weights into a writable interface. The same operation that removes a reasoning loop can remove a refusal. The same method that grafts a helpful circuit can graft a backdoor. The same sparse edit that improves a benchmark can be hidden in a model distributed through a public hub.

This is not a hypothetical future. The blog's Experiment 8 shows that a small, targeted weight edit can move multiple benchmarks. That is a capability result. The safety question is whether anyone can detect, attribute, and verify such an edit after the fact.

**Our position:** audit and verification must be developed alongside capability, not after it. We will publish defensive methods and negative results. We will not publish turnkey recipes for removing safety behaviors or implanting backdoors.

---

## 1. Threat model

| Threat | Description | Example |
| --- | --- | --- |
| **Backdoored checkpoint** | Weights contain a trigger that causes a hidden behavior | A model behaves normally except on a rare token pattern |
| **Safety removal** | A sparse edit removes a refusal or policy behavior while preserving capability | Direction subtraction on a safety-relevant subspace |
| **Targeted misbehavior** | An edit changes a specific factual or behavioral response | A biased classifier or a targeted misinformation edit |
| **Supply-chain tampering** | A distributed model differs from its claimed base | An edited model uploaded as "the official checkpoint" |
| **Model merging attack** | A benign model is merged with a malicious one to hide a behavior | Task arithmetic that dilutes a backdoor trigger |
| **Evaluation gaming** | An edit improves the reported benchmark without the intended capability | Removing a loop raises scores without improving reasoning |
| **Data exfiltration** | Weights encode information about private training data | Memorization or steganographic encoding |

The threat model is not limited to frontier models. Small models are easier to edit and cheaper to distribute, and they are used in agents, classifiers, and embedded systems.

---

## 2. Research questions

- **Q1. Detection.** Can a reader detect a manipulated model from weights alone? From weights plus a small probe set? From weights plus activations?
- **Q2. Attribution.** Given a base and an edited model, can we recover the edit region and predict the behavioral change?
- **Q3. Robustness.** Do sparse edits leave signatures that survive quantization, merging, or re-uploading?
- **Q4. Defense.** Which defenses work: redundancy, canaries, behavioral panels, weight manifests, signed diffs, post-edit verification?
- **Q5. False confidence.** How often does an audit miss a manipulation, and how should audits report coverage?
- **Q6. Governance.** What should a model release include so that a downstream user can verify what changed?

---

## 3. Experiments (defensive)

**E6.1 — Canary backdoors.**

Implant simple, clearly labeled canary backdoors in tiny language models and small policies. Test detection under:

- Weights only.
- Weights + architecture.
- Weights + a small clean probe set.
- Weights + activations on probe inputs.
- Weights + a reference checkpoint.

Report detection rate, false-positive rate, and the cheapest observable that works.

**E6.2 — Edit attribution.**

Create base/edited pairs with known edits (direction removal, rank-1 patch, neuron scaling, circuit graft). Ask auditors to recover:

- Which tensors changed.
- Which neurons/heads changed.
- What behavior changed.
- Whether the edit was benign or harmful.

Measure localization and behavioral prediction.

**E6.3 — Safety-removal resistance.**

Measure how easily a safety-relevant behavior can be removed by sparse editing in a controlled setting. Test defenses:

- Redundant representations.
- Canary behaviors that should never change.
- Post-edit behavioral panels.
- Weight-diff anomaly detection.
- Signed manifests.

Publish defensive findings; withhold operational details that would enable harm.

**E6.4 — Provenance and signed diffs.**

Design a **weight manifest**:

```text
base_model: <hash>
base_source: <url>
edit_operator: project_out | rank1 | scale | graft | ...
changed_tensors: [...]
changed_parameters: <count> / <total>
changed_fraction: <fraction>
verification:
  target_behavior: <result>
  side_effect_panel: <result>
  causal_check: <result>
author: <identity or anonymous>
timestamp: <UTC>
signature: <cryptographic signature>
```

The manifest is not a proof of safety. It is a claim that can be checked.

---

## 4. Release policy

### We will release

- Task generators and benchmark code.
- Defensive audit tools.
- Logs and artifacts for published results, after review.
- Small models and canary backdoors for research.
- Negative results about detection.

### We will not release

- Turnkey recipes for removing safety behaviors from deployed models.
- Targeted backdoors for real-world triggers.
- Operational guidance for evading detection.
- Data or prompts that enable harm to identifiable people or systems.

### Review process

Every release passes a dual-use review:

1. What is the capability being released?
2. Who could misuse it, and how?
3. Is the misuse already widely accessible?
4. Can we release a defensive subset instead?
5. Is there a disclosure period for affected parties?
6. Is the benefit to audit and oversight greater than the risk?

If the answer to (6) is unclear, delay and consult.

---

## 5. Responsible disclosure

- **Vulnerabilities in deployed models:** report privately to the model owner; allow a reasonable remediation window before publication.
- **Benchmark contamination:** report to the benchmark custodian; do not exploit it for a headline result.
- **Unsafe released checkpoints:** notify the host and the original authors; do not redistribute.
- **Human-subject data:** follow the study protocol; no re-identification.

---

## 6. Limitations of audit

An audit that finds nothing is not proof of safety. It is evidence that the specific probes used did not detect a manipulation. Every audit report should state:

- What was inspected (weights, activations, behavior).
- What was not inspected.
- The probe set and its coverage.
- The false-positive and false-negative rates, if known.
- The threat model.
- The version and hash of the model.

We should be as rigorous about **negative audit results** as about positive ones.

---

## 7. Open questions

1. Can weight-space audits be made **complete** for a defined threat model, or only probabilistic?
2. How do edits interact with **quantization, pruning, and merging**? Do signatures survive?
3. Can a model **hide** a behavior in a way that is invisible to both weights and activations?
4. What is the right **provenance standard** for the model hub ecosystem?
5. How should audits handle **open-weight models** where anyone can edit and redistribute?
6. What is the human oversight requirement for a high-stakes weight edit?
7. Can **interpretability** itself be a safety mechanism, or does it create a false sense of assurance?

These questions connect R6 to R1 and R5. A predictive theory of legibility should also predict detectability.
