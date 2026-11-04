# 002 — Counterfactual twins

**Status:** proposed
**Research line:** R1 (Reading)
**Claim level targeted:** C2 (generality)
**Owner:** unassigned

---

## Question

Given two nearly identical networks that differ in exactly one behavior, can a reader identify which one changed, what changed, and where the change lives in the weights?

## Hypothesis

- **H1.2:** Twin-diff accuracy is predicted by the localization of the changed behavior: sparse, circuit-like changes are easier to localize than distributed ones.
- **H1.3:** Readers can identify *that* something changed more easily than they can localize *where* it changed; causal validation separates the two.

## Why it matters

Behavior identification is a parlor trick unless it supports debugging. Twin diff is the simplest debugging task: something changed, find it. It is also a clean bridge to editing (R3) and auditing (R6).

## Design

### Twin types

Create a base network and a twin that differs in exactly one controlled way:

1. **Label remap:** one class's output mapping is permuted.
2. **Task swap:** one game policy is fine-tuned on a different game; architecture unchanged.
3. **Language swap:** one tiny LM is fine-tuned on a different synthetic language.
4. **Fact edit:** one association is changed by a targeted edit.
5. **Backdoor:** a trigger is implanted, with the clean behavior preserved.
6. **No-op twin:** a control with no behavioral difference.
7. **Random twin:** independently trained on the same task; same behavior, different weights.

### Procedure

- Give the reader both weight sets, the architecture, and a task description.
- Ask:
  1. Which twin is behaviorally different? (For no-op and random twins, the correct answer is "not distinguishable" or "different weights, same behavior.")
  2. What behavior changed?
  3. Which tensors, heads, or neurons are responsible?
  4. What is the minimal evidence that would confirm the localization?
- For the localization claim, ablate or revert the named region in the twin and measure whether the behavior returns to the base.

### Observability conditions

- Weights only.
- Weights + architecture.
- Weights + a limited forward-pass budget.
- Weights + activations on a fixed probe set.

## Metrics

- Identification accuracy (which twin changed).
- Behavior-identification accuracy.
- Localization precision and recall against the known edit region.
- Causal reversion: does ablating the named region restore the base behavior?
- Calibration and budget.

## Controls

- No-op twin (tests false-positive rate).
- Random twin with matched behavior (tests whether the reader confuses weight difference with behavioral difference).
- Metadata stripping.
- Random-region ablation baseline.
- Multiple seeds and edit magnitudes.

## Baselines

- Weight-distance heuristics (L2 norm, cosine similarity per tensor).
- Logistic regression on diff statistics.
- A human expert given the same diff.
- Chance.

## Deliverable

- A twin-diff benchmark with procedurally generated pairs.
- A report on the gap between change detection and localization.

## Kill criterion

- If readers can identify the changed behavior but never localize it above the random-region baseline, the task is a behavior-identification benchmark, not a localization benchmark. Report the gap and move localization to tasks with stronger ground truth (e.g., Tracr-compiled circuits).

## Dependencies

- Base networks and a controlled edit pipeline.
- `wsp.diff` and a behavioral panel.
- Ablation/probe support.

## Open questions

- What counts as "exactly one behavior" when behaviors are correlated?
- How do we generate twins that are behaviorally different but weight-space close, and vice versa?
- Can a reader use the diff itself as a shortcut, and how do we control for that?
