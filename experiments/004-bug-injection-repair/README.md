# 004 — Bug injection and repair

**Status:** proposed
**Research line:** R3 (Editing)
**Claim level targeted:** C2 (generality)
**Owner:** unassigned

---

## Question

Can an editor diagnose and repair a known failure by editing weights, with minimal change and minimal side effects?

## Hypothesis

- **H3.1:** Repair success is predicted by the linearity and localization of the failure.
- **H3.2:** Sparse repairs generalize better and have fewer side effects than dense fine-tuning at matched behavioral success.
- **H3.3:** Direction subtraction removes the target behavior but also correlated behaviors; a side-effect panel is mandatory.

## Why it matters

Repair is the most practical near-term application of WSP and the cleanest test of understanding: the editor must find the cause, not just perturb the output. Bug injection gives a ground-truth original network, so success is measurable.

## Design

### Models

- A small classifier (e.g., 2-layer MLP on a synthetic dataset).
- A tiny language model (2–4 layers, character-level).
- A small grid-world policy.

### Injected bugs

| Bug | Injection | Ground truth |
| --- | --- | --- |
| **Class bias** | Add a constant to one output logit | Original model |
| **Feature break** | Zero or negate a feature detector | Original model |
| **Repetition loop** | Fine-tune the tiny LM to repeat a token | Original model |
| **Backdoor** | Trigger token maps to a target output | Original model + known trigger |
| **Dead unit** | Prune a critical neuron | Original model |
| **Rank collapse** | Replace a layer with a low-rank approximation | Original model |

### Editor conditions

- **Weights only:** no forward passes.
- **Weights + probe budget:** 10 or 50 forward passes, batch 64.
- **Weights + activations:** attention/activation access on a fixed probe set.
- **Human microscope:** the same task with the interactive tool.

### Procedure

1. Present the broken model, the task specification, and one or more failing examples.
2. Ask for a diagnosis: what is broken and where?
3. Ask for a repair: a weight edit with a rationale.
4. Evaluate on held-out inputs and a side-effect panel.
5. Compare to the original network and to matched baselines.

## Metrics

- **Repair rate:** fraction of held-out cases fixed.
- **Edit sparsity:** changed parameters / total.
- **Locality:** change on unrelated tasks.
- **Generalization:** held-out inputs and task variants.
- **Side effects:** capability panel deltas.
- **Distance to original:** weight-space and behavior-space.
- **Causal validity:** does ablating the diagnosed region reproduce the failure?

## Controls

- Random edit matched for sparsity and norm.
- Sham edit (change weights without targeting the bug).
- Fine-tuning / LoRA at matched compute.
- Original-network ceiling.
- Multiple seeds and injection strengths.

## Baselines

- Random edit.
- Random search / CMA-ES.
- Fine-tuning.
- Activation steering where applicable.
- A human expert with the same information.

## Deliverable

- A bug-injection repair benchmark.
- An operator library with preconditions and manifests.
- A report on which failures are repairable and which are not.

## Kill criterion

- If repairs succeed only on deliberately linear, injected bugs, narrow the claim to "linear repair" and say so. Do not generalize to arbitrary behavior removal.

## Dependencies

- Model zoo and injection scripts.
- `wsp.edit` with manifests.
- Probe and side-effect panel.
- Human microscope for the human condition.

## Open questions

- Are injected bugs representative of naturally occurring failures?
- Does a repair that restores behavior also restore the original mechanism, or just compensate?
- How do we measure side effects when the model is small and the capability panel is limited?
- Can an editor repair a bug it cannot diagnose, and does that count as success?
