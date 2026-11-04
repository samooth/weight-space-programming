# 003 — Programmability ladder

**Status:** proposed
**Research line:** R2 (Writing)
**Claim level targeted:** C2 (generality)
**Owner:** unassigned

---

## Question

What makes a target function and architecture amenable to one-shot weight synthesis, and when does synthesis beat matched search?

## Hypothesis

- **H2.1:** One-shot writing succeeds when the target function decomposes into local operations that map cleanly onto the architecture.
- **H2.2:** An explicit intermediate program improves fidelity over direct weight emission.
- **H2.3:** At equal budget, LLM synthesis beats CMA-ES/random search on compositional tasks and loses on unstructured tasks.
- **H2.4:** LLM-written initialization improves training speed or final loss versus default initialization.

## Why it matters

The blog's MinAtar and Go results are striking, but they are existence proofs on curated tasks. A programmability map tells us which functions and architectures are writable, which are not, and why. It also produces practical artifacts: better initializations and a "when to use WSP" guide.

## Design

### Functions

1. **Parity** on `n` bits (not linearly separable).
2. **Majority** on `n` bits (threshold function).
3. **Sorting** of a small list (algorithmic, compositional).
4. **Grid policy** (reach a goal, avoid an obstacle).
5. **Template matching** (detect a pattern in a grid).

### Architectures

- Linear model.
- 2-layer MLP.
- Small CNN.
- 1-layer or 2-layer transformer.
- Activations: ReLU, GELU, tanh.
- With and without normalization.
- Float weights vs quantized integer weights.

### Conditions

1. **Direct:** emit weights directly from the specification.
2. **Program-first:** write a natural-language or pseudocode program, then compile it to weights.
3. **Program + verify:** program-first, then use a small forward-pass budget to check and revise.

### Budgets

- 0 forward passes.
- 10 forward passes (batch 128).
- 50 forward passes (batch 128).

### Evaluation

- Exhaustive truth table for Boolean functions.
- Held-out states for policies.
- Exact-output or behavioral equivalence for algorithmic tasks.

## Metrics

- One-shot success rate.
- Fidelity: per-input accuracy or exact match.
- Distance to a trained reference network (weight-space and behavior-space).
- Tokens, forward passes, wall-clock.
- Trainability: loss after a fixed number of optimizer steps from the written initialization.

## Controls

- Architecture-only baseline (no weights).
- Random weights.
- Training ceiling (a network trained to convergence).
- Held-out inputs.
- Multiple seeds.
- Metadata stripping.

## Baselines

- Random search over weights.
- CMA-ES.
- Evolution strategies.
- Training from scratch.
- Fine-tuning or LoRA where a pretrained model exists.

## Analysis

Map success as a function of (function × architecture × budget). Fit a simple model predicting success from compositionality, depth, activation, and budget. Report the Pareto front of fidelity versus budget.

## Deliverable

- A programmability map.
- A set of written networks and initialization artifacts.
- A short report: which architectural features make a network writable.

## Kill criterion

- If no task family shows an advantage over matched CMA-ES at equal budget, reframe R2 as an interpretability and initialization tool rather than an optimizer. Report the negative result.

## Dependencies

- Task generators and exhaustive evaluators.
- A constrained agent harness with forward-pass accounting.
- CMA-ES/random-search baseline runners.

## Open questions

- Is "writability" mostly about the architecture, the function, or the specification?
- Does an explicit program help because it improves reasoning, or because it changes the token budget?
- Can a written network be *trained further* better than a random initialization?
- How does quantization change the difficulty of writing?
