# 006 — Baseline shootout

**Status:** proposed
**Research line:** R7 (Baselines and hybrids)
**Claim level targeted:** C4 (efficiency)
**Owner:** unassigned

---

## Question

At matched budgets, when does weight-space programming beat random search, CMA-ES, evolution strategies, fine-tuning, and activation steering?

## Hypothesis

- **H7.1:** WSP beats search on compositional, verifiable tasks and loses on unstructured tasks.
- **H7.2:** Hybrid methods (LLM structure + optimizer-tuned continuous parameters) dominate either method alone.
- **H7.3:** LLM-written initialization reduces training compute at matched final loss.

## Why it matters

This is the lab's skeptical conscience. Without budget-matched baselines, every WSP result is a demo. The shootout produces the honest "when not to use WSP" guide that the field needs.

## Design

### Task suite

Use the shared WSP-Bench tasks:

- **Read:** game identification, language identification, truth-table prediction.
- **Write:** Boolean compilation, grid policy, initialization for trainability.
- **Edit:** injected bug repair, loop removal, model merge.

### Methods

1. Random edit matched for sparsity and norm.
2. Random search.
3. CMA-ES.
4. Evolution strategies.
5. Bayesian optimization.
6. Fine-tuning / LoRA (where a pretrained base exists).
7. Activation steering (for behavior-change tasks).
8. LLM WSP (no tools).
9. LLM WSP (tools, forward-pass budget).
10. Hybrid: LLM proposes structure, optimizer tunes continuous parameters.
11. Hybrid: LLM edits, optimizer locally repairs.
12. Hybrid: LLM proposes a direction, optimizer finds the magnitude.

### Budget matching

Match at least one of:

- Tokens.
- Forward passes.
- Wall-clock.
- GPU-hours.
- Parameter changes (for edit tasks).
- Human minutes (for human tasks).

Report which budget was matched and why. Do not compare a 50-forward-pass method with a 10⁶-step training run.

### Evaluation

- Same task instances across methods.
- Same hidden evaluation.
- At least 5 seeds.
- Full Pareto front of success versus budget.
- Side-effect panel for edit tasks.

## Metrics

- Primary task success.
- Budget-normalized success (per 10⁶ tokens, per forward pass, per GPU-hour).
- Pareto dominance.
- Side effects and locality.
- Variance across seeds.

## Controls

- Identical task instances and evaluation.
- Identical initialization where applicable.
- Budget audit.
- No evaluation leakage.
- Report all runs, including failures.

## Deliverable

- A public leaderboard with Pareto fronts.
- A "when not to use WSP" guide.
- A methods paper or a section in the benchmark paper.

## Kill criterion

Not applicable. This line exists to produce negative results and boundary conditions.

## Dependencies

- Stable WSP-Bench tasks.
- Baseline implementations.
- Compute accounting.
- A leaderboard or artifact repository.

## Open questions

- What is the fairest budget unit across methods?
- How do we compare a one-shot method with an iterative method fairly?
- Should the leaderboard separate human and LLM results?
- How do we prevent methods from overfitting to the public task set?
