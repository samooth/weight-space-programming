# Contributing

This is a research lab, not a product. Contributions are judged by whether they make a claim more trustworthy, a task more reproducible, or a tool more useful to both humans and agents.

---

## What we need

| Area | Examples |
| --- | --- |
| **Tasks** | New procedurally generated task families, ground-truth generators, hidden evaluation |
| **Tools** | Inspection, rendering, diffing, editing, probing, microscope, audit |
| **Experiments** | Replications, controls, baselines, negative results |
| **Human study** | Curriculum design, recruitment, protocol, qualitative analysis |
| **Theory** | Legibility/editability metrics, predictive models, scaling analysis |
| **Safety** | Threat models, detection methods, responsible-release review |
| **Writing** | Papers, reports, documentation, reading notes |

---

## How to propose an experiment

1. Open an issue with the label `[experiment]`.
2. Write a brief using the structure in an existing experiment, for example [`experiments/001-information-ladder`](experiments/001-information-ladder/README.md).
3. Include:
   - Question and hypothesis.
   - Claim level targeted (C0–C5).
   - Design, conditions, and sample size.
   - Metrics and controls.
   - Baselines.
   - Budget.
   - Kill criterion.
   - Dependencies.
4. Get review **before** running anything.
5. After the run, append results and a decision. Do not rewrite the hypothesis.

---

## Evidence standard

Every empirical claim states its level:

- **C0** anecdote
- **C1** existence
- **C2** generality
- **C3** mechanism
- **C4** efficiency
- **C5** teachability

The design must support the level. See [`docs/05-rigor.md`](docs/05-rigor.md). If a control is missing, the claim is downgraded, not the control waived.

---

## Logging

Follow the standard in [`docs/02-benchmark.md`](docs/02-benchmark.md):

- `run.json`, `events.jsonl`, `tool_calls.jsonl`.
- Weights and manifests.
- Evaluation results and per-item outcomes.
- A human-readable `README.md` with question, result, decision, and limitations.
- All runs, including failures.

A result that cannot be replayed from its artifacts is not a result.

---

## Review

Reviewers check:

1. Is the claim level honest?
2. Are the controls present and reported?
3. Is the budget matched?
4. Could the task leak the answer?
5. Is the mechanism claim causal?
6. Are side effects measured?
7. Is the safety release appropriate?
8. Can an outsider reproduce it?

One reviewer should be outside the experiment's immediate team.

---

## Safety

- Do not publish turnkey recipes for removing safety behaviors or implanting backdoors.
- Flag dual-use work before running it, not after.
- Follow the release policy in [`docs/06-safety.md`](docs/06-safety.md).
- Report vulnerabilities privately.
- Treat a clean audit as evidence, not proof.

---

## Communication

- **Issues:** one topic per issue; use the labels `[task]`, `[tool]`, `[study]`, `[theory]`, `[safety]`, `[experiment]`.
- **PRs:** small, reviewable, with a link to the experiment brief.
- **Notes:** dated entries in `notes/`; append corrections, do not rewrite history.
- **Decisions:** record them in the decision log in [`docs/07-roadmap.md`](docs/07-roadmap.md) or the current lab note.

---

## Authorship

- Contributing code, tasks, or analysis does not automatically confer authorship.
- Authorship follows substantive intellectual contribution, drafting, and accountability.
- Tools and datasets have their own credits and licenses.
- External replication teams are credited and cited.

---

## Code (when we get there)

- Python 3.9+; PyTorch and NumPy are acceptable.
- Keep the core toolbench framework-agnostic where possible.
- Every tool returns a structured artifact and a manifest.
- Tests are required for edit operators and evaluation code.
- No silent training, no hidden state, no network access in the sandbox.
- Prefer small, composable modules over a monolith.

---

## A final norm

If you are about to write "the model understands the weights," replace it with what you actually measured: "the model identified the task above the architecture-only baseline," or "ablating the named heads reduced copying by 40%." Precision is the culture.
