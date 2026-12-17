# Weight-Space Programming Lab

> Can a mind — human or machine — look at a neural network's weights, understand what the network does, and change those weights to change the behavior?

This repository is a research lab for **Weight-Space Programming (WSP)**: reading, writing, and editing neural network weights directly, around a natural-language specification, without gradient descent.

It starts from the November 2026 result *[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)* by Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. That work is an existence proof: frontier LLMs can sometimes identify what a network was trained to do, write small networks from scratch, and repair a model by editing a tiny fraction of its weights.

We treat it as a starting point, not a conclusion.

**North star:** make weight space *legible*, *editable*, *teachable*, and *auditable*.

---

## The gap

The blog demonstrates capability. It does not yet establish a discipline. Three gaps matter most:

1. **Mechanism.** When a model says "this network plays Breakout," is it reading circuit structure, exploiting a prior about PPO networks, recognizing training artifacts, or implicitly simulating a forward pass? We need controls that separate these explanations.
2. **Generality.** The results use curated architectures, small samples, and tasks the model may have seen. We do not know where the capability boundary is, how it scales, or whether it survives procedurally generated networks.
3. **Teachability.** No human baseline exists. If people cannot learn to read and edit weights even with good tools, WSP remains an LLM-only skill and human oversight of weight-level changes becomes much harder. If they can, WSP becomes an engineering discipline.

A fourth gap is practical: **there is not yet a shared, open benchmark with hidden tests, matched baselines, and reproducible logs.** Without one, every new demo is hard to compare and easy to overinterpret.

---

## What we build

Three coupled artifacts:

| Artifact | Purpose |
| --- | --- |
| **WSP-Bench** | Procedurally generated, hidden-test tasks for reading, writing, and editing weights, with budget-normalized metrics and controls. |
| **WSP Toolbench** | Inspection, rendering, diffing, editing, probing, microscope, and audit tools shared by LLM agents and humans. |
| **WSP Curriculum** | A weight-literacy curriculum and a human study protocol to test whether the skill is teachable. |

The benchmark makes claims comparable. The toolbench makes weight space legible. The curriculum makes the skill transferable. Each one feeds the others.

---

## Research lines

| Line | Core question | First deliverable |
| --- | --- | --- |
| **R0. Foundations** | Can we reproduce the core results with open models under clean controls? | Replication report and shared task suite |
| **R1. Reading** | What can be recovered from weights alone, and by what mechanism? | Information-ladder benchmark |
| **R2. Writing** | When can a model write a functioning network from a specification? | Programmability map |
| **R3. Editing** | What makes a weight edit causal, local, and general? | Bug-injection repair benchmark |
| **R4. Teaching** | Can humans learn to read and edit weights with good tools? | Microscope prototype and pilot study |
| **R5. Science** | What properties of a network predict its legibility and editability? | Predictive metrics and scaling analysis |
| **R6. Audit** | Can we detect, attribute, and verify weight-level manipulation? | Weight-audit protocol |
| **R7. Baselines** | At matched budgets, when does WSP beat search, training, and steering? | Public leaderboard and "when not to use WSP" guide |

Full designs, hypotheses, controls, and kill criteria are in [`docs/01-research-agenda.md`](docs/01-research-agenda.md).

---

## Principles

1. **Behavior is ground truth.** A weight edit matters only if it changes behavior under a held-out evaluation.
2. **Causal validation over plausible stories.** If a reader claims "these heads implement copying," ablate them and measure the effect.
3. **Budget-matched comparisons.** Tokens, forward passes, wall-clock, and human minutes are part of the result, not footnotes.
4. **Controls or it did not happen.** Metadata stripping, weight permutations, label permutations, random edits, and output-only baselines are mandatory.
5. **Humans and agents share the toolbench.** A representation that helps an LLM should be testable on a person, and vice versa.
6. **Negative results are results.** Failed edits and unreadable networks are first-class findings.
7. **Safety is a design constraint.** Weight editing is dual-use. We build audit and verification alongside capability.

---

## Repository map

```text
README.md                     This overview
docs/
  00-position.md              Thesis, bets, and boundaries
  01-research-agenda.md       Research lines with experiments and kill criteria
  02-benchmark.md             WSP-Bench v0 specification
  03-human-skill.md           Weight-literacy curriculum and study protocol
  04-toolbench.md             Tool specifications and design principles
  05-rigor.md                 Controls, baselines, statistics, logging
  06-safety.md                Threat model, audit, and release policy
  07-roadmap.md               16-week plan, roles, compute, decision gates
  08-reading-list.md          Annotated bibliography
  09-glossary.md              Shared vocabulary
  10-web-studio.md            Interactive web workbench plan and Phase 1 status
experiments/
  README.md                   Experiment template and index
  001-information-ladder/     What information in weights supports reading?
  002-counterfactual-twins/   Can readers localize a behavioral difference?
  003-programmability-ladder/ What makes an architecture writable?
  004-bug-injection-repair/   Can editors repair known failures?
  005-human-pilot/            Can novices learn weight reading?
  006-baseline-shootout/      Is WSP better than matched black-box search?
tools/
  README.md                   CLI, formats, edit operators, install notes
  wsp/                        numpy-first inspection/render/diff/edit package
  wsp/templates/              self-contained interactive explorer page
  llm/                        function schemas, adapter, and agent prompt
  examples/                   tiny synthetic weights
  tests/                      standard-library test suite
tutorial/                     Interactive web tutorial (hub, sessions, labs)
notes/                        Dated lab notebook entries
```

---

## Status

**Phase 0.5: protocol plus a v0 read/write toolbench.** The task schema, controls, and logging standard are documented. `tools/` now contains a dependency-light CLI and LLM adapter for manifests, statistics, budgeted rendering, semantic diffs, manifest-producing edits, static HTML reports, an offline interactive weight explorer (`wsp explore`), a localhost workbench server (`wsp serve`), a NumPy MLP forward-pass probe (`wsp probe`), an optional transformer probe (`wsp probe-hf`) with attention, logit lens and head ablation, plus a microscope M1-M5 snapshot (`wsp microscope`: behavior, attention, activations, ablations, weight linking), a benchmark runner (`wsp bench`), an audit tool (`wsp audit`), a stdio MCP wrapper (`wsp mcp`), sharded-safetensors/HF checkpoint loading, GGUF reading with NumPy dequantization, tokenizer-exact and streaming renders, and a standard-library test suite (182 tests).

The next milestone is to freeze WSP-Bench v0 and run the first information-ladder replication on a tiny open model. Current constraints: one 8 GB laptop GPU and limited free disk. Phase 1 is scoped to tiny networks and small open models; scaling requires additional compute.

---

## Get involved

Useful roles at this stage:

- **Benchmark lead** — task generators, hidden evaluation, scoring.
- **Tools lead** — inspect/render/diff/edit/probe/microscope.
- **Human-study lead** — curriculum, recruitment, protocol, analysis.
- **Safety lead** — threat model, audit, release review.
- **Theory lead** — legibility/editability metrics and predictive models.

If you want to contribute, open an issue with one of: `[task]`, `[tool]`, `[study]`, `[theory]`, `[safety]`.

---

## Attribution

The starting point is:

> Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights." November 2026. <https://rikiyat.github.io/blog/weight-space-programming/>

The authors released complete logs at [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) and an edited Qwen3.5-0.8B at [RikiyaT/Qwen3.5-0.8B-weight-space-programming](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming). We are not affiliated with the authors; this is an independent research effort.

Unless stated otherwise, documentation in this repository is licensed under CC BY 4.0 and future code under MIT. Third-party artifacts keep their own licenses.
