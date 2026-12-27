# Experiments

This directory holds experiment briefs. A brief is written **before** the experiment runs, so the hypothesis, controls, and kill criterion are fixed in advance. Results are appended, not rewritten.

---

## Directory template

```text
experiments/NNN-short-name/
  README.md        # brief + results + decision
  config.yaml      # tasks, models, budgets, seeds
  logs/            # run directories following the logging standard
  analysis/        # notebooks or scripts, figures, tables
  artifacts/       # weights, patches, manifests (or pointers/hashes)
```

## Conventions

- **ID:** `NNN-short-name`, zero-padded, never reused.
- **Status:** `proposed`, `running`, `complete`, `abandoned`.
- **Claim level:** C0–C5 from [`docs/05-rigor.md`](../docs/05-rigor.md). State the highest level the design can support.
- **Research line:** R0–R7 from [`docs/01-research-agenda.md`](../docs/01-research-agenda.md).
- **Decision:** at the end of every experiment, write one of: continue, pivot, stop, replicate.
- **All runs:** log failures and abandoned branches; do not delete them.

---

## Index

| ID | Title | Line | Status | Claim level | Brief |
| --- | --- | --- | --- | --- | --- |
| 001 | Information ladder | R1 | proposed | C2 | [001-information-ladder](001-information-ladder/README.md) |
| 002 | Counterfactual twins | R1 | proposed | C2 | [002-counterfactual-twins](002-counterfactual-twins/README.md) |
| 003 | Programmability ladder | R2 | proposed | C2 | [003-programmability-ladder](003-programmability-ladder/README.md) |
| 004 | Bug injection and repair | R3 | proposed | C2 | [004-bug-injection-repair](004-bug-injection-repair/README.md) |
| 005 | Human pilot | R4 | proposed | C5 (pilot) | [005-human-pilot](005-human-pilot/README.md) |
| 006 | Baseline shootout | R7 | proposed | C4 | [006-baseline-shootout](006-baseline-shootout/README.md) |
| 007 | Loop-direction removal at tiny scale | R3 | complete | C1 | [007-loop-direction](007-loop-direction/README.md) |

---

## How to add an experiment

1. Copy the brief structure from an existing experiment.
2. Fill in the question, hypothesis, design, controls, metrics, budget, and kill criterion **before** running anything.
3. Open a PR with the brief only. Review it for controls and feasibility.
4. After approval, run the experiment and append results.
5. End with a decision and a link to the artifacts.
6. Update the index.

## Current priority

0. **007** — local loop-direction analogue; completed at toy scale (C1), next is
   a small real LM with a natural loop.
1. **001** — the read baseline; everything else depends on it.
2. **005** — the human pilot has the longest lead time; start recruitment early.
3. **004** — the most practical and safety-relevant editing line.
4. **006** — the skeptical check on every claim.
5. **002** — the bridge between reading and debugging.
6. **003** — the most striking claim; run it after the benchmark exists.
