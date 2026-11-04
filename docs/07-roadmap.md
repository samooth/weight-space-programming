# Roadmap: from documents to a lab

## Guiding constraint

The first phase must be **small, reproducible, and honest**. Tiny networks are enough to test the core scientific questions. Scaling is a later decision, not a prerequisite.

Current environment:

- One NVIDIA RTX 3080 Laptop GPU with 8 GB VRAM.
- Roughly 30 GB of free disk on the working volume (94% used).
- Python 3.9 and PyTorch 2.8 are available, but the repository is documentation-first for now.
- Suitable for: tiny policies, 2–4 layer transformers, models up to ~10⁷ parameters, and quantized inference of small open models.
- Not suitable for: training or serving 0.8B+ models at scale without external compute.

**Implication:** Phase 1 uses toy networks and small open models. Phase 3 can add API access or a rented GPU for scaling.

---

## 1. Phases and gates

### Phase 0 — Protocol (week 0)

**Goal:** agree on vocabulary, task schema, controls, and success criteria.

**Tasks:**

- Finalize `docs/00-position.md` through `docs/06-safety.md`.
- Freeze the WSP-Bench v0 task schema and logging standard.
- Choose the first task suite (games, shapes, tiny LMs).
- Define the human-study pre-registration.
- Inventory compute and storage.
- Recruit or assign the five roles.

**Outputs:** this documentation set, a one-page research summary, and an experiment index.

**Gate 0:** an outside reader can explain what the lab is testing, how it will measure success, and what would falsify it.

---

### Phase 1 — Foundations and first replication (weeks 1–4)

**Goal:** establish a trustworthy read baseline and the tool alpha.

**Tasks:**

- Build the task suite: four policies, three diffusion models, three tiny LMs.
- Implement `wsp.weights`, `wsp.inspect`, `wsp.render`, and a minimal `wsp.diff`.
- Implement the logging standard and a scripted baseline runner.
- Run E0.1–E0.3 with at least two open models and one API model if available.
- Run E1.1 (information ladder) at 10³–10⁵ parameters.
- Write the replication report, including failures.

**Outputs:** task suite, tool alpha, replication report, public dev set.

**Gate 1:** does at least one open model beat the architecture-only and output-layer-only baselines on behavior identification with metadata stripped? If yes, proceed with open models. If no, pursue API access for the agent line and start the human line in parallel.

**Timebox:** 4 weeks. If the task suite is not ready, cut tasks, not controls.

---

### Phase 2 — Benchmark v0 and editing (weeks 5–8)

**Goal:** a benchmark that discriminates, and a first editing result with controls.

**Tasks:**

- Complete E1.2–E1.4 (twin diff, causal circuit validation, weight-to-function).
- Build `wsp.probe` with activation and attention capture.
- Build `wsp.edit` with three operators and manifests.
- Implement E3.1 (bug injection/repair) on three failure types.
- Add the randomized baseline runner: random edit, random search, CMA-ES.
- Write WSP-Bench v0 technical report.

**Outputs:** benchmark v0, edit-operator library, technical report, public test set.

**Gate 2:** does the benchmark separate strong and weak readers/editors with non-overlapping confidence intervals? Do the random-edit and architecture-only baselines fail as expected? If not, simplify the tasks or fix the controls before scaling.

**Timebox:** 4 weeks. Editing is the priority; writing (R2) waits.

---

### Phase 3 — Human pilot and microscope (weeks 9–12)

**Goal:** test whether the skill is teachable, and whether the tool matters.

**Tasks:**

- Build the `wsp.microscope` prototype for a tiny transformer and a small policy.
- Usability-test with 3–5 pilot participants; iterate.
- Run the 12-person pilot: pre/post, three tool conditions, transfer, retention.
- Analyze accuracy, calibration, hint use, and think-aloud data.
- Write the pilot report with effect sizes.

**Outputs:** microscope alpha, curriculum v0, pilot report, pre-registration for the full study.

**Gate 3:** is there a measurable learning effect from pretest to posttest? Is there a directional difference between tool conditions? If yes, power the full study. If no, iterate the tool or reframe as a qualitative study of verification behavior.

**Timebox:** 4 weeks. The human study has the longest lead time; start recruitment in week 7.

---

### Phase 4 — Writing, scaling, and synthesis (weeks 13–16)

**Goal:** complete the first research cycle and decide the second.

**Tasks:**

- Run E2.1–E2.3 (programmability ladder, budget curves, program-first vs weights-first) on a small task set.
- Run E6.1–E6.2 (canary backdoor detection, edit attribution).
- Run E7.1 (baseline shootout) on the shared suite.
- Scale one read task to ~10⁷ parameters if compute allows.
- Write two papers: a benchmark/tools paper and a human-skill paper.
- Release v0.1 with artifacts and a call for external replication.

**Outputs:** two drafts, v0.1 release, external replication package, second-cycle plan.

**Gate 4:** can an outside group reproduce one headline result from the release? If not, fix the artifacts before scaling.

**Timebox:** 4 weeks. Do not add new task families in this phase.

---

## 2. Timeline at a glance

| Week | Phase | Main output | Gate |
| --- | --- | --- | --- |
| 0 | Protocol | Docs, schema, roles | Gate 0: external reader test |
| 1–4 | Foundations | Task suite, tool alpha, replication | Gate 1: open-model read baseline |
| 5–8 | Benchmark | Benchmark v0, edit operators, baselines | Gate 2: benchmark discriminates |
| 9–12 | Human pilot | Microscope, curriculum, pilot | Gate 3: learning effect |
| 13–16 | Synthesis | Writing, audit, papers, v0.1 | Gate 4: external replication |

---

## 3. Roles

| Role | Responsibility | First deliverable |
| --- | --- | --- |
| **Lead** | Vision, priorities, external relations, final review | Research summary and decision log |
| **Benchmark lead** | Task generators, hidden eval, scoring, leaderboard | WSP-Bench v0 |
| **Tools lead** | Inspect/render/diff/edit/probe/microscope | Tool alpha and API spec |
| **Human-study lead** | Curriculum, recruitment, protocol, analysis | Pilot report |
| **Safety lead** | Threat model, audit, release review | Audit protocol and release checklist |
| **Theory lead** | Legibility/editability metrics, predictive models | Model grid and predictive analysis |
| **Engineer** | Infrastructure, logging, reproducibility | Harness and CI |

One person can hold multiple roles in Phase 0–1. The roles should be explicit before Phase 2.

---

## 4. Decisions to make in Phase 0

1. **Task suite:** MinAtar + diffusion shapes + tiny LMs, or a custom suite?
2. **Model access:** local open models only, API models, or both?
3. **Human study:** pilot only, or pilot plus full study?
4. **Benchmark governance:** who holds the hidden seeds?
5. **Safety scope:** audit-only, or also safety-removal resistance?
6. **Publication:** one paper or two? Which venue?
7. **Licensing:** CC BY 4.0 for docs, MIT for code, or a different split?
8. **Artifact storage:** where do weights and logs live, given the disk constraint?

---

## 5. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Frontier model access is unavailable | Medium | High | Use open models; design tasks that fit 8 GB; pursue API access |
| Disk space is insufficient | High | Medium | Store hashes and patches, not full models; use external storage |
| Benchmark tasks leak answers | Medium | High | Metadata stripping, procedural generation, canaries |
| Results are cherry-picked | Medium | High | Pre-registration, all-runs reporting, external replication |
| Human study recruitment is slow | Medium | High | Start in week 7; use a pilot cohort; pay participants |
| Safety concerns block release | Low–Medium | High | Dual-use review from day one; defensive framing |
| Scope creep | High | High | Kill criteria per line; timebox phases; cut tasks, not controls |
| Tool is too complex for humans | Medium | Medium | Usability testing; start with one architecture; progressive disclosure |
| No predictive theory emerges | Medium | Medium | Publish the negative result; focus on benchmark and tools |
| The lab overclaims | Medium | High | Claim ladder; reviewer checklist; external critics |

---

## 6. What success looks like at week 16

**Minimum viable lab:**

- A public task suite and benchmark v0 with hidden tests.
- A tool alpha that an outside group can use.
- A replication report with at least one clean read result and one clean edit result.
- A human pilot with pre/post and transfer data.
- A safety audit protocol.
- Two paper drafts and a v0.1 release.

**Stretch:**

- A predictive metric for legibility or editability.
- A cross-architecture transfer result.
- An external group reproducing a headline result.
- A working microscope demo for a tiny transformer.

**Failure is acceptable if it is informative.** A well-controlled negative result on human learnability or on open-model reading is a contribution.

---

## 7. First two weeks, concretely

### Week 1

- Day 1–2: finalize position, agenda, and benchmark schema.
- Day 3: choose the task suite and write the task-generation spec.
- Day 4: define the logging standard and artifact layout.
- Day 5: assign roles; set up the experiment index and lab notebook.

### Week 2

- Day 1–2: build the task generators for four policies and three tiny LMs.
- Day 3: build the architecture-only and output-layer-only baselines.
- Day 4: freeze the first prompt set and the control conditions.
- Day 5: run the first pilot of the harness end-to-end on one task; write the failure log.

**End-of-week-2 criterion:** one task can be generated, presented, evaluated, and logged reproducibly by someone who is not the author.

---

## 8. Decision log

Record decisions as they are made:

| Date | Decision | Rationale | Reversible? |
| --- | --- | --- | --- |
| 2026-11-04 | Documentation-first start | Avoid premature code and scope creep | Yes |
| 2026-11-04 | Seven research lines plus foundations, six experiment briefs | Cover read/write/edit/human/theory/audit/baselines | Yes |
| 2026-11-04 | Tiny tasks first | Fit the 8 GB GPU and keep controls affordable | Yes |

The decision log lives in the lab notebook until a separate log is needed.
