# 005 — Human pilot: can weight literacy be taught?

**Status:** proposed
**Research line:** R4 (Teaching)
**Claim level targeted:** C5 (pilot; not confirmatory)
**Owner:** unassigned

---

## Question

Can motivated ML practitioners learn to read and edit small neural networks in three sessions with a microscope, and does the tool representation matter?

## Hypothesis

- **H4.1:** Interactive counterfactual tools beat static visualizations, which beat raw weights.
- **H4.2:** Prediction-first practice improves transfer to novel networks.
- **H4.4:** After 3–5 hours of deliberate practice, learners can read novel architectures above chance.
- **H4.6:** Calibration improves with feedback, not just confidence.

## Why it matters

This is the lab's distinctive bet. If the skill is teachable, WSP becomes an engineering discipline with human oversight. If it is not, that is an important negative result for AI governance.

## Design

### Participants

- 12 participants for the pilot.
- Comfortable with Python and basic neural networks.
- Stratified by prior interpretability experience: 4 none, 4 some, 4 experienced.
- Exclusions: study authors; anyone who has seen the answer keys.

### Conditions

- **A. Raw:** weight tables and basic stats.
- **B. Static:** heatmaps, spectra, per-head/neuron cards, diff views.
- **C. Interactive microscope:** linked panes, counterfactual edits, prediction mode, hint ladder.
- **D. Co-pilot (optional sub-study):** C plus an LLM assistant.

The primary comparison is A vs B vs C. Condition order is counterbalanced.

### Sessions

1. **Session 1 (2.5 h):** consent, pretest, Modules 0–2, immediate posttest.
2. **Session 2 (2.5 h):** Modules 3–6, transfer test on a held-out architecture.
3. **Session 3 (1.5 h, one week later):** retention test, capstone repair, interview.

### Tasks

- Pretest: 12 items across single units, MLPs, and attention heads.
- Training: 30 items with feedback and a five-level hint ladder.
- Posttest: 12 parallel items, no hints.
- Transfer: 8 items on an architecture not used in training.
- Retention: the posttest, one week later.
- Capstone: one repair with a 30-minute budget and a side-effect panel.

## Metrics

- Accuracy, exact match, time-to-solution.
- Calibration: Brier score and ECE.
- Hint level used.
- Edit sparsity and side-effect score on the capstone.
- NASA-TLX cognitive load.
- Self-efficacy and usability.
- Think-aloud codes and mental-model maps.

## Controls

- Counterbalanced condition order.
- Parallel test forms.
- Held-out architecture.
- Retention test.
- Pre-registration.
- Two independent coders for qualitative data.
- Blind scoring where possible.

## Analysis

Mixed-effects logistic regression of accuracy on condition, session, and prior experience, with random intercepts for participant and item. Paired comparisons with Holm correction. Bootstrap confidence intervals. The pilot estimates effect sizes for a powered follow-up (N = 24–36).

## Deliverable

- A pilot report with effect sizes and confidence intervals.
- A revised curriculum and microscope.
- A pre-registration for the full study.

## Kill criterion

- If there is no pretest-to-posttest improvement after a usability-tested curriculum, publish the negative result and reframe the tool as a verification aid for LLM-proposed edits.
- If the only improvement is on items that appeared in training, the curriculum teaches task-specific tricks, not weight literacy. Redesign the transfer test.

## Dependencies

- Microscope prototype.
- Task bank with parallel forms and answer keys.
- Recruitment and ethics approval.
- Recording and analysis pipeline.

## Open questions

- How much prior ML knowledge is required?
- Does the co-pilot help or create dependence?
- Which module produces the largest transfer effect?
- Can participants articulate a causal mechanism, or only pattern-match?
