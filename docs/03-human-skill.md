# Human skill: can weight-space programming be taught?

## The missing baseline

The blog's opening claim is that reading weights is "practically impossible" for almost any human. That is a reasonable intuition, but it has not been tested with good tools. The difference matters:

- If humans **can** learn to read and edit weights with the right representations, WSP becomes an engineering discipline with human oversight, teaching, and career paths.
- If humans **cannot**, WSP remains an LLM-only capability, and verifying a weight edit means trusting another model or a behavioral test suite.

This document defines **weight literacy**, a curriculum, a tool philosophy, and a study protocol to measure whether the skill is teachable.

---

## 1. What is weight literacy?

We define weight literacy as five measurable competencies:

1. **Predict:** given weights and an architecture, predict the network's behavior on a specified input or family of inputs.
2. **Localize:** identify the substructure (layer, head, neuron, direction, circuit) responsible for a behavior.
3. **Edit:** propose a minimal weight change that causes a specified behavioral change.
4. **Forecast side effects:** predict what else the edit will change.
5. **Verify:** design a causal test that distinguishes a real mechanism from a plausible story.

A person who can do all five on novel small networks is weight-literate. A person who can do only the first is a weight reader. A person who can do only the third by trial and error is an editor, not a programmer.

This definition is deliberately behavioral. It does not require introspective access to a "mental model," though we study mental models qualitatively.

---

## 2. Research questions

- **RQ1. Representation.** Which external representations of weights make reading and editing learnable?
- **RQ2. Practice.** Does prediction-first, counterfactual practice produce transferable skill, or only task-specific tricks?
- **RQ3. Mental models.** What models do learners build, and where do they break?
- **RQ4. Comparison.** How do humans compare with LLM agents under equal information and budget?
- **RQ5. Minimum tooling.** What is the smallest toolset that lets a competent ML engineer debug a weight edit?
- **RQ6. Retention.** Does the skill persist after a week, and does it transfer across architectures?

---

## 3. Hypotheses

| ID | Hypothesis | Prediction | Falsified if |
| --- | --- | --- | --- |
| H4.1 | Interactive counterfactual tools beat static visualizations, which beat raw weights | Accuracy: interactive > static > raw | No condition difference after training |
| H4.2 | Prediction-first practice improves transfer | Higher novel-net accuracy than free exploration | Equal transfer with and without prediction |
| H4.3 | LLM co-pilots trade speed for learning | Faster during practice, weaker retention if used before prediction | Co-pilot improves both speed and retention |
| H4.4 | Skill transfers across architectures | Above-chance on held-out architecture after 3–5 hours | At-chance transfer despite within-task gains |
| H4.5 | Experts and novices use different cues | Experts cite spectra/invariants; novices cite output layers/surface stats | No qualitative or quantitative difference |
| H4.6 | Calibration improves with feedback | Brier score decreases across modules | Confidence grows without accuracy |

---

## 4. Curriculum

The curriculum is a ladder. Each module has a concrete artifact, a prediction exercise, an edit exercise, and an assessment. The first four modules can be done with tiny networks on a laptop.

| Module | Objective | Example network | Prediction exercise | Edit exercise | Assessment |
| --- | --- | --- | --- | --- | --- |
| **0. Weight numeracy** | Read shapes, norms, spectra, and what a matrix does | Linear map | Which input direction is amplified? | Scale one singular direction | 5 short items |
| **1. Single unit** | Infer a neuron's feature from its weights | One ReLU unit or linear probe | What input pattern maximizes it? | Change the feature threshold | 5 items |
| **2. MLP circuits** | Reverse-engineer small Boolean/threshold circuits | 2-layer MLP for AND/OR/XOR | Predict the truth table | Rewire one hidden unit to change one row | 6 items |
| **3. Convolutional filters** | Read spatial structure | Small CNN edge detector | Draw the filter | Rotate the detector | 5 items |
| **4. Attention heads** | Classify head type from QK/OV | 2-layer attention-only transformer | Previous-token, induction, or copying? | Turn off copying with a minimal edit | 8 items |
| **5. Policies** | Diagnose a control failure | Small policy network | Why does the agent get stuck? | Add a backup-and-jump path | 4 scenarios |
| **6. Tiny language model** | Localize a behavior in a transformer | 2–4 layer character LM | Which layer/head causes repetition? | Remove a loop direction | 4 scenarios |
| **7. Editing lab** | Integrate predict–localize–edit–verify | Mixed | Predict side effects | Full repair with a budget | 3 capstones |

**Time:** 6–8 hours total, split into 3 sessions of 2–2.5 hours. Module 0 can be assigned as pre-work.

**Hints:** Every task has a five-level hint ladder: (1) restate the goal, (2) point to a layer, (3) point to a substructure, (4) name the mechanism, (5) show the answer. Hint usage is recorded and analyzed; it is a dependent variable, not a failure.

**Feedback:** After each prediction, the learner sees the true outcome and a short causal explanation. After each edit, the learner sees the behavioral result and a side-effect panel.

---

## 5. Tool conditions

The study manipulates the representation, not the task.

### Condition A: Raw

- Weight tables, tensor names, shapes.
- A basic numerical summary (min, max, mean, std).
- No visualizations, no interaction, no LLM.

This is the control and the closest to current practice.

### Condition B: Static

- Heatmaps of weight matrices.
- Singular-value spectra.
- Per-neuron and per-head summary cards.
- Weight-diff views for edited models.
- No counterfactual interaction and no LLM.

### Condition C: Interactive microscope

- Linked panes: behavior ↔ activations ↔ weights.
- Click a neuron/head to highlight its incoming/outgoing weights.
- Counterfactual slider: change a weight or direction and see the behavioral effect immediately.
- Prediction mode: commit a prediction before revealing the outcome.
- Diff ghost: overlay base and edited behavior.
- Semantic zoom: model → layer → head/neuron → weight.
- Hint ladder.

### Condition D: Microscope + co-pilot

- Everything in C.
- An LLM assistant that can answer questions, propose hypotheses, and suggest edits.
- The assistant is instructed not to give the answer directly unless asked three times.
- All assistant messages are logged.

The primary comparison is **A vs B vs C**. Condition D is a separate, smaller study on co-pilot effects.

---

## 6. Study design (pilot)

### Participants

- 12 participants for the pilot.
- Inclusion: comfort with Python and basic neural networks; no requirement of mechanistic interpretability experience.
- Stratify by prior interpretability experience: 4 none, 4 some, 4 experienced.
- Exclusion: authors of the study, anyone who has seen the task answer keys.

### Design

- Within-subject, counterbalanced order of tool conditions (Latin square).
- Three sessions:
  1. **Session 1:** consent, pretest, Module 0–2 training, immediate posttest.
  2. **Session 2:** Module 3–6 training, transfer test on a held-out architecture.
  3. **Session 3 (1 week later):** retention test, capstone, interview.
- Each session: 2–2.5 hours, breaks included.
- Think-aloud during a subset of tasks; screen and audio recorded with consent.

### Tasks

- **Pretest:** 12 items spanning modules 1–4, no hints.
- **Training:** 30 items with feedback and hint ladders.
- **Posttest:** 12 parallel items, no hints.
- **Transfer:** 8 items on an architecture not used in training (e.g., train on MLPs, transfer to attention-only transformers, or vice versa).
- **Retention:** the posttest, one week later.
- **Capstone:** one repair task with a 30-minute budget and a side-effect panel.

### Measures

**Performance:** accuracy, exact match, time-to-solution, hint level used, edit sparsity, side-effect score.

**Calibration:** confidence rating per item; Brier score; ECE.

**Cognitive load:** NASA-TLX after each session.

**Mental models:** think-aloud transcripts, concept maps before/after, short interview.

**Tool use:** clicks, counterfactual queries, LLM messages, time per pane.

**Affect:** self-efficacy scale (pre/post), brief usability scale.

### Analysis

- Primary: mixed-effects logistic regression of accuracy on condition, time, and prior experience, with random intercepts for participant and item.
- Secondary: paired comparisons with Holm correction; bootstrap confidence intervals.
- Calibration: Brier score decomposition.
- Qualitative: thematic analysis of think-aloud and interviews, coded by two raters with agreement reported.
- Power: the pilot estimates effect sizes for a full study (target N = 24–36).

### Ethics

- Informed consent; ability to withdraw; no deception.
- No recording without explicit consent.
- Tasks are synthetic; no personal data.
- Results reported in aggregate; quotes anonymized.
- Pre-registration of hypotheses and analysis plan before data collection.

---

## 7. What the microscope must do

The tool is part of the intervention, so it needs its own design rationale. Full specification in [`04-toolbench.md`](04-toolbench.md).

### Design principles

1. **Link representations.** A behavior without the responsible weights is a demo; weights without behavior are numerology. The tool should keep both visible.
2. **Prediction before reveal.** The learner commits to an expectation, then sees the outcome. This turns passive viewing into deliberate practice.
3. **Counterfactuals, not just correlations.** The learner changes one thing and observes the effect. This is how causal mental models form.
4. **Semantic zoom.** The learner can move from model to layer to head to weight without losing context.
5. **Diff-first.** When comparing two models, show what changed and what did not, not two full weight dumps.
6. **Progressive disclosure.** Start with structure, then numbers; do not drown the learner in 10⁶ floats.
7. **Uncertainty is visible.** The tool should say when a summary is lossy or a claim is unverified.
8. **No anthropomorphic labels unless validated.** "This head copies" is a hypothesis, not a fact, until ablation confirms it.

### The three-pane layout

```text
┌──────────────────────┬──────────────────────┬──────────────────────┐
│ BEHAVIOR             │ COMPUTATION          │ PARAMETERS           │
│ input / output       │ activations          │ weights              │
│ rollout / logits     │ attention pattern    │ neuron/head cards    │
│ side-effect panel    │ causal trace         │ diff view            │
└──────────────────────┴──────────────────────┴──────────────────────┘
```

Clicking a behavior selects the computation that produced it. Clicking a computation highlights the parameters that contributed. Clicking a parameter shows its effect on behavior.

### Prediction mode

Before revealing an outcome, the learner answers:

- What do you expect to happen?
- How confident are you?
- Which substructure is responsible?

The tool stores the prediction, reveals the ground truth, and updates the learner's calibration record.

### Counterfactual editing

- Edit one weight, row, direction, or head.
- Re-run the behavior on a fixed input panel.
- Show the delta, not just the new output.
- Undo/redo and compare branches.
- Record the edit as a manifest for later verification.

---

## 8. What success looks like

The pilot succeeds if:

1. Learners improve from pretest to posttest with a large effect size (target Cohen's *d* > 0.8).
2. The interactive condition outperforms raw weights on transfer (target +20 percentage points).
3. Calibration improves, not just confidence.
4. At least half of participants can complete a capstone repair with a sensible rationale.
5. The qualitative data reveals a coherent, teachable strategy rather than rote hints.

A negative result is publishable if the design is sound: it would say that weight reading is not a human-learnable skill at this scale, which has direct implications for oversight.

---

## 9. Threats to validity

| Threat | Mitigation |
| --- | --- |
| **Task leakage** | Parallel test forms; held-out architectures; no answer keys in the tool |
| **Practice effects** | Counterbalanced conditions; parallel items; control group with raw weights |
| **Selection bias** | Stratified recruitment; report demographics and prior experience |
| **Demand characteristics** | Neutral instructions; no expected-direction hints; pre-registration |
| **Novelty effect** | Three sessions; retention test; measure tool use over time |
| **Experimenter bias** | Blind scoring where possible; two coders; pre-registered analysis |
| **Small sample** | Pilot for effect sizes; full study powered accordingly |
| **Tool bugs** | Pilot usability testing before the study; log every interaction |
| **Overclaiming** | Report transfer and retention, not just within-task gains |

---

## 10. Longer-term questions

- Is there a **weight-literacy ceiling** for humans, and does it depend on network size?
- Do experts develop **invariant cues** that transfer across architectures, or do they learn architecture-specific tricks?
- Can **LLM-generated explanations** accelerate human learning without creating dependence?
- What is the right **division of labor** between a human and an agent: human predicts, agent verifies? Agent proposes, human audits?
- Can weight literacy be taught in a **university course** or a **professional certification**?
- Does human oversight actually catch **malicious or unsafe edits** better than automated tests?

These questions connect the human line to the audit line (R6) and the science line (R5).
