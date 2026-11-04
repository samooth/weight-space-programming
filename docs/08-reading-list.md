# Reading list

An annotated, opinionated bibliography. Status markers are honest: `[read]` means someone in the lab has read it and written notes; `[to read]` means it is queued; `[verify]` means the citation or claim needs checking before publication.

The fastest way to start is the **core** section: the blog, the logs, and the released model. Everything else is context.

---

## 1. Core: the result and its artifacts

- **[read] Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab. "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights." November 2026.**
  <https://rikiyat.github.io/blog/weight-space-programming/>
  The starting point. Read the experiment cards carefully; the control settings matter as much as the headline numbers.

- **[read] `RikiyaT/lm_understand-logs`.**
  <https://github.com/RikiyaT/lm_understand-logs>
  Complete logs for all eight experiments: prompts, responses, reasoning summaries, sandbox code, outputs, networks, and evaluations. The single most useful artifact for understanding how the results were produced. Read `harness/` and one experiment folder end to end before designing a replication.

- **[to read] `RikiyaT/Qwen3.5-0.8B-weight-space-programming`.**
  <https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming>
  The edited model from Experiment 8. Useful for studying the diff, the evaluation, and the generalization claims.

- **[to read] Hugging Face demo by Ahsen Khaliq.**
  <https://huggingface.co/spaces/akhaliq/weight-space-programming-demo>
  A live demo of the edited model. Useful for a quick behavioral sanity check, not for research.

---

## 2. Reading weights and mechanistic interpretability

These works define the methods WSP claims should be validated against. A WSP circuit claim that cannot survive an ablation is a story.

- **[to read] Nelson Elhage et al. "A Mathematical Framework for Transformer Circuits." Transformer Circuits Thread, 2021.**
  <https://transformer-circuits.pub/2021/framework/index.html>
  The canonical framework for thinking about attention heads as QK and OV circuits. Essential for Experiment 3-style claims.

- **[to read] Catherine Olsson et al. "In-context Learning and Induction Heads." Transformer Circuits Thread, 2022.**
  <https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html>
  The induction-head story. The blog's copying-head result is a direct application; the ground-truth method is here.

- **[to read] Nelson Elhage et al. "Toy Models of Superposition." Transformer Circuits Thread, 2022.**
  <https://transformer-circuits.pub/2022/toy_model/index.html> · arXiv:2209.10652
  Why individual neurons are often polysemantic, and why weight-space edits can have non-local effects.

- **[to read] Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov. "Locating and Editing Factual Associations in GPT" (ROME). NeurIPS 2022.**
  arXiv:2202.05262
  A template for causal localization and rank-one editing. Compare WSP edits to ROME-style edits.

- **[to read] Kevin Wang, Alexandre Variengien, Arthur Conmy, Buck Shlegeris, Jacob Steinhardt. "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small." ICLR 2023.**
  arXiv:2211.00593
  A careful circuit analysis with ablations. A good model for the evidence standard R1 should meet.

- **[to read] Nora Belrose et al. "Eliciting Latent Predictions from Transformers with the Tuned Lens." 2023.**
  arXiv:2303.08112
  A tool for reading intermediate representations; relevant to the probe tool and to human-facing explanations.

- **[to read] Arthur Conmy et al. "Towards Automated Circuit Discovery for Mechanistic Interpretability" (ACDC). NeurIPS 2023.**
  arXiv:2304.14997
  Automated circuit discovery is a natural baseline for "can an LLM find the circuit?" and a source of ground truth.

- **[to read] Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt. "Progress Measures for Grokking via Mechanistic Interpretability." ICLR 2023.**
  arXiv:2301.05217
  A case study in reverse-engineering a learned algorithm from weights. Useful for the weight-to-function task.

- **[to read] Trenton Bricken et al. "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning." Transformer Circuits Thread, 2023.**
  <https://transformer-circuits.pub/2023/monosemantic-features>
  Sparse autoencoders as a way to find features. Relevant to the science of legibility and to superposition controls.

- **[to read] Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, Lee Sharkey. "Sparse Autoencoders Find Highly Interpretable Features in Language Models." 2023.**
  arXiv:2309.08600
  A more method-focused treatment of dictionary learning.

- **[to read] David Lindner et al. "Tracr: Compiled Transformers as a Laboratory for Interpretability." NeurIPS 2023.**
  arXiv:2301.05062
  Compiles human-readable programs into transformers with known structure. **Highly recommended for this lab:** Tracr networks are ground truth for weight-reading and circuit-localization tasks, and they let us generate novel tasks procedurally.

---

## 3. Writing and editing weights

- **[to read] David Ha, Andrew Dai, Quoc V. Le. "HyperNetworks." 2016.**
  arXiv:1609.09106
  A network that generates weights for another network. The classic contrast to LLM-native weight writing.

- **[to read] Jonathan Frankle, Michael Carbin. "The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks." ICLR 2019.**
  arXiv:1803.03635
  Why sparse subnetworks can be trainable; relevant to the structure of writable and editable weights.

- **[to read] Gabriel Ilharco et al. "Editing Models with Task Arithmetic." ICLR 2023.**
  arXiv:2212.04089
  Weight-space arithmetic for behavior change. The obvious baseline for merging and steering edits.

- **[to read] Alexander Matt Turner et al. "Activation Addition: Steering Language Models Without Optimization." 2023.**
  arXiv:2306.03341
  Activation-space steering. A key comparison for weight-space steering: which is easier, more local, more robust?

- **[to read] Andy Zou et al. "Representation Engineering: A Top-Down Approach to AI Transparency." 2023.**
  arXiv:2310.01405
  Reading and controlling high-level representations. Relevant to the "remove a behavior" line.

- **[verify] AdderBoard.**
  A benchmark for hand-setting the weights of a tiny transformer. Cited in the blog. Verify the current URL and maintainers before citing.

- **[to read] The blog's references on compilers and weight generation.**
  In particular Tracr (above) and the weight-generation literature. The blog links to a compiler-from-programs paper; use the link in the post and verify the exact citation.

---

## 4. Optimization baselines

WSP claims must be compared with search and training at matched budgets. These are the baselines.

- **[to read] Tim Salimans, Jonathan Ho, Xi Chen, Szymon Sidor, Ilya Sutskever. "Evolution Strategies as a Scalable Alternative to Reinforcement Learning." 2017.**
  arXiv:1703.03864
  A strong gradient-free baseline.

- **[to read] Nikolaus Hansen. "The CMA Evolution Strategy: A Tutorial." 2016.**
  arXiv:1604.00772
  The standard derivative-free optimizer. Use it for the "is WSP better than search?" line.

- **[to read] Marcin Andrychowicz et al. "Learning to Learn by Gradient Descent by Gradient Descent." NeurIPS 2016.**
  arXiv:1606.04474
  Learned optimizers. The historical contrast: we used to encode inductive biases into tiny symbolic optimizers; WSP proposes a different direction.

- **[to read] Andrej Karpathy. "Software 2.0." 2017.**
  <https://karpathy.medium.com/software-2-0-a64152b37c35>
  The framing that weights are code written by optimization. Useful for the introduction of any WSP paper.

---

## 5. Human skill, tools, and HCI

- **[to read] Saleema Amershi et al. "Power to the People: The Role of Humans in Interactive Machine Learning." AI Magazine, 2014.**
  A foundational paper on interactive ML and human feedback. Relevant to the microscope and the study design.

- **[to read] Thomas R. G. Green. "Cognitive Dimensions of Notations." People and Computers V, 1989.**
  A framework for evaluating notations and tools. Useful for comparing weight representations.

- **[to read] Ben Shneiderman. "The Eyes Have It: A Task by Data Type Taxonomy for Information Visualizations." IEEE Symposium on Visual Languages, 1996.**
  The "overview first, zoom and filter, then details on demand" principle. Directly applicable to the microscope.

- **[to read] Ben Shneiderman. "Direct Manipulation: A Step Beyond Programming Languages." IEEE Computer, 1983.**
  Why immediate, reversible manipulation matters for learning.

- **[to read] K. Anders Ericsson, Herbert A. Simon. *Protocol Analysis: Verbal Reports as Data.* MIT Press, 1993.**
  The method for think-aloud studies.

- **[to read] Sandra G. Hart, Lowell E. Staveland. "Development of NASA-TLX (Task Load Index): Results of Empirical and Theoretical Research." 1988.**
  The standard cognitive-load measure for the human study.

- **[to read] Human–AI interaction and mental-model literature.**
  To be scoped. Look for work on how users build mental models of opaque systems, and on explanation faithfulness.

---

## 6. Safety and audit

- **[to read] Andy Arditi et al. "Refusal in Language Models Is Mediated by a Single Direction." 2024.**
  arXiv:2406.11717
  A clear demonstration that a safety-relevant behavior can be represented by a direction. The defensive lesson: redundancy matters.

- **[to read] Evan Hubinger et al. "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training." 2024.**
  arXiv:2401.05566
  Backdoors that survive safety training. Relevant to detection and provenance.

- **[to read] Nathaniel Li et al. "The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning." 2024.**
  arXiv:2403.03218
  A benchmark for measuring hazardous knowledge and unlearning. Relevant to the audit line and to the limits of removal.

- **[to read] Model supply-chain and backdoor-detection literature.**
  To be scoped. Look for weight-space, activation-space, and behavioral detection methods, and for false-positive rates.

---

## 7. Background: optimization, generalization, and representation

- **[to read] The mechanistic interpretability canon** beyond the items above: circuits, features, superposition, and causal interventions.
- **[to read] The model-merging literature**: task arithmetic, TIES merging, and their limits. Relevant to R3 and R6.
- **[to read] The unlearning literature**: what it means to remove a capability, and how to measure side effects.
- **[to read] The program-synthesis literature**: compiling specifications into programs. WSP is a new compiler target.

---

## 8. A four-week reading plan

**Week 1 — The result.**

- Blog post, all experiment cards.
- `lm_understand-logs` README, `harness/`, and Experiment 1.
- Write a one-page summary of what is and is not established.

**Week 2 — Reading weights.**

- Transformer Circuits framework and induction heads.
- ROME and IOI circuit.
- Tracr.
- Write a list of five circuit claims that could be tested causally.

**Week 3 — Writing and editing.**

- HyperNetworks, task arithmetic, activation addition.
- CMA-ES tutorial.
- Skim the model-merging and unlearning literature.
- Write the baseline table for E7.1.

**Week 4 — Humans and safety.**

- Interactive ML, cognitive dimensions, direct manipulation.
- Refusal direction, sleeper agents, WMDP.
- Draft the human-study protocol and the audit checklist.

---

## 9. Citation hygiene

- Prefer the original paper over a blog summary.
- Record the version and date; arXiv papers change.
- Verify titles, author lists, and venues before submission.
- Mark claims that come from a secondary source.
- Do not cite a paper for a result it does not report.
- Keep a BibTeX file once the reading list stabilizes.
