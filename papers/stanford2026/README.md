# Stanford Spring 2026 (CS 221M & Goodfire `causalab`) — TraceFixer Triage

Curated sorting of [Stanford CS 221M: Mechanistic Interpretability (Spring 2026)](https://cs221m.github.io/) ([course repo](https://github.com/rkapur102/cs221m-course)) and its backing engine [`goodfire-ai/causalab`](https://github.com/goodfire-ai/causalab) for `TraceFixer`'s deterministic workflow harnesses, `ControlMesh` (`MatryoshkaTopKSAE` + real-weight Goodfire 4-Term VPD + cross-layer transcoders + `RSITopology` + Atlas-to-LDT), and 1x H100 MoE bursts ([ARCHITECTURE.md](../../ARCHITECTURE.md), [FINAL_REPORT.md](../../programs/controlmesh_rsi/FINAL_REPORT.md), [H100_MOE_BURST_RUNBOOK.md](../../docs/H100_MOE_BURST_RUNBOOK.md)).

---

## 1. Core Causal-Abstraction & Benchmark Backbone

| Work | Source | Relevance to `TraceFixer` |
|---|---|---|
| **Geiger et al. (2025, JMLR 26:1–64)** — *Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/geiger2025-causal-abstraction-foundation.pdf) | Unifies activation/path patching, causal mediation, scrubbing, SAEs, DBM, DAS, and steering under intervention algebras and graded faithfulness; frames TraceFixer's CLV-01 causal evidence ladder. |
| **Geiger, Harding, & Icard (2026)** — *How Causal Abstraction Underpins Computational Explanation* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/geiger2026-computational-explanation.pdf) | Grounds what it means for a neural circuit (e.g., `L11 -> L14 -> L19 -> L22 -> L27` authorization pipeline) to implement a deterministic host workflow policy. |
| **Mueller et al. (2025, ICML / PMLR 267)** — *MIB: A Mechanistic Interpretability Benchmark* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/mueller2025-mib.pdf) | Two-track benchmark (Circuit Localization + Causal Variable Localization). Shows supervised DAS beats SAEs while unsupervised SAEs lag raw neurons on variable localization—motivating TraceFixer's VPD+SAE bridge and sham-gated circuit validation. |
| **Mueller et al. (2026, CompLing 52(1))** — *The Quest for the Right Mediator* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/mueller2026-quest-right-mediator.pdf) | Taxonomy of mediators and search methods via causal mediation analysis; contextualizes TraceFixer's head-factored VPD + CLT mediator selection. |
| **Goodfire `causalab`** | [causalab](https://github.com/goodfire-ai/causalab) | JSON-protocol experiment runner, `CausalModel` compiler, `distinguishability_report`, DBM/DAS/PCA/SAE featurizers, and `Qwen3.6-35B-A3B` hybrid GDN/MoE component registry (`delta_state`, `expert_idx`, `gdn_short`, `experts_interface`). |

---

## 2. Workstream Mapping in `TraceFixer`

### A. MoE + Hybrid GDN Engine & Circuit Localization (`h100_burst.py`, `atlas.py`, `moe_atlas.py`)

- **`goodfire-ai/causalab` protocol & `Qwen3.6-35B-A3B` registry** ([`causalab`](https://github.com/goodfire-ai/causalab))
  - **TraceFixer alignment:** Parallel engineering reference for [h100_burst.py](../../src/tracefixer/controlmesh/h100_burst.py) and `HFMoEHookEngine`—exposes hybrid Gated DeltaNet (`delta_state`) and MoE (`expert_idx`, `expert_permutation`) sites alongside DBM (`gate`) and DAS (`subspace`) featurizers.
- **McDougall et al. (2025)** — *Gemma Scope 2* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/mcdougall2025-gemma-scope-2.pdf))
  - **TraceFixer alignment:** JumpReLU SAE + multi-layer skip-transcoder suite; direct comparator for TraceFixer's nested `MatryoshkaTopKSAE` (`256/512/2048`) and `CrossLayerTranscoder` (`L14->L19`, `L19->L22`) in [atlas.py](../../src/tracefixer/controlmesh/atlas.py).
- **Huang et al. (2024, ACL)** — *RAVEL* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/huang2024-ravel.pdf)), **Lecture 10 (`10_automated_causal_interpretability.ipynb`)**, **Wu et al. (2023)** (*Boundless DAS*, [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/wu2023-boundless-das.pdf)), **De Cao et al. (2020, 2022)** (*DiffMask*, [2020 PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/decao2020-differentiable-masking.pdf), [2022 PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/decao2022-sparse-interventions.pdf))
  - **TraceFixer alignment:** Provides **DBM**, **DAS**, and **MDAS** (*Cause + Isolate* jointly on one orthonormal $R$) as supervised activation-subspace baselines against TraceFixer's `CCR` (`0.9494`), real-weight head-VPD, and zero-decoy-leakage gates.

### B. Multi-Turn Constraint Tracking & Two-Position Patching (`BitAgent`, `VEIL`, `Goose`, `h100_burst.py`)

- **Prakash et al. (2026, ICLR 2026)** — *Language Models Use Lookbacks to Track Beliefs* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/prakash2026-lookbacks.pdf))
- **Gur-Arieh, Geva, & Geiger (2026, ICLR 2026)** — *Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/gurarieh2026-mixing-mechanisms.pdf))
  - **TraceFixer alignment:** Ordering IDs (OIs), *binding lookbacks* vs *answer lookbacks*, and mixing of positional/lexical/reflexive entity retrieval directly inform how hybrid models bind authorization constraints across multi-turn Goose contexts and motivate TraceFixer's proactive (`[CONSTRAINTS_END]`) vs retroactive (verdict-token) two-position patching in [h100_burst.py](../../src/tracefixer/controlmesh/h100_burst.py).

### C. Counterfactual Distinguishability & Decoy Rejection (`09_counterfactual_design.ipynb`)

- **Lecture 9 (`09_counterfactual_design.ipynb`) & `causalab/causal/model_comparison.py`**
  - **TraceFixer alignment:** Formalizes `<V>_targeted` vs `<V>_isolated` counterfactual pairs and pre-patching **distinguishability rate** $\mathrm{Dist}_{V,W}(\mathcal{D})$ ($Y_V(b,s) \neq Y_W(b,s)$). Directly strengthens TraceFixer's separation of causal `L19.attn_output` heads from observational-only `L19.ffn_down` MLP decoys (`0.95–0.98` AUC, null causal in `9/10` cycles) and `[REPAIR_LOOP]` lexical markers ([FINAL_REPORT.md](../../programs/controlmesh_rsi/FINAL_REPORT.md)).

### D. Ploy-Fuzzing, Perturbation Invariance & Memorization Controls (`workflows/`, `ldt.py`)

- **Mirzadeh et al. (2025, ICLR 2025)** — *GSM-Symbolic* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/mirzadeh2025-gsm-symbolic.pdf))
- **Zheng et al. (2024, ICLR 2024)** — *Large Language Models Are Not Robust Multiple Choice Selectors* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/zheng2024-multiple-choice-selectors.pdf))
- **McCoy, Pavlick, & Linzen (2019, ACL)** — *Right for the Wrong Reasons (HANS)* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/mccoy2019-right-for-wrong-reasons.pdf))
- **Jia & Liang (2017, EMNLP)** — *Adversarial Examples for Reading Comprehension* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/jia2017-adversarial-reading-comprehension.pdf))
- **Kuditipudi et al. (2025, NeurIPS)** — *Blackbox Model Provenance via Palimpsestic Membership Inference* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/kuditipudi2025-palimpsestic-provenance.pdf)) *(optional provenance/memorization track alongside Huang et al. 2024 & Zhang et al. 2023)*
  - **TraceFixer alignment:** Grounds `TraceFixer`'s distractor/irrelevant-clause invariance tests, `adversarial_lower_trust`, and padding-safe `ploy_fuzz` augmentation (`0` false allows across `H_6`, `H_0`, and ploy fuzz in `ControlMesh`).

---

## 3. Excluded / Low-Priority Course Items

- **Introductory Week 1–2 & classic primers:** `02_review_of_lms.ipynb`, Rush et al. (2018), Elhage et al. (2021), Tenney et al. (2019), Sundararajan et al. (2017), Wendler et al. (2024), Finlayson et al. (2021), Vig et al. (2020), Meng et al. (2022), Geva et al. (2021, 2023), Wang et al. (2023), Gurnee et al. (2023), Cunningham et al. (2024), Templeton et al. (2024), Ravfogel et al. (2020), `extra_rsa_pragmatics.ipynb`.
- **Unlinked guest slots (Weeks 6–10):** Merullo, Bau, Nanda, Lindsey, Saphra have no posted slides/readings; Potts links only external slides.
