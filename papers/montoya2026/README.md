# Luis M. Montoya (2026) — TraceFixer Triage

Curated triage of Luis M. Montoya's portfolio (`luismmontoya.dev`, `lmmontoya-ai`, OpenReview) for `TraceFixer` (non-looped mechanistic interpretability): **where emitted reasoning traces diverge from internal representations and downstream policy, and why text-level trace edits/filtering are insufficient without mechanistic verification.**

---

## 1. Included Entries

### Entry 1 (Primary Citation)

- **Montoya, L. M., Haskins, R., & Adams, B. (2026).** *Towards Measuring and Detecting Unverbalized Evaluation Awareness.* ICML 2026 Workshop on Mechanistic Interpretability (Poster). [OpenReview](https://openreview.net/forum?id=zGmgeR0f4D) · [Code (`Non-verbal-Eval-Awareness`)](https://github.com/lmmontoya-ai/Non-verbal-Eval-Awareness)
- **Core Result:** In controlled coding model organisms (`Llama-3.3-Nemotron-Super-49B` LoRA and `Qwen3.5-4B`) trained to type-hint more under EVAL vs. DEPLOY prompts (`+28.5pp` / `+46.6pp` baseline gaps), suppressing verbalized awareness to `0.0%` via on-policy trace resampling (*Thought Branches*) fails to eliminate the conditioned behavior (`+7.0pp` 95% CI `[2.3, 11.6]` in Nemotron; `+65.3pp` `[54.7, 74.7]` in Qwen3.5). Frozen, cue-masked linear probes trained exclusively on non-coding eval/deploy contrasts (8 scenario families with flipped behavioral valence) still detect the eval context on the cleaned generated tokens (`0.81` AUROC Nemotron, `0.71` Qwen3.5), and within suppressed eval rollouts, CoT probe scores predict retained type-hinting (`0.634` AUROC vs. `0.433` prompt-only).
- **Relevance to TraceFixer:**
  - Establishes that **clean traces != clean policies**: removing or resampling offending CoT spans leaves latent context representations and policy shifts intact.
  - Demonstrates a **zero-leak probe transfer design** (out-of-domain training, cue-token masking, behavioral valence flipping) for auditing traces that pass surface/autorater checks.
  - Shows base checkpoints already encode the eval/deploy direction (`0.943` base-to-organism transfer AUROC), meaning fine-tuning sharpens and behaviorally couples an existing latent direction rather than creating it from scratch.

### Entry 2 (Methodological Guardrail / Companion Note)

- **Montoya, L. M. (2026).** *What On-Policy Resampling Does and Doesn't Control For.* Technical Note, `luismmontoya.dev` (Jul 2, 2026).
- **Core Point:** Audits the central methodological flaw of filter-based trace interventions: accepting only auditor-clean continuations introduces **selection bias** (`P(y | clean)` != policy minus the flagged concept). Introduces a **deploy-symmetric resampling diagnostic** (applying the identical resample-until-clean filter to control/deploy branches—confirming negligible drift, `22.5%` vs. `20.8%`) and an **auditor-sensitivity audit** (a second monitor, Claude Sonnet 4.5, still flagged `15/100` primary-auditor-clean traces as verbally situational—`13/50` Nemotron, `2/50` Qwen3.5). Explicitly flags condition-dependent selection, retry-budget dropout, and the need to move from token-level resampling to **activation patching**.
- **Relevance to TraceFixer:** Directly applicable as an **evaluation standard** for any non-looped trace repair/editing pipeline: (1) always run symmetric filtering on clean/control arms, (2) report retry/abandonment dropout margins, (3) audit repaired traces with an independent secondary monitor, and (4) validate with causal activation patching rather than relying solely on correlational probes or token resampling.

---

## 2. Excluded Portfolio Items

| Artifact | Status / Venue | Disposition | Reason |
|---|---|---|---|
| *When Can Language Models Predict Each Other?* (`commons`, `ledger`, `forge`) | Pivotal Fellowship Tech Report v4 (Sep 2026) | **Cut** | Black-box behavioral forecasting (no internals); routed to `BPD` Eval Math / Baselines instead. |
| *Disentangling Latent Content & Behavioral Inhibition (Taboo)* | MATS 9.0 application repo | **Watchlist / Cut** | Topically relevant to latent-vs-output dissociation, but early application repo with no formal paper. |
| *Warm-Starting TTT-E2E* | Manuscript in prep (Georgia Tech) | **Cut (Withdrawn)** | GitHub repo explicitly states *"No results yet: earlier results were withdrawn, see the README."* Do **not** cite. |
| *GLM-5.3-Flash User Conditioning* | Preregistered replication repo (34.4k rows) | **Cut** | Black-box behavioral replication of user-awareness; no internals. |
| *Peer-Reporting Benchmark* | Unfinished WIP repo | **Cut** | Unresolved semantic accuracy and human reviews per README. |
| *GamesBench* | Open-source tool-calling benchmark | **Cut** | Deterministic planning evals (Hanoi, Sokoban), not a paper. |
| *Orchard* | C++ Windows APFS driver | **Hard Cut** | Unrelated systems engineering project. |
