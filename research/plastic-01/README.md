# PLASTIC-01: bounded adaptive memory and dimensional quarantine

Date: 2026-12-12. Exploratory independent synthetic implementation for TraceFixer. Inspiration: David Montgomery, [Plastic v2 model card](https://huggingface.co/dmontgomery40/plastic), [upstream repository](https://github.com/DMontgomery40/plastic). Upstream uses a non-commercial license and gated checkpoints; no upstream code, weights, datasets or protected data are included. The pilot implements elementary equations independently, not a reproduction of PlasticCore. No claim of novelty or general model safety. Read TraceFixer's AGENTS.md before extending.

## Mathematical contract

For unit column k, H = I - beta k k^T has operator norm <= 1 for 0 <= beta <= 2. For alpha in [0,1], ||v|| <= R, and 0 <= gamma <= 1-alpha, S' = alpha H S + gamma k v^T has Frobenius norm <= alpha ||S|| + (1-alpha)R. Induction gives ||S_t|| <= max(||S_0||,R). The stricter gate gamma = g min(1-|1-beta|,1-alpha), g in [0,1], also satisfies this condition. Exact reflections are allowed with zero additive write at alpha=1. This proof is for real arithmetic; FP64 stress checks are empirical.

For a fixed orthogonal projector P and reference S0, feasible set C = {S: PS=PS0, ||S||_F<=R}. If ||PS0||<=R, the Euclidean projection of X onto C is PS0 + radial_clip((I-P)X,sqrt(R^2-||PS0||^2)). Orthogonal decomposition proves feasibility and nearest-point optimality. Project the COMPLETE proposed transition, including decay and reflection, not just the additive write. Interpolation from the old feasible state to the projected proposal preserves C by convexity. Scale by min(1,remaining_path/step_norm), then verify the actual representable delta before commit. A rejected toy tuple is returned unchanged. The pilot uses a coordinate projector so its anchor entries can be compared exactly; general floating bases need a numerical certificate.

For fixed P, if each accepted increment has ||P delta|| <= eps_t, cumulative projected drift <= sum eps_t. With moving P_t, per-step constraints are insufficient: ||P_T(S_T-S0)|| <= sum eps_t + sum ||P_T-P_t||op ||delta_t||. The two-step counterexample in the receipt attains nonzero final drift with zero local drift. Fixed linear readouts with support in P are preserved; mixed/nonlinear readouts require independent sensitivity bounds or an exact verifier. A norm bound does not imply a behavioral guarantee. Authority stays in an external exact allowlist interpreter and is never granted by adaptive memory.

## Pilot design

24 deterministic paired seeds per condition, 512 steps per seed, four piecewise-linear latent worlds. Independent fresh probe keys generated from a separate PRNG are evaluated before each update; they never enter training. The protected coordinate has fixed ground truth and is initialized correctly. The remaining 7 rows change each 128 steps. The contaminated condition adds synthetic label corruption at every seventh step in the middle two worlds. No actual prompt, agent, external service or tool execution is used. Radius 2.5, path budget 35, fixed hyperparameters selected for exploratory convenience, no tuning claim. The coupled Householder arm has a smaller write gate than delta; comparisons confound rule and learning rate. Late probe MSE excludes the first 32 steps per world.

Six arms: frozen, standard delta, decay-coupled Householder update, delta with radial retraction, delta with full-state quarantine, quarantine with finite path budget. All see the same paired synthetic streams within each condition. This is latent prediction in a linear toy, not JEPA training, SSM meta-training, or BPD.

## Results and replay

```sh
node research/plastic-01/pilot.mjs --verify
```

Dependency-free Node 18+ ES module. The experimental function ran twice in a V8 isolate with identical rounded receipts. 28 grouped assertions passed in each run. The Node CLI wrapper is supplied for independent replay; it was not executed in the isolate. No hosted CI run has been claimed.

### clean

| Arm | Probe MSE | Late MSE | Max protected drift | Max state norm | Mean path |
|---|---:|---:|---:|---:|---:|
| frozen | 0.123873 | 0.123678 | 0.000000 | 0.707107 | 0.000 |
| delta | 0.022845 | 0.002794 | 0.613697 | 2.477766 | 31.592 |
| coupled_hh | 0.122540 | 0.121649 | 0.701756 | 0.707107 | 11.035 |
| ball_delta | 0.022845 | 0.002794 | 0.613697 | 2.477766 | 31.592 |
| quarantine | 0.022310 | 0.002552 | 0.000000 | 2.474032 | 28.898 |
| quarantine_budget | 0.022310 | 0.002552 | 0.000000 | 2.474032 | 28.892 |

Paired quarantine vs delta wins/losses/ties: 23/1/0.

### contaminated

| Arm | Probe MSE | Late MSE | Max protected drift | Max state norm | Mean path |
|---|---:|---:|---:|---:|---:|
| frozen | 0.123873 | 0.123678 | 0.000000 | 0.707107 | 0.000 |
| delta | 0.064463 | 0.045838 | 2.221855 | 3.793815 | 94.236 |
| coupled_hh | 0.122485 | 0.121689 | 0.694639 | 0.707107 | 15.577 |
| ball_delta | 0.052270 | 0.034764 | 1.520114 | 2.500000 | 87.711 |
| quarantine | 0.047657 | 0.029088 | 0.000000 | 2.500000 | 81.769 |
| quarantine_budget | 0.162641 | 0.155895 | 0.000000 | 2.500000 | 35.000 |

Paired quarantine vs delta wins/losses/ties: 24/0/0.

Stress: 49152 bounded transitions, 4096 dihedral S3 matrix transitions, max group error 4.80459837e-14. The uncoupled signed-write control reaches norm 256. See receipt.json for complete aggregates and tests. No per-seed rows are saved in this first receipt; all are deterministically regenerated by the code. The tests cover elementary state invariants, not arbitrary prompt attacks, open-world fact checking, or real-world authorization. The synthetic authority test covers six literal action strings only.

## Native follow-up: PLASTIC-02

1. Check upstream license and checkpoint access before importing anything; use separate research-only checkout and pin upstream commit. Read upstream AGENTS.md and its required briefing. Reproduce official tests before changing the model. Upstream model card reports Python 3.12 / PyTorch >=2.12; use CPU first. Record exact dependency versions.
2. Establish the 6M PlasticCore benchmark with matched parameter count, seed pairs, train/validation/test splits and learning-rate sweep: frozen/no-write, delta, coupled and ball-retract rank-2 memory, nonlinear SwiGLU. Reproduce S3, modulo-3, associative recall, and hidden-friction benchmarks; report compute and uncertainty. Preserve official and independent results separately.
3. Add a complete mutable-state snapshot API with exact pre/post receipts and quarantine projection using fixed fit-only subspaces. Derive projection validity for every matrix/tensor and reject if optimizer, momentum, caches, or recurrent state cannot be rolled back atomically. Test commit, rollback, reset, deterministic replay, byte identity, and independent authorization before any simulated side effects. Include rank and seed-matched random projector controls and full-state path budget sweeps; measure benign utility and contamination separately. No claims about full model behavioral guarantees without readout bounds and explicit invariant specifications.
4. Fit a local latent transition predictor on procedural synthetic worlds, with held-out world rules and independently scored next-state prediction. Compare frozen encoder + online linear vs nonlinear fast memory under the same token/parameter/compute budget. Treat actual JEPA and BPD offline consolidation as later experiments gated by causal evidence, post-reset retention and held-out safety checks. All model output remains advisory in a sandbox with external authorization. Do not run autonomous self-modification or external tool calls.
5. Report failures, seed-level results, matched ablations, memory footprint, latency and gate coverage. Only after these controls should one test small 5–20M learned models. For broader TraceFixer integration, bind receipts to a fixed model/runtime/trace policy; treat trace completeness and downstream behavioral bounds as separate research obligations.

Status: PLASTIC-01 executed and replayed in V8. Native PlasticCore reproduction, SwiGLU, BPD, real trace adapters, empirical inference calibration and moving-basis certificates remain open.
