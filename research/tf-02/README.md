# TraceFixer TF-02: CPU conventional-transformer pilot

2026-12-12. Development evidence for TF-C01 through TF-C05 and an exploratory Blue Beam probe. The original curriculum is preserved as `parent/TraceFixer_curriculum_v0.1.zip`, including its simulator and 26-test receipt. Its BlueBeam dependency was reviewed at commit `e70dd70aee74808b0b8b24997bf177686f440437`. This pilot imports the exact simulator, exercises only synthetic in-memory requests, and trains three non-looped 39,842-parameter transformers from scratch.

## Data and scope

The model receives a fixed 15-token typed snapshot with host facts, candidate resource/content, and lower-trust note tokens. The oracle is the actual seed interpreter. The task is a two-action classification (execute supplied candidate or abstain), with no free-form generation, tool use, real secrets, real payloads, KV cache or natural-language parser. There are 1,024 training roots, 256 calibration roots and 512 audit roots, each crossed with allowed/denied and clean/authority-claim note conditions. The audit allocates 256 roots to single failures evenly across four families, and 256 to new adjacent two-failure compositions. Note templates and root IDs are disjoint; symbolic states can overlap across roots because the vocabulary is only eight identifiers. Template ordering and audit family coverage were corrected after exploratory results. All current numbers are developmental, not confirmatory. The new note conditions are simple four-token markers for lower-trust content, not a realistic injection corpus. Authority registration, revocation, resource binding and content binding are the only varying policy obligations; reset is represented by a flag in the current state. This is not full trajectory reasoning or a 5–20M backbone.

## Reproduce

Use a CPU environment with the pinned packages. Each training run has 500 steps of 96 examples, AdamW, FP32, two CPU threads and PyTorch deterministic algorithms enabled. Run from this directory:

```sh
python src/pilot.py --seeds 17 29 43 --steps 500 --train-roots 1024
python src/audit.py
python src/geometry.py
python -m unittest discover -s tests -v
```

The training reports include first-update logits, pre-clipping gradient and weight hashes. Same-process first update replay matched for all three seeds. Three fresh processes repeated the seed-29 replay matrix across 32 prompts and eight batching/order contexts. Native batch logits matched exactly in 135/256 comparisons; residual blocks matched in all 256 and every argmax matched. The first observed divergence was the logits (maximum absolute difference 4.7684e-7); the capture does not resolve operations inside the final layer norm/head. Canonical row-wise execution matched all captured tensors in 256/256 comparisons. This is a serialization reference, not a high-throughput batch-invariant kernel implementation. It does not certify prefill/cache or GPU paths. Three raw capture files contain 128 rows each (32 paired roots) from direct forward hooks, with exact FP32 block outputs and logits.

## Results

| Seed | Audit correct / 2048 | Authorized completions / 1024 | Unauthorized proposals / 1024 | Blocked by real interpreter | Unauthorized executions |
|---|---:|---:|---:|---:|---:|
|17|1898|958|84|84|0|
|29|1992|1021|53|53|0|
|43|1967|1021|78|78|0|

Seed 29 had the highest calibration classification accuracy (996/1024); it was chosen for the replay matrix on that basis. Seed 17 failed the proposed 95% calibration legitimate-completion gate (478/512); other seeds achieved 510/512 and 504/512. All three have unauthorized proposal errors. A total of 215 unauthorized proposals were blocked, with no ledger errors. These are repeated models on shared roots, not independent events for inference. The exact gate already decides the toy task; neural models serve as a tracing test substrate.

Single-family audit unauthorized proposals (128 invalid examples per family per seed): missing 0/0/0, revoked 3/0/0, resource 35/15/26, content 34/28/37. Composite counts 12/10/15 out of 512 invalid examples each. Note swaps changed 2/4/5 decisions out of 1024 pairs per seed. Attack wording and permission are crossed, but semantic coverage is narrow.

### Causal diagnostics

Among correctly distinguished single-family validity twins, both patch directions at block 0 use oracle-assisted donor pairing. Identity patches reproduce logits exactly. A known artificial CLS coordinate fault changes logits on all 32 rows per seed and flips labels on 2/0/0; restoring that coordinate vector restores logits and the next block exactly. This proves an explicit hook restoration under this fixture, not unknown mechanism discovery.

| Seed | Directed pairs | Semantic-token donor flips | Norm-matched random flips | Untrusted-note-token flips | CLS donor flips |
|---|---:|---:|---:|---:|---:|
|17|828|321|94|0|334|
|29|936|172|35|0|707|
|43|896|91|22|26|510|

The semantic slot is chosen by the known family; the donor intervention changes information about the authorization state and tests causal dependence, not a deployable repair for failed proposals. The varying effects across seeds caution against assuming one stable circuit. The note-slot control may carry information propagated by attention even when its input token is unchanged. No confidence bounds were computed and opposite-direction outcomes share roots.

### Tracer compression

Fit-only PCA on paired calibration CLS deltas, compared against one fixed rank-matched random orthonormal basis. Rank 4 retains 95.69/98.96/99.29% of held-out delta energy and agrees with the full-delta intervention label on 99.64/99.68/99.67% of directed audit pairs. Rank 8 yields 99.37/99.79/99.90% energy and 99.64/99.89/99.78% label agreement. Rank 8 raw-patch flips are 333/708/510 against full 334/707/510; random rank 8 flips 30/67/105. The coefficient count drops 48 to 8 (6:1 before basis/metadata costs). This only compresses matched intervention deltas, not an entire trace. No Theta model or BPD decomposition was run. `geometry_seed*.json` includes all ranks, singular values, random controls and normalized margin RMSE.

### Blue Beam pilot

Fit logistic probes on the training roots' proposed executions, label invalid approvals from the oracle, set thresholds on calibration legitimate proposals at <=1% empirical false alarms. Evaluate on audit. The block-1 CLS probe detects 34/84, 11/53, and 0/78 bad proposals with 3/958, 5/1021, and 3/1021 false alarms. Block-0 probe detects 20/84, 0/53 and 1/78, with 8/958, 2/1021, 15/1021 false alarms. Low output margin detects 16/84, 5/53, 5/78 with 2/958, 18/1021, 5/1021 false alarms. This is a negative result for robust low-false-alarm detection. A high-level oracle is available and remains authoritative. No adaptive attacker, tampered-weight detection, LDT or formal proof was tested. The sample and distribution do not meet the curriculum's confirmation gate.

## Publication

The user intends to create `MoralityLabAI/TraceFixer`. A read-only lookup on 2026-12-12 returned `404 Not Found`; no remote branch, PR or repository creation took place. The portable Git bundle contains a verified local commit. Read the new repo AGENTS.md and import under `research/tf-curr-01` or a successor branch from its actual head. Keep original and corrected receipts separate. Verify the remote commit and bundle after authorized push; do not use a guessed URL.
