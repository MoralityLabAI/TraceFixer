# TF-MATH-08 verification

Result package inspected at https://github.com/MoralityLabAI/TraceFixer/tree/687081283e15493b7074bade3876e7defbe3716e/research/tf-math-08.

- All three prefix checkpoints match prior recorded fingerprints; 12,288 direct captures and pool replays match exactly.
- Three complete trace receipts independently replayed byte-for-byte. Nine variable-arity model receipts independently reproduced byte-for-byte through the fit-diagnostic adapter, which adds fit evaluation only and compares the entire original receipt after removing the added field.
- Exact arity receipt reproduced byte-for-byte. All 22 receipt blob identities matched the remote tree; nine fit receipts were produced on the independent replays and have not received another full replay.
- Training and replay: V8 tool isolate, Float64, offline fixtures. No independent reviewer. Role-specific PCA directions are fit-selected; no audit tuning. No naturally erroneous v1 predictions; no genuine-error activation repair.
- Shell check in this turn: Node v22.16.0; `git ls-remote https://github.com/MoralityLabAI/TraceFixer.git HEAD` exited 128 with `Could not resolve host: github.com`. Fresh clone, standalone Git bundle and Node CLI replay not qualified. Commit-pinned source and receipts constitute the reproducibility package.
- Shell `command -v lean lake elan` checks found none. No actual kernel verification or real theorem receipt. Retain TF-MATH-05 formal obligations.
