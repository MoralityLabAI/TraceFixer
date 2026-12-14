# TF-MATH-04 verification

Package verified at [fd34aa0b9838c3e95666a0953514128e034d0cf1](https://github.com/MoralityLabAI/TraceFixer/tree/fd34aa0b9838c3e95666a0953514128e034d0cf1/research/tf-math-04).

- Branch head matched the inspected commit; both registered and exploratory receipt manifests (21 model receipts) matched the remote Git tree.
- Remote source execution reproduced the frozen generator qualification and baseline receipt exactly.
- Three witness-assisted multilabel runs (17,29,43) and raw multilabel seed 29 reproduced their complete JSON receipts byte-for-byte.
- Evidence algebra receipt reproduced byte-for-byte.
- All 15 registered and six exploratory runs were executed and committed. The 17 other model receipts were not independently rerun in this handoff.
- Source: V8 tool runtime; exact floating point replay across other engines remains unqualified. Node 22.16.0 exists in the local shell, but the remote repository could not be cloned there. Actual shell test: `git ls-remote https://github.com/MoralityLabAI/TraceFixer.git HEAD` returned exit 128, `Could not resolve host: github.com`. No fresh clone, standalone Git bundle or Node CLI replay. Commit-pinned source and receipts constitute the reproducibility package.
- No local Lean executable was found; the algebra proof is mathematical prose with executable regression checks, not a kernel-checked theorem.

The experimental result is a qualified assisted developmental pass only. The preregistered tournament failed all-seed competence. The reused audit and privileged finite arithmetic witness features prevent a confirmatory unassisted claim.
