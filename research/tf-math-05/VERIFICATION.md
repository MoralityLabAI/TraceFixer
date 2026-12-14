# TF-MATH-05 verification

Verified result commit: [0194dcfcab6e7dfb7bcfff9199b92516545e144b](https://github.com/MoralityLabAI/TraceFixer/tree/0194dcfcab6e7dfb7bcfff9199b92516545e144b/research/tf-math-05).

- Remote branch head matched the inspected commit and nine receipt blob identities matched the remote Git tree.
- Frozen qualification reproduced exactly (85,768 target checks, 343,072 guarded action trials, 42,884 layout pairs, 42,884 note pairs, 18,472 canonical append pairs, 829 uncached oracle checks).
- All six neural receipts (raw and witness seeds 17/29/43) replayed byte-for-byte from remote source, including all raw failures.
- Witness boundary, fresh algebra and mock proof contract receipts replayed byte-for-byte.
- V8 tool runtime, Float64. Node 22.16.0 exists in the local shell; the shell cannot clone the GitHub repo: `git ls-remote https://github.com/MoralityLabAI/TraceFixer.git HEAD` returned exit 128, `Could not resolve host: github.com`. Fresh clone, standalone Git bundle and Node CLI replay remain unqualified. The remote commit-pinned source and receipts form the reproducibility package.
- No Lean, Lake or elan installation found in the shell. No kernel execution, real proof acceptances or axiom report claimed.
- The assisted arm passes all numerical gates on a fresh self-authored grid. It is not independently reviewed, receives privileged witnesses, and uses a deterministic precedence reducer. Raw arm fails. The witness admission boundary and proof contract are standalone mock/deterministic tests; actual learned-inference integration and a trusted real proof verifier are outstanding.
