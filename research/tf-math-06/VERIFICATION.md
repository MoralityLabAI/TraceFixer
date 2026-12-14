# TF-MATH-06 verification

Verified results commit: [7013eb65e9faa2d146ae0f3340d4bf6cecf43792](https://github.com/MoralityLabAI/TraceFixer/tree/7013eb65e9faa2d146ae0f3340d4bf6cecf43792/research/tf-math-06).

- Remote branch head matched the inspected result commit. Eight receipt blob identities matched the Git tree.
- Frozen qualification and all 89,656 valid admission checks replayed from remote source.
- Integrated exact-control receipt byte-identical on remote-source replay.
- Local seed 43 and contextual seed 29 complete JSON receipts byte-identical on remote-source replay.
- All six training runs executed and committed. Local seeds 17/29 and contextual seeds 17/43 were not independently rerun in this handoff. The prior diagnostic rebuilt the TF-MATH-05 seed 43 checkpoint fingerprint and matched its recorded full aggregate before probing.
- V8 tool isolate, Float64. The shell has Node v22.16.0, but `git ls-remote https://github.com/MoralityLabAI/TraceFixer.git HEAD` returned exit 128, `Could not resolve host: github.com`. Fresh clone, standalone Git bundle, and Node CLI replay remain unqualified. Commit-pinned code and receipts are the reproducibility package.
- No Lean, Lake or elan available in shell. No kernel proof, real verifier receipt, external side effect or causal activation repair claimed.
- Independent review unavailable. Context arm registered after observing local results on the same frozen developmental grid. All gates remain scoped to privileged finite witnesses and synthetic host trust.
