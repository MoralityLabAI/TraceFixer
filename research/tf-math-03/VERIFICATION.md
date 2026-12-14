# Remote replay verification

Verified package commit: `41882b8de02f2213a3d68d171e5cacd256afbc63`

https://github.com/MoralityLabAI/TraceFixer/tree/41882b8de02f2213a3d68d171e5cacd256afbc63/research/tf-math-03

- Remote branch head matched the package commit when checked.
- All 21 package files fetched; blob identities matched the remote tree.
- Frozen gym check passed (21,228 targets, 84,912 gate trials, 15,096 layout pairs, 10,614 note pairs).
- Baseline receipt reproduced byte-for-byte.
- Registered relative-masked arm (all three seeds) reproduced byte-for-byte.
- Full ordinal diagnostic receipt reproduced byte-for-byte, including matching aggregate counts on three calibration-selected checkpoints.
- Full exploratory recovery receipt reproduced byte-for-byte (three augmented seeds).
- The other four registered arms were executed and their receipts committed, but complete independent replay was not repeated in this handoff. Two of these have selected-checkpoint aggregate replay within the diagnostic.
- Runtime: V8 tool isolate. Fresh clone and standalone Git bundle blocked by shell DNS: git ls-remote returned exit 128, Could not resolve host: github.com. Node CLI not exercised. No full transformer, Lean, GPU, Blue Beam or causal repair qualification.

Verdict: COMPETENCE_GATE_FAILED. Reproduction of a failure is not competence. The reproducibility package includes the source, frozen generator and all receipts.
