# TRACE-FSC-02

Status: finite executable qualification and 39 Lean theorem audits passed.
See REPORT.md for results, assumptions and remaining proof obligations.

## Reproduce

Run from the repository root with Python 3.12.16, Node 24.24.0 and Lean 4.19.0
to reproduce the recorded receipts byte for byte. The scripts use Python's
standard library; `lean/toolchain.json` identifies the official Lean distribution.

```bash
python3 research/trace_fsc_02/verify.py --lean /absolute/path/to/lean
```

The command independently replays the original pilot, compares every generated
finite artifact, runs semantic tests, recompiles the Lean source and replays the
mathematical claim examples. It checks the stored successful receipts. Toolchain
differences remain visible through version and executable hashes.

`trace-fsc-02-evidence.tar.gz` contains the original pilot and this complete
research directory under a `TraceFixer/` root. It includes the repository
instructions and license. Verify its deterministic manifest and bytes with:

```bash
python3 research/trace_fsc_02/make_bundle.py --verify
```

Within an unpacked copy, use `--verify-source` to check the included source
manifest. The archive file itself lives outside the extracted directory.

The external Lean distribution is identified by its own version and hashes.

Individual commands:

```bash
python3 research/trace_fsc_02/independent_replay.py --verify research/trace_fsc_02/receipts/pilot_replay.json
python3 research/trace_fsc_02/run.py --verify
python3 -m unittest discover -s research/trace_fsc_02 -p test_fsc.py -v
python3 research/trace_fsc_02/lean/check.py --lean /absolute/path/to/lean
python3 research/trace_fsc_02/mcc_verify.py
```

After an intentional source or environment change, regenerate finite receipts
with `run.py`, inspect the differences, then use `verify.py --write --lean ...`
to record a successful replay. Reference edits require an explicit new freeze.

## Contents

| Path | Purpose |
|---|---|
| references.py and reference_review.md | Frozen requirements and scope review |
| candidates.py | Candidate contracts authored separately |
| checker.py and receipt.schema.json | Finite coverage, realizability and countermodel evidence |
| repair.py | Counterexample-guided strengthening baseline |
| receipts/ | Complete results, witnesses, proofs and verification records |
| dataset/ | Public JSONL fixtures and family split manifest |
| lean/ | Definitions, proofs, statement inventory and compiler provenance |
| METRICS.md | Scope and denominator definitions |
| MATHEMATICAL_CLAIM_COVERAGE.md | Adapter design and synthetic claim examples |
| MODEL_EXPERIMENT.md | Fixed-budget follow-up design |
| SOURCES.md | Source retrieval and authorship record |
| HANDOFF.md | Continuation goal |

The model consists of pure finite relations and abstract event words. Each
coverage receipt carries its own universe and reference fingerprint. Positive
controls test admitted behavior; temporal progress has a separate proof scope.
