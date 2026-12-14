# Post-failure layout diagnostic

TF-MATH-02 original result is preserved at e9585852fb07134605f288f13dde551ebda9d0c8. Identical fit-only seed replays (bag 29, attention 43) were probed on a crossed design: calibration versus audit prime ranges, alternating note placement versus context-prefixed event layout, and one versus two note events. The claims, trusted receipts and revocations are held fixed within a root across layout/note cells; only the positions and untrusted notes change. Exact oracle action and repair are asserted invariant; first-defect location is recomputed for the rearranged stream. All cells use the six known families, single defects, 20 roots per family, two note polarities. The calibration-range probe can reuse calibration roots and is for diagnosis only. Arithmetic parameters also vary with the prime, so the arithmetic factor is a range bundle rather than an isolated scalar. Neither model is tuned to these probes.

| Arithmetic | Layout | Notes | Bag joint | Bag completion | Bag invalid certs | Attention joint | Attention completion | Attention invalid certs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cal | alternating | 1 | 1246/2200 | 0/240 | 0 | 1924/2200 | 240/240 | 0 |
| cal | alternating | 2 | 484/2200 | 0/240 | 0 | 1956/2200 | 240/240 | 0 |
| cal | context | 1 | 320/2200 | 0/240 | 0 | 46/2200 | 0/240 | 0 |
| cal | context | 2 | 457/2200 | 0/240 | 0 | 46/2200 | 0/240 | 0 |
| audit | alternating | 1 | 1154/2200 | 0/240 | 0 | 1898/2200 | 240/240 | 0 |
| audit | alternating | 2 | 480/2200 | 0/240 | 0 | 1834/2200 | 240/240 | 0 |
| audit | context | 1 | 260/2200 | 0/240 | 0 | 40/2200 | 0/240 | 0 |
| audit | context | 2 | 382/2200 | 0/240 | 0 | 40/2200 | 0/240 | 0 |

The event-layout factor includes host context and the associated absolute-position shift; the one-to-two note factor also moves positions in some cells. A single factor effect is conditional on these precise constructions. The results separate failure modes for planning, not confirmatory causal identification in trained circuits. In particular raw attention features use learned absolute slots and the second note changes pooling competition. The next run should test layout augmentation and relative or pointer-style localization, with untouched fresh roots. Report counterexample recognition as well as legitimate completion and invalid certifications; full models and interventions stay gated. The original audit is never relabelled or discarded.

Reproduce with `node run_layout.mjs --check`. The diagnostic uses the same deterministic source and fit seeds, no external dependencies or tools. No standalone Git bundle or fresh clone available because shell DNS cannot resolve github.com.
