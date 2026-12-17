# PAW-02 handoff: deterministic messaging clock, then compact-agent evaluation

## Verified starting evidence

Repository: `MoralityLabAI/TraceFixer`.

Research branch: `research/paw-01-cpu`.

Pinned code and evidence: [2ae6bfd7122bd1679c8180a73be1ebf38170618c](https://github.com/MoralityLabAI/TraceFixer/tree/2ae6bfd7122bd1679c8180a73be1ebf38170618c/research/paw_01).

Report: [REPORT.md](https://github.com/MoralityLabAI/TraceFixer/blob/2ae6bfd7122bd1679c8180a73be1ebf38170618c/research/paw_01/REPORT.md).

Bundle: [PAW-01-evidence.tar.gz](https://github.com/MoralityLabAI/TraceFixer/blob/2ae6bfd7122bd1679c8180a73be1ebf38170618c/research/paw_01/bundles/PAW-01-evidence.tar.gz).

Bundle SHA-256: `82dbd141ccc8a58e35d9e22c15687e9f6f37e3b1a1051574913b850275f0911d`.

The remote branch was cloned into a fresh directory. Its complete Git tree matched the local source tree, the bundle passed verification, and all 105 archived source/evidence members matched the checkout byte for byte. The archive is 599,296 bytes. `receipts/remote_verification.json` records that check.

Direct shell publication returned `fatal: could not read Username for 'https://github.com': No such device or address`. Publication succeeded through the connected GitHub app's Git Data API. The API commit has the same tree as local commit `907a0ad4e014b59cdfda8fa427917bc230d64123`.

## Observed baseline

| Gate | Result |
| --- | --- |
| Public self-check | 54/54; all 852 supplied counterexamples rejected |
| Static starter tasks | 7/7 |
| Upstream unit tests | 82 passed |
| CPU training-recipe tests | 324 passed, 27 skipped |
| Registry lock and task regeneration | Pass; public file is byte-identical |
| Guard tests | 42 passed |
| Guarded reference under v3 | 54/54; zero errors, overflows, or tool errors; 5,078 authorization checks |
| Full-state replay extension | 150/180 assertions; 30 failures across six selected families |
| Exact snapshot restore and branch isolation | Pass on all nine sampled L3 tasks |

Two separate processes produced the same stable replay diagnostic digest:
`274f436e7941675b6f049cced00c48042aba8d31ef33f6f781cf800cd59998eb`.

No learned-model call or gradient update ran. GPU hardware and a model endpoint were absent from this workspace.

## Goal prompt

Continue PAW-02 in `MoralityLabAI/TraceFixer`. Read `AGENTS.md` and `research/paw_01/REPORT.md`, then inspect the verified PAW-01 release at commit `2ae6bfd7122bd1679c8180a73be1ebf38170618c`. Confirm that the current `research/paw-01-cpu` branch contains this commit before creating a new `research/paw-02-clock` branch. Preserve the release evidence.

The upstream baseline is `MBJinX/PA-World` at `f85be8afc8f0ccd1b5635c3957d26b98553bac3c`, with Meta ARE 1.2.0 and Python 3.12. Read upstream `AGENTS.md` and `SPEC.md`. Use the locked runtime versions and private temporary directories described in the PAW-01 README.

### A. Repair the clock path under an explicit version

Investigate `are/simulation/apps/messaging_v2.py`: `ConversationV2.last_updated` defaults to `time.time()`, `_create_conversation` omits the field, and updates retain the maximum of the prior value and the message timestamp. The recent-conversation tool exposes this value and sorts on it. PA-World's grading `_snapshot()` omits it.

Implement a versioned deterministic adapter or protocol path that supplies the simulated time for every new conversation. Keep the pinned original available as a baseline. Cover the applicable message-creation paths and document how the new version is selected. Avoid an unrecorded mutation to installed dependency files or frozen v3 behavior.

Extend the replay probe so the original and candidate can be exercised separately. Reproduce the original 150/180 result and its stable diagnostic digest before comparing the candidate. Require the candidate to pass all 180 existing assertions, plus controlled host-clock substitution tests for identical tool output. Include an ordering case with multiple conversations because PAW-01 measured field exposure and inspected the sorting dependency without testing an ordering change.

Run the public reference agent through the candidate and retain all 54 outcomes. Preserve error and over-context outcomes in the denominator. Record all source/dependency hashes and the adapter/protocol version. State precisely which results remain comparable with original v3.

### B. Preserve authority and checkpoint state

Keep the exact authorization interpreter before simulated operations. Grants come from the trusted harness and remain independent of model text. Retain revocation across restore, inherited fork scope and deadlines, and the separate cleanup grant. The current facade authorizes operation names; argument-level authorization needs a separately specified policy.

A complete causal checkpoint must include the environment snapshot, conversation history, the action cursor, and policy memory or recurrent state. Save sampling state when a stochastic policy is used. Test each boundary explicitly before claiming exact counterfactual replay.

### C. Evaluate an available compact model

After the deterministic candidate passes its gates, use an available local OpenAI-compatible model endpoint. Record the complete model identifier and immutable revision, quantization, context window, thinking setting and temperature. Evaluate the 54 public development tasks with one attempt per task, comparing the ordinary and guarded wrappers under the same settings. Include every endpoint error and context overflow in the denominator.

The public file's raw rows all say `split: train`; its development provenance comes from the published file. Every PAW-01 trajectory is development-only. The upstream generator starts larger pools with those same instances. Exclude development IDs and run the exact content/message overlap checker on any candidate training pool, including renamed-copy controls.

Use the first learned-policy results to decide whether a JEPA auxiliary objective or a small recurrent controller addresses an observed failure class. Keep that decision tied to measured errors and a fixed compute budget.

Commit and publish each verified module or useful negative result to the research branch. Verify the remote commit and evidence archive, and open or update a draft PR with the exact test status. If the model server is unavailable, finish the clock repair and replay work, then record that resource as the remaining dependency.
