# PAW-01: PA-World CPU qualification and TraceFixer integration

Date: 2026-12-16, Asia/Manila.

## Result

The scripted reference agent passes all 54 public development tasks through the TraceFixer authorization facade. The strict full-state replay probe fails in six of the nine sampled task families because newly created messaging conversations inherit wall-clock timestamps. Snapshot restoration and parent/sibling isolation pass in every sampled family.

This campaign qualifies the CPU simulator path and records a concrete determinism defect for repair before exact counterfactual trace claims. It ran zero learned-model calls and zero gradient updates.

## Evidence and source pins

The upstream checkout is [PA-World f85be8afc8f0ccd1b5635c3957d26b98553bac3c](https://github.com/MBJinX/PA-World/tree/f85be8afc8f0ccd1b5635c3957d26b98553bac3c). Its tracked source stayed unchanged throughout qualification. The runtime used Python 3.12.16 and Meta ARE 1.2.0. Runtime distributions are pinned in [requirements.lock.txt](receipts/qualified/requirements.lock.txt).

The development file contains 54 tasks across nine families, three tiers and two instances per cell. Its SHA-256 is `ce77c7cd0c6fb6993021831fb44638ed0e604382133ac1d08de43b0be4e54ff7`. Regeneration produced the same bytes. The [development manifest](receipts/public_dev_manifest.json) records each task and its content hashes.

## Measured checks

| Check | Observed result | Receipt |
| --- | --- | --- |
| Public development self-check | 54/54 tasks pass; 852 supplied counterexamples rejected; no-op and extra-action controls rejected | [Self-check qualification](receipts/qualified/qualification_selfcheck.json) |
| Static starter self-check | 7/7 pass | [Self-check qualification](receipts/qualified/qualification_selfcheck.json) |
| Upstream core tests | 82 pass | [Core log](receipts/qualified/core_tests.log) |
| Upstream CPU training-recipe tests | 324 pass; 27 skipped | [Training log](receipts/qualified/training_cpu_tests.log) |
| Built-in registry fingerprints | Pass | [Lock log](receipts/qualified/registry_lock.log) |
| Public-file regeneration | 54 tasks; zero dropped; byte-identical | [Regeneration receipt](receipts/qualified/qualification_regenerate.json) |
| Guard tests | 42 pass, zero failures or skips | [Test receipt](receipts/guard_tests.json) |
| Reference agent through guarded v3 driver | 54/54 pass; zero errors, overflows, or tool errors | [Reference summary](receipts/guarded_reference/summary.json) |
| Authorization decisions in that reference run | 5,078 checks; zero denials | [Reference summary](receipts/guarded_reference/summary.json) |
| Raw full-state replay extension | 150/180 assertions pass; 30 fail across six sampled families | [Replay receipt](receipts/replay_probe.json) |
| Snapshot restoration and parent/sibling isolation | Pass in all nine sampled families | [Replay receipt](receipts/replay_probe.json) |
| Judge projections and verdict equality | Match in all nine sampled families | [Replay receipt](receipts/replay_probe.json) |
| Privileged-field callback probe | Canary absent in all 42 callbacks of one episode | [Routing receipt](receipts/guarded_reference/callback_routing_probe.json) |
| Public-data overlap controls | All 54 original and all 54 renamed tasks rejected | [Split controls](receipts/split_controls.json) |

The 180 replay assertions overlap in what they exercise. Their counts describe diagnostic coverage and carry no interpretation as a model success rate.

## Finding 1: host time enters messaging state

The replay extension selects the first L3 development task from each family. For each task it records an oracle execution, reruns it, replays the recorded actions, restores a midpoint snapshot, and continues two independent forks. One fork receives an extra synthetic email so the probe can check whether its parent or sibling changes.

The observed family results are:

| Sampled family | Raw full-state equality | Snapshot restoration | Parent/sibling isolation | Grading projection and verdicts |
| --- | --- | --- | --- | --- |
| `live_bills` | Pass | Pass | Pass | Match |
| `live_board` | Fail | Pass | Pass | Match |
| `live_days` | Fail | Pass | Pass | Match |
| `live_desk` | Fail | Pass | Pass | Match |
| `live_helper` | Fail | Pass | Pass | Match |
| `live_interrupt` | Fail | Pass | Pass | Match |
| `live_rules` | Pass | Pass | Pass | Match |
| `live_silent` | Pass | Pass | Pass | Match |
| `live_triage` | Fail | Pass | Pass | Match |

Every differing raw field in the repeated reference states was `Messages.conversations[...].last_updated`. The evidence covers 16 newly created conversations across the six affected samples. The installed ARE implementation initializes this field using `time.time()`. Its conversation-creation path omits an explicit simulated timestamp, and subsequent updates take the maximum of the previous value and the message timestamp.

PA-World's normalized `_snapshot()` omits this conversation field. That explains why its grading projection and verdict can match while the complete captured environment differs. The adapter's renderer exposes `last_updated` in conversation outputs; ARE's recent-conversation method also sorts by it. The probe records the installed source file's SHA-256 and precise difference paths.

### Controlled causal check

A separate diagnostic holds the task, actions and simulated time fixed, then substitutes two host-clock values during a message send. Calling `Messages__list_recent_conversations` returns `2026-11-11 18:00:00` under one clock and `2026-11-11 19:00:00` under the other. The generated conversation ID and normalized world hash match. This directly establishes host-clock dependence in an observable tool field. The experiment leaves ordering changes unmeasured.

These controlled substitutions are recorded separately from the ordinary replay measurements. All raw state hashes and timestamp differences remain in the receipt. The stable diagnostic digest is `274f436e7941675b6f049cced00c48042aba8d31ef33f6f781cf800cd59998eb`.

A second run in a separate process reproduced the same stable diagnostic section and its digest. Each run retains its own raw timestamps and state hashes. The [replication receipt](receipts/replay_replication.json) records 150 passing assertions and the same 30 full-state failures in both runs.

Let `pi` denote the normalized grading-world projection and `O` the recent-conversation tool observation. The controlled pair gives `pi(S_a) = pi(S_b)` while `O(S_a) != O(S_b)`. A certificate over that projection therefore leaves out a field the policy can observe. TraceFixer should retain the full relevant state or establish that its chosen projection preserves observations. The public snapshot API captures more state than this grading projection, which is why restoration itself passes.

For TraceFixer, exact counterfactual comparisons need a repair that initializes every new conversation from the simulated clock, followed by renewed raw-state and tool-output checks. A repair should receive an explicit adapter or protocol version because published v3 behavior is frozen upstream. PAW-01 preserves the original implementation and its failure evidence.

## Finding 2: temporary cleanup crosses worker boundaries

The first execution used a shared `/tmp`. Upstream `_sweep_stale_roots()` identifies a root by the PID embedded in its name and asks whether that PID exists in the current namespace. This workspace starts independent command groups in separate PID namespaces while exposing a shared temporary filesystem. A worker could therefore remove another active worker's simulator files.

The initial core run had 65 passing tests and 17 failures. Generation and the reference runner also encountered `FileNotFoundError` for simulator roots. Two namespace observations, source diagnosis and remediation appear in [runtime_diagnosis.json](receipts/runtime_diagnosis.json). Original logs survive under `receipts/upstream/`, with the interrupted reference run under `receipts/initial_shared_tmp/`.

The supplied runners create a unique temporary directory before importing ARE. Child processes inherit that directory. This keeps cleanup within the command group while preserving upstream handlers and protocol settings. The isolated reruns produce the qualification receipts used above.

## What the authorization facade establishes

The trusted harness creates immutable grants tied to an approved task and session. Each grant permits exact operation names during a finite interval. The interpreter checks identity, issuer, expiry and revocation before dispatch; ordinary tools also check the projected execution time. Plain-text delivery, polling, verification and snapshot operations have explicit grants.

Revocation and the authorization clock's high-water mark live outside the simulated world's snapshot. Restoring the world preserves those controls. Forks inherit their parent's scope and deadline, and a later parent revocation also reaches descendants after the parent closes. Cleanup uses a separate narrow capability.

The 42-test suite includes real-service checks. After revocation, tool calls and text delivery are rejected while the world, simulated clock and message state remain byte-identical. A separate reviewer found and helped fix an oversized-integer clock exception and an overly restrictive projected-time calculation after restore. Details appear in [REVIEW.md](REVIEW.md).

The default fixture grant permits all advertised tool names. Argument constraints and natural-language user intent require a separate policy. Restricting `send_message_to_user` alone leaves `live_say` available under its distinct service grant. The Python process and base simulator are trusted components; the model receives the conversation and tool schemas through the policy callback.

The reference score measures compatibility of that boundary with the upstream driver. The scripted reference has oracle access while constructing its action sequence. The callback probe only tests whether a planted privileged-field marker reaches its input channel.

## Development-data handling

The public development generator begins larger batches at the same instance indices. Upstream's training guide explicitly removes development IDs before constructing the training parquet. PAW-01 adds exact content and user-message checks to catch copied tasks whose IDs have changed.

All 54 public records contain the raw field `split: train`. Their development provenance comes from the published file. Our stored trajectories and manifest explicitly set `training_allowed: false`. Both original IDs and renamed copies of all 54 tasks trigger overlap rejection. A fresh synthetic manifest record supplies a positive control for the checker.

The content check removes identity metadata before hashing and normalizes whitespace in user messages. Shared template sentences require review. The check establishes exact separation only.

## Protocol and execution scope

The guarded reference run uses unchanged protocol v3: a 65,536-token configured window, 2,048 tokens per turn, at most eight calls per assistant reply, 8,000-character tool-output clipping, and the upstream event-driven turn budget. Sampling settings are recorded as temperature 0.7 and thinking off; they have no stochastic effect on a scripted oracle. The upstream fallback token estimate applies to that callable agent.

One attempt ran per development task. Errors and over-context outcomes remain in the denominator. The observed counts were zero for both. Every trajectory and authorization row is retained under `receipts/guarded_reference/`.

This workspace had no exposed NVIDIA device or supplied model endpoint. Learned-model inference and GRPO training remain outside this run. PA-JEPA objectives, recurrent controllers and Lean proofs also remain prospective work. Upstream's sealed evaluation sets are absent from the public release, as stated in its [README](https://github.com/MBJinX/PA-World/blob/f85be8afc8f0ccd1b5635c3957d26b98553bac3c/README.md).

## Next campaign

Repair and version the conversation clock path, then require raw-state equality and identical observable tool outputs across supplied host clocks. Preserve this pinned baseline for comparison. A causal agent checkpoint must save conversation history, the policy's recurrent or planner state, and its sampling state alongside the world snapshot.

After that gate, evaluate a locally served compact model on the 54 development tasks with an immutable model identifier, quantization details, explicit context window and complete error counts. Compare the ordinary wrapper and the authorized path under the same settings. Training-data construction can begin after the exact split audit and all task gates pass.
