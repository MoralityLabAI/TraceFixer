# PAW-01: PA-World CPU qualification for TraceFixer

PAW-01 runs the public PA-World fixtures under the pinned upstream source and adds an authorization facade, exact replay probes, and a development-data overlap check. Read `REPORT.md` for observed results and the open determinism finding. All tasks and messages are synthetic.

## Source pins

| Component | Pin |
| --- | --- |
| PA-World | `f85be8afc8f0ccd1b5635c3957d26b98553bac3c` |
| Meta ARE | `meta-agents-research-environments==1.2.0` |
| Python used for qualification | `3.12.16` |
| Public development file SHA-256 | `ce77c7cd0c6fb6993021831fb44638ed0e604382133ac1d08de43b0be4e54ff7` |
| Runtime package pins | `receipts/qualified/requirements.lock.txt` |

PA-World is Apache-2.0 licensed and Meta ARE is MIT licensed. These packages remain external dependencies. This directory contains our integration code, test receipts, and synthetic development trajectories. Upstream tracked source remains unchanged.

## Install

Create sibling `TraceFixer` and `PA-World` directories. After checking out the TraceFixer commit supplied in the handoff:

```bash
git clone https://github.com/MBJinX/PA-World.git PA-World
git -C PA-World checkout f85be8afc8f0ccd1b5635c3957d26b98553bac3c
python3.12 -m venv PA-World/.venv
PA-World/.venv/bin/pip install -r TraceFixer/research/paw_01/receipts/qualified/requirements.lock.txt
PA-World/.venv/bin/pip install --no-deps -e PA-World
cd TraceFixer
```

The lock records runtime distribution versions. It does not pin wheel hashes or the operating system. Package installation requires network access or a populated package cache. The experiments use local fixtures and require no model endpoint.

## Reproduce

Use a fresh output directory for each run so earlier receipts survive.

```bash
../PA-World/.venv/bin/python research/paw_01/qualify.py \
  --upstream ../PA-World --out ../paw01-replay/upstream

../PA-World/.venv/bin/python research/paw_01/run_reference.py \
  --upstream ../PA-World --out ../paw01-replay/reference

../PA-World/.venv/bin/python research/paw_01/replay_probe.py \
  --upstream ../PA-World --out ../paw01-replay/replay_probe.json

../PA-World/.venv/bin/python research/paw_01/dataset_manifest.py \
  --tasks ../PA-World/data/dev/live_dev.jsonl \
  --out ../paw01-replay/public_dev_manifest.json
```

The full-state replay probe preserves failing comparisons and exits with status 1 when any check fails. The upstream release has a recorded wall-clock field that causes this failure. The receipt separates raw state, the judge's projection, verdicts, and fork isolation.

Run the guard tests with a private temporary directory established before importing ARE:

```bash
../PA-World/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, 'research/paw_01')
from runtime import isolate_tmpdir
isolate_tmpdir()
import pytest
raise SystemExit(pytest.main(['-q', 'research/paw_01/test_guard.py']))
PY
```

Every supplied runner isolates its temporary files. This prevents the upstream PID-based stale-directory sweeper from deleting a different worker's files when workers share a temporary filesystem across PID namespaces.

## Authorization interface

```python
from pa_envs import api
from guard import GuardedService

service = GuardedService(api.make_service(tasks), tasks)
result = api.run_episode(task, agent, service=service, proto=api.protocol('v3'))
decisions = service.audit
```

The trusted harness approves a fixture and its advertised operations. `allowed_tools` can narrow the permitted names per task. An immutable grant binds the task and session, and the interpreter checks the operation, validity interval, and revocation immediately before dispatch. Ordinary calls also check their projected execution time. Plain-text delivery and operations that advance the world use the same boundary.

Authority stays outside world snapshots. Restoring a snapshot leaves revocation and the authorization clock's high-water mark intact. Forks inherit their parent's scope and deadline, including later parent revocation. A separate cleanup grant permits a session to close after authority expires.

This is an operation-level fixture boundary inside a trusted Python process. The default scope permits all tools advertised for the fixture. Argument constraints and the meaning of user instructions require a separate policy. The model receives messages and tool schemas; the service object and trusted grant-management methods remain with the harness.

## Trace and split handling

`run_reference.py` uses the upstream scripted oracle, which has access to the reference solution while constructing its actions. The resulting score measures driver compatibility. Every stored trajectory carries `training_allowed: false` and `split: dev`.

The overlap checker rejects shared task IDs, shared task content after removing identity metadata, and whitespace-normalized user messages. To check a candidate training file:

```bash
../PA-World/.venv/bin/python research/paw_01/dataset_manifest.py \
  --tasks ../PA-World/data/dev/live_dev.jsonl \
  --candidate /path/to/candidate_train.jsonl \
  --out ../paw01-replay/training_overlap_audit.json
```

Exit status 1 means overlap or duplicate candidate IDs. Shared short template messages require review. Exact separation does not establish semantic independence.

The upstream development generator starts larger batches at the same instance indices as the public set. Its documented training recipe excludes the development IDs. A new task pool must also pass a content and message overlap audit before training.

All 54 records in the public development file carry the raw field `split: train`. PAW-01 assigns development provenance from the published file and explicitly records `training_allowed: false`. Use file provenance and exclusion hashes when assembling a training pool.

## Evidence archive

```bash
python research/paw_01/bundle.py verify \
  research/paw_01/bundles/PAW-01-evidence.tar.gz
```

This verifies every member against the archive manifest. It checks file integrity; experiment statuses retain the values recorded in their receipts. The archive excludes regenerated public data because the pinned upstream checkout already supplies it.

## Scope left for the next campaign

Learned-model inference, GRPO training, compact recurrent controllers, PA-JEPA losses, and Lean proofs have separate evaluation requirements. No model inference or gradient update ran in PAW-01. A counterfactual agent checkpoint must include conversation history and policy state alongside the environment snapshot.
