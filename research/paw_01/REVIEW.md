# PAW-01 independent source review

Review completed on 2026-12-16 by a separate agent from the implementer. The parent also ran the guard suite against the installed PA-World runtime.

## Guard findings resolved

The initial numeric validator could raise `OverflowError` on an integer too large for `math.isfinite`, such as `10**400`. It now rejects that clock as `invalid_time`.

After restoring an earlier world snapshot, the first implementation added a call's cost to the authorization clock's historical high-water mark. That could reject a valid call. The current check uses `max(high_watermark, live.now + cost)`. An independent reproduction retained a watermark of +90 seconds, restored the world to time zero, and accepted a call executing at +60 under an expiry at +120.

The reviewer inspected the immutable grants, exposed session mapping, audit copies, serialized dispatch, and fork lineage. No remaining material blocker was found within the documented trusted-harness scope. This review does not constitute a process sandbox or a proof of natural-language authorization.

## Scope that affects interpretation

The harness authorizes named simulator operations. The model receives conversation messages and tool schemas. Argument constraints and the meaning of user instructions remain with a separate policy or the upstream judge.

`live_say` has its own service grant. Restricting the `send_message_to_user` tool alone leaves this text-delivery route available. Full revocation blocks both routes, as covered by the real-service test.

An authorized `live_poll` or `verify` can advance the scripted world inside that operation. The guard checks entry into those operations. Revocation and high-water marks remain outside world snapshots, while cleanup has a dedicated narrow grant.

## Runtime diagnosis reviewed

At import, `pa_envs/adapters/are.py::_sweep_stale_roots()` scans the temporary directory for `pa_world_are_<pid>_*`, checks each PID using `os.kill(pid, 0)`, and deletes the associated directory after `ProcessLookupError`.

Independent workers in this workspace share temporary files across separate PID namespaces. The source behavior and observed `FileNotFoundError` failures support the diagnosis recorded in `receipts/runtime_diagnosis.json`. Each command group now receives a unique temporary directory before importing ARE. Upstream tracked source remains unchanged.

## Recorded evidence

`receipts/guard_tests.json` and `guard_tests.xml` contain the parent's 42-test execution. The initial suite failures remain under `receipts/upstream/`; interrupted reference results remain under `receipts/initial_shared_tmp/`. Corrected execution receipts are under `receipts/qualified/`.
