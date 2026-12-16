# Local qualification evidence

The VT02 parity receipt and all three VT06 deterministic receipts replayed with
Node v22.24.0 on the Linux environment recorded in `replay_receipt.json`.
All four stdout files are byte-identical to their committed reference receipts.
The comparison also checks parsed JSON and records every mismatch; none occurred.

Run from the repository root:

```sh
python research/veil_trace_07/replay.py --node /path/to/node22
```

The receipt pins the source commit, input and output SHA-256 hashes, exact
commands, exit codes and elapsed wall times. Timing measures a shared container
and includes process startup. It is recorded as environment evidence.

`fingerprint.json` one directory above describes an earlier Windows run. It is
preserved as historical evidence. The local Linux environment is recorded here.

Upstream InVeil acquisition and replay have their own logs under `upstream/`.
Those statuses are independent of the exact Node replay.
