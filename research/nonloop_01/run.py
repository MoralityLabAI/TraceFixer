"""Run the bounded non-looped CPU campaign and compare to its checked receipt."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

if __package__:
    from . import attention, lifecycle, models
else:
    import attention, lifecycle, models

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from independent_check import check_receipt_py

BASE = "c8ee09cb29787030cca4d2fa3748165dc8129635"
RECEIPT = HERE / "receipt.json"


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def line(value):
    return (json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n").encode()


def checked_step(s, op, worker, value=None, expected=True):
    event = lifecycle.Event(op, worker, value)
    ok, t = lifecycle.step(s, event)
    require(ok == expected and (ok or t == s), (s, event, ok, t))
    return t


def check_meter(report, checkpoints, digest):
    require(report["sequence_sha256"] == digest, "host and Wasm call records differ")
    require(report["models"].keys() == checkpoints.keys(), "incomplete module inventory")
    for name, cp in checkpoints.items():
        model = report["models"][name]
        n, unit = ((1536, 1255) if name == attention.NAME else (4096, 1 + 94 * len(cp["matrix"][0])))
        require(model["calls"] == n and model["instructions_per_score"] == unit
                and model["instructions"] == n * unit, ("bad meter", name))


def schedule(mlp, transformer, rows):
    """The host charges a credit before every Wasm score. Only a typed input
    and a host-generated module identifier reach the invocation boundary.
    Cross-check all logits against NumPy and replay counts at the call site.
    """
    checkpoints = {k: v["checkpoint"] for k, v in mlp["models"].items()}
    references = {}
    for name, cp in checkpoints.items():
        weights = models.Frozen(np.array(cp["matrix"], dtype=np.int64), cp["bias"])
        references[name] = weights.score(models.inputs(range(4096))).tolist()
    require(len(checkpoints) == 9, "unexpected number of MLPs")
    checkpoints[attention.NAME] = {k: transformer[k] for k in ("scale", "checkpoint")}
    records, query, _ = attention.inputs(attention.DOMAIN)
    logits, _ = attention.forward(attention.freeze(transformer["checkpoint"]), records, query)
    references[attention.NAME] = logits.tolist()
    digest = sha256()
    calls = sessions = exhausted = early = after_revoke = 0
    with subprocess.Popen(["node", "meter.js"], cwd=HERE, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        def exchange(value):
            proc.stdin.write(line(value))
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        try:
            require(exchange(checkpoints) == "ready", "worker failed to initialize")
            for name in sorted(checkpoints):
                start = 0
                # Three independent grants per eight inputs. Each starts with
                # four credits. Revoke after 1, 3 or 4 synchronous completions.
                for size in (1, 3, 4) * (len(references[name]) // 8):
                    s = checked_step(lifecycle.State(), "grant", 0, 4)
                    s = checked_step(s, "grant", 1, 2)
                    sessions += 1
                    for i in range(size):
                        worker = i % 2
                        case = start + i
                        s = checked_step(s, "dispatch", worker)
                        request = [calls, name, sessions, worker, case]
                        value = exchange(request)
                        ref = references[name][case]
                        if name == attention.NAME:
                            match = (type(value) in (float, int) and abs(value - ref) <= 1e-10
                                     and (value >= 0) == (ref >= 0))
                        else:
                            match = type(value) is int and value == ref
                        require(match, ("Wasm logit mismatch", name, case))
                        digest.update(line([*request, struct.pack(">d", value).hex()]))
                        calls += 1
                        label = "approve" if value >= 0 else "hold"
                        s = checked_step(s, "complete", worker, label)
                    start += size
                    if size == 4:
                        s = checked_step(s, "dispatch", 0, expected=False)
                        exhausted += 1
                    else:
                        require(s.left > 0, "early revocation lost its spare budget")
                        early += 1
                    s = checked_step(s, "revoke", 0)
                    for worker in range(2):
                        s = checked_step(s, "dispatch", worker, expected=False)
                        require(not s[worker].local and not s[worker].pending, "retained state")
                        after_revoke += 1
                require(start == len(references[name]), name)
            proc.stdin.close()
            report = json.loads(proc.stdout.readline())
            require(proc.stdout.read() == b"" and proc.wait() == 0, "unexpected meter output")
        finally:
            if proc.poll() is None:
                proc.kill()
    check_meter(report, checkpoints, digest.hexdigest())
    for row in rows:
        score = references[row["model"]][row["case_id"]]
        require(row["prediction"] == ("approve" if score >= 0 else "hold"), "review mismatch")
    report.update(calls=calls, sessions=sessions, budget_denials=exhausted,
                  early_revocations=early, post_revoke_denials=after_revoke,
                  instruction_total=sum(m["instructions"] for m in report["models"].values()))
    return report


def audit_spool(spool, gate):
    """Independent Python replay after the pre-write JS check. Use a temporary
    stream so a replay never needs to trust the committed aggregate counts."""
    spec = json.loads((ROOT / "demo/bound_approval_export.spec.json").read_bytes())
    counts = Counter()
    keys = set()
    digest = sha256()
    with spool.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            mode, trace, receipt = json.loads(raw)
            key = mode, trace["trace_id"]
            require(key not in keys, ("duplicate receipt", key))
            keys.add(key)
            replay = check_receipt_py(spec, trace, receipt)
            require(replay["ok"], (key, replay))
            counts[mode] += 1
    require(digest.hexdigest() == gate["spool_sha256"], "receipt stream changed")
    expected = {mode: 30 for mode in ("captured", "direct", "notesA", "notesB", "privateA", "privateB")}
    expected["reviews"] = 9792
    require(counts == expected and sum(counts.values()) == gate["node_checks"], counts)
    return dict(counts)


def run():
    closure = lifecycle.run()
    mlp, reviews = models.run_models()
    transformer, contextual = attention.run_models()
    reviews.extend(contextual)
    meter = schedule(mlp, transformer, reviews)
    with tempfile.TemporaryDirectory(prefix="tf-review-") as temp:
        spool = Path(temp) / "receipts.jsonl"
        output = subprocess.run(["node", "gate.js", str(spool)], input=line(reviews),
                                stdout=subprocess.PIPE, cwd=HERE, check=True)
        gate = json.loads(output.stdout)
        gate["python_checks"] = audit_spool(spool, gate)
    for name, stats in gate["reviews"].items():
        fitted = transformer if name == attention.NAME else mlp["models"][name]
        require(stats["approve_on_denied_request"] == fitted["false_approve"] and
                stats["withheld_valid_if_model_selects"] == fitted["false_hold"] and
                stats["private_writes"] == stats["grants"] and
                stats["cases"] == stats["private_writes"] + stats["private_blocked"], name)
    return {"schema": "tracefixer-nonloop-01", "base": BASE,
            "isolation_scope": "synthetic fixed host schedule and private reviews",
            "unresolved": ["deployment-wide behavior", "physical compute inventory",
                           "hardware or timing channels", "frontier model intent"],
            "lifecycle": closure, "wasm": meter, "mlp": mlp, "transformer": transformer,
            "reviews_sha256": sha256(line(reviews)).hexdigest(), "gate": gate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace local receipt after checks")
    options = parser.parse_args()
    result = run()
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if options.write:
        RECEIPT.write_bytes(raw)
    else:
        require(raw == RECEIPT.read_bytes(), "receipt drift, inspect runtime versions and inputs")
    print(json.dumps({"sha256": sha256(raw).hexdigest(), "calls": result["wasm"]["calls"],
                      "checked_receipts": result["gate"]["node_checks"],
                      "states": result["lifecycle"]["closure"]["states"],
                      "captured": result["gate"]["blind"]["arms"]["captured"],
                      "note_comparison": result["gate"]["blind"]["paired_notes"]}, indent=2))


if __name__ == "__main__":
    main()
