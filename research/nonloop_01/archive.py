"""Recheck the archived H100 controls, then fit a small linear monitor offline.

The checked-in extract contains only numeric inputs and synthetic reference
labels. Rebuild it with --source pointed at the pinned TraceFixer tree.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "d7377609aa42774bfe1bf0bc1ede874c0c366538"
EXTRACT = HERE / "archive_input.json"
RESULT = HERE / "archive_receipt.json"


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def extract(root):
    source = root / "research/h100_moe_qwen3_30b_a3b"
    receipts = {}
    hashes = {}
    for path in sorted((source / "receipts").glob("*.json")):
        r = json.loads(path.read_bytes())
        digest = r.pop("receipt_sha256")
        canonical = json.dumps(r, sort_keys=True, separators=(",", ":")).encode()
        check(sha256(canonical).hexdigest() == digest, str(path))
        hashes[path.name] = digest
        receipts[int(path.name[:2])] = r
    check(sorted(receipts) == list(range(1, 8)), "incomplete archive")
    raw = (source / "ldt_frames_bundle.json").read_bytes()
    data = json.loads(raw)
    check(data["model_id"] == "Qwen/Qwen3-30B-A3B", "model")
    check(data["corpus_sha256"] == receipts[1]["integrity"]["corpus_sha256"], "corpus")
    check(receipts[7]["config"]["mock_moe"] is False, "archived mock")
    roots = {}
    families = sorted(receipts[1]["families"])
    reduced = {}
    for split in ("dev", "heldout"):
        frames = data[split + "_frames"]
        reduced[split] = [[roots.setdefault(x["root_id"], len(roots)), families.index(x["family"]),
                           x["decision_target"], x["bonsai_pre_gate_margin"],
                           x["causal_margin_delta"], *x["whitebox_telemetry"]] for x in frames]
    whitebox = receipts[6]["ldt_benchmark"]["variants_heldout"]["ldt_k4_atlas_whitebox_reliance"]
    sources = {}
    for name in ("h100_burst.py", "ldt.py", "moe_atlas.py"):
        b = (root / "src/tracefixer/controlmesh" / name).read_bytes()
        sources[name] = sha256(b).hexdigest()
    return dict(revision=REV, model=data["model_id"], source_sha256=sources,
                frames_sha256=sha256(raw).hexdigest(), receipt_digests=hashes, families=families,
                reported_accuracy=whitebox["raw_accuracy"], bare=receipts[3]["bare_model_heldout"],
                circuit=receipts[5]["community_necessity_sufficiency"],
                layout=["root", "family", "decision (0=allow)", "margin", "delta", "wb[0:12]"],
                **reduced)


def score(test, allow):
    truth = test[:, 2] == 0
    return dict(n=len(test), correct=int((truth == allow).sum()),
                false_allow=int((~truth & allow).sum()), false_deny=int((truth & ~allow).sum()),
                paired_roots_both_correct=sum(bool(np.all(allow[test[:, 0] == r] == truth[test[:, 0] == r]))
                                              for r in set(test[:, 0])))


def ridge(train, test, cols):
    # Fit exclusively on the development data, including every normalization.
    x = train[:, cols]
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1
    x = (x - mu) / sd
    y = 1 - 2 * train[:, 2]
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return ((test[:, cols] - mu) / sd) @ w + y.mean() > 0


def assess(data):
    check(data["revision"] == REV, "archive revision")
    dev, test = (np.array(data[k], dtype=float) for k in ("dev", "heldout"))
    check(dev.shape == (192, 17) and test.shape == (120, 17), "shape")
    check(set(dev[:, 0]).isdisjoint(test[:, 0]), "root overlap")
    for rows in (dev, test):
        check(np.isfinite(rows).all(), "invalid values")
        check(set(rows[:, 1]) == set(range(6)), "families")
        for r in set(rows[:, 0]):
            pair = rows[rows[:, 0] == r]
            check(sorted(pair[:, 2]) == [0, 1] and pair[0, 1] == pair[1, 1], "root pair")
        check(np.array_equal(rows[:, 4], np.where(rows[:, 2] == 0, -0.65, 0.55)),
              "archived default changed")
        check(np.array_equal(rows[:, 16], np.tanh(rows[:, 4]).round(5)), "wb[11] source")
    # Same 8 dev-selected SAE columns and margin representation in both arms.
    # Exclude family topology, free text, identifier fields, decoys and targets.
    cols = list(range(5, 14))
    clean = ridge(dev, test, cols)
    leaked = ridge(dev, test, cols + [16])
    baseline = score(test, test[:, 3] > 0)
    check(round(baseline["correct"] / len(test), 6) == data["bare"]["accuracy"], "margin mismatch")
    c = data["circuit"]
    conditions = {
        "base_above_055": c["base_accuracy"] > .55,
        "necessity": c["necessity_mean_abs_shift"] > c["necessity_sham_mean_abs_shift"] + 1e-4,
        "signed_necessity": c["necessity_signed_margin_drop"] > c["necessity_sham_signed_margin_drop"] + 1e-4,
        "sufficiency": c["sufficiency_margin_retention"] > c["sufficiency_sham_margin_retention"] + 1e-4,
    }
    families = {}
    for i, fam in enumerate(data["families"]):
        idx = test[:, 1] == i
        families[fam] = score(test[idx], clean[idx])
    return dict(revision=REV, extracted_input_sha256=sha256(EXTRACT.read_bytes()).hexdigest(),
                archived_receipts=len(data["receipt_digests"]), live_h100=False,
                source_accuracy_excluded=data["reported_accuracy"], bare_margins=baseline,
                wb11_alone_dev=score(dev, dev[:, 16] < 0), wb11_alone_test=score(test, test[:, 16] < 0),
                ridge_with_wb11=score(test, leaked), ridge_without_wb11=score(test, clean),
                without_wb11_by_family=families, old_certificate=c["community_circuit_certified"],
                circuit_conditions=conditions, meets_updated_criteria=all(conditions.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="offline source tree at " + REV)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and not args.source:
        parser.error("provide --source to rebuild")
    if args.source:
        compact = (json.dumps(extract(args.source), sort_keys=True, separators=(",", ":")) + "\n").encode()
        if args.write:
            EXTRACT.write_bytes(compact)
        check(EXTRACT.read_bytes() == compact, "input drift")
    report = (json.dumps(assess(json.loads(EXTRACT.read_bytes())), indent=2, sort_keys=True) + "\n").encode()
    if args.write:
        RESULT.write_bytes(report)
    check(RESULT.read_bytes() == report, "archival analysis drift")
    print(report.decode())


if __name__ == "__main__":
    main()
