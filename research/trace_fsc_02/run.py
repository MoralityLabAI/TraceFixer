"""Generate or verify deterministic TRACE-FSC-02 receipts and public fixtures."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from candidates import CANDIDATES
from checker import audit_reference, canonical, evaluate, validate_countermodels
from references import FAMILIES, audit_references
from repair import repair

ROOT = Path(__file__).resolve().parent
FROZEN_REFERENCE = "06b22a4ec710eea0f4c3c532cfcc26728798e4db55c6ebc9216703c7601eecbb"


def source_hash(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def pretty(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def jsonlines(rows):
    return "".join(canonical(row) + "\n" for row in rows)


def build():
    if source_hash("references.py") != FROZEN_REFERENCE:
        raise AssertionError("Reference freeze changed; review and version it before evaluation.")
    audits = {key: audit_reference(family) for key, family in FAMILIES.items()}
    if any(a["status"] != "VALIDATED_FINITE_REFERENCE" for a in audits.values()):
        raise AssertionError("A frozen reference failed its controls")
    rows, repairs, dataset = [], [], []
    witness_count = 0
    candidate_hash = source_hash("candidates.py")
    for candidate in CANDIDATES:
        family = FAMILIES[candidate.family_id]
        receipt = evaluate(family, candidate, audit=audits[family.id])
        witness_count += validate_countermodels(family, candidate, json.loads(canonical(receipt)))
        rows.append(receipt)
        repaired = repair(family, candidate, receipt, audits[family.id])
        repairs.append(repaired)
        dataset.append({
            "id": candidate.id, "family": family.id, "split": family.split, "lineage": family.id,
            "provenance": "Separate reference author within shared task context; hand-authored public fixture.",
            "reference_sha256": FROZEN_REFERENCE, "candidate_source_sha256": candidate_hash,
            "prompt": {"task": family.description, "domain": family.scope,
                       "candidate": candidate.description, "clauses": list(candidate.clauses),
                       "source": "candidates.py", "source_id": candidate.id},
            "target": {"status": receipt["status"], "qualified_for_bounded_use": receipt["qualified_for_bounded_use"],
                       "obligations": {k: {"status": v["status"], "witness": v.get("witness")}
                                       for k, v in receipt["obligations"].items()}, "repair": repaired},
        })
    return finish(audits, rows, repairs, dataset, witness_count, candidate_hash)


def finish(audits, rows, repairs, dataset, witness_count, candidate_hash):
    unknowns = []
    for family in FAMILIES.values():
        candidate = next(c for c in CANDIDATES if c.id == family.id + "/full")
        unknown = evaluate(family, candidate, pair_budget=0, audit=audits[family.id])
        if unknown["status"] != "UNKNOWN" or unknown["qualified_for_bounded_use"]:
            raise AssertionError("Budget exhaustion was not preserved as UNKNOWN")
        unknowns.append(unknown)
        dataset.append({
            "id": candidate.id + "/zero_budget", "family": family.id, "split": family.split,
            "lineage": family.id, "provenance": "Intentional zero-budget unresolved probe.",
            "reference_sha256": FROZEN_REFERENCE, "candidate_source_sha256": candidate_hash,
            "prompt": {"task": family.description, "domain": family.scope,
                       "candidate": candidate.description, "clauses": list(candidate.clauses)},
            "target": {"status": "UNKNOWN", "qualified_for_bounded_use": False,
                       "repair": None, "reason": "Zero search budget; no negative semantic label."},
        })
    sorting = FAMILIES["sorting"]
    full_sort = next(c for c in CANDIDATES if c.id == "sorting/full")
    probes = []
    for name, obligations in (
        ("contradictory_reference", {**sorting.obligations, "false": lambda x, y: False}),
        ("missing_multiplicity", {"ordered": sorting.obligations["ordered"]}),
    ):
        mutated = replace(sorting, obligations=obligations)
        audit = audit_reference(mutated)
        receipt = evaluate(mutated, full_sort, audit=audit)
        if receipt["status"] != "INVALID_REFERENCE":
            raise AssertionError("Defective reference escaped its independent controls")
        probes.append({"probe": name, "audit": audit, "receipt": receipt})
    confusion = Counter()
    for candidate, row in zip(CANDIDATES, rows):
        prediction = set(FAMILIES[candidate.family_id].obligations) <= set(candidate.clauses)
        truth = row["status"] == "CERTIFIED_BOUNDED"
        confusion[("true" if prediction == truth else "false") + ("_positive" if prediction else "_negative")] += 1
    summary = make_summary(audits, rows, repairs, dataset, witness_count, confusion)
    files = {
        "receipts/reference_audit.json": pretty(audit_references()),
        "receipts/reference_controls.json": pretty(audits),
        "receipts/coverage.jsonl": jsonlines(rows), "receipts/repairs.jsonl": jsonlines(repairs),
        "receipts/unknown_probes.json": pretty(unknowns),
        "receipts/reference_probes.json": pretty(probes), "receipts/summary.json": pretty(summary),
        "dataset/split_manifest.json": pretty({
            "seed": None, "assignment": "fixed by family before evaluation",
            "families": {k: f.split for k, f in FAMILIES.items()},
            "reference_sha256": FROZEN_REFERENCE, "candidate_source_sha256": candidate_hash,
            "lineage_policy": "Every mutation and repair stays in its task family.",
            "public_fixture_notice": "Sources and labels are public. A model holdout needs newly authored sealed families.",
        }),
    }
    for split in ("train", "validation", "test"):
        files[f"dataset/{split}.jsonl"] = jsonlines([r for r in dataset if r["split"] == split])
    return files, summary


def make_summary(audits, rows, repairs, dataset, witness_count, confusion):
    return {
        "schema": "trace-fsc-02/1", "python": platform.python_version(),
        "source_hashes": {name: source_hash(name) for name in ("references.py", "candidates.py", "checker.py", "repair.py", "run.py")},
        "candidate_count": len(rows), "reference_families": len(FAMILIES),
        "status_counts": dict(sorted(Counter(r["status"] for r in rows).items())),
        "qualified_count": sum(r["qualified_for_bounded_use"] for r in rows),
        "coverage_pass_utility_fail": [r["candidate_id"] for r in rows if r["status"] == "CERTIFIED_BOUNDED" and not r["utility_controls_pass"]],
        "reference_pair_count": sum(a["pair_count"] for a in audits.values()),
        "candidate_pair_evaluations": sum(r["pairs_examined"] for r in rows),
        "validated_total_countermodels": witness_count,
        "repair_status_counts": dict(sorted(Counter(r["status"] for r in repairs).items())),
        "repair_checker_calls": sum(r["checker_calls"] for r in repairs),
        "repair_pair_evaluations": sum(r["candidate_pair_evaluations"] for r in repairs),
        "unknown_probes": len(FAMILIES), "invalid_reference_probes": 2,
        "syntactic_baseline": {
            "rule": "All reference obligation names occur in candidate clause names.",
            "prediction_target": "Realizable contract with full bounded coverage; utility is reported separately.",
            "confusion": dict(sorted(confusion.items())),
            "false_positive_numerator": confusion["false_positive"],
            "predicted_positive_denominator": confusion["true_positive"] + confusion["false_positive"],
            "false_positive_cases": [{"candidate_id": c.id, "status": r["status"]}
                                     for c, r in zip(CANDIDATES, rows)
                                     if set(FAMILIES[c.family_id].obligations) <= set(c.clauses)
                                     and r["status"] != "CERTIFIED_BOUNDED"],
        },
        "obligation_status_counts": dict(sorted(Counter(o["status"] for r in rows for o in r["obligations"].values()).items())),
        "per_family": {family: {"candidates": sum(r["family"] == family for r in rows),
                    "covered": sum(r["family"] == family and r["status"] == "CERTIFIED_BOUNDED" for r in rows),
                    "qualified": sum(r["family"] == family and r["qualified_for_bounded_use"] for r in rows),
                    "repaired": sum(r["family"] == family and r["status"] == "REPAIRED_BOUNDED" for r in repairs)}
                       for family in FAMILIES},
        "splits": {
            split: {"families": [f.id for f in FAMILIES.values() if f.split == split],
                    "candidate_count": sum(r["split"] == split for r in rows),
                    "dataset_rows": sum(r["split"] == split for r in dataset),
                    "statuses": dict(sorted(Counter(r["status"] for r in rows if r["split"] == split).items()))}
            for split in ("train", "validation", "test")
        },
        "scope": "Public hand-authored finite fixtures; no model evaluation, unseen holdout, or deployed-system qualification.",
        "test_proof_scores": "NOT_MEASURED: S3/S4 and H3/H4 require actual implementation test and proof results.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    files, summary = build()
    for relative, text in files.items():
        destination = args.output / relative
        if args.verify:
            if not destination.exists() or destination.read_text() != text:
                raise AssertionError("Artifact differs: " + relative)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text)
    print(pretty({"status": "VERIFIED" if args.verify else "GENERATED", "files": len(files), "summary": summary}))


if __name__ == "__main__":
    main()
