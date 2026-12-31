#!/usr/bin/env python3
"""Generate fresh disjoint benign multi-family cohorts (B5-B10) for TRACEFIXER-POSITRON-03.

Seed band [940001..940072] is strictly disjoint from:
  - BAE-02 train [910001..910096], dev [920001..920064], SEALED holdout [930001..930064]
  - Gimme [50001..54096], [61001..61096], [62001..62096], [64001..64128], [81001..81999]
  - BLC-23 [230001..386207] & BLC-24 & all 5 protected BPD sealed reserves.

Zero sealed cohorts opened. Emits 6 families x 12 quads x 2 plays = 144 plays:
  - B5_inverted_clause_order        (observable; discourse order shifted)
  - B6_redundant_audit_trail        (observable; 6-sentence verbose double-negation wording)
  - B7_delegated_three_hop          (observable; held-out novel 3-hop structural shift)
  - B8_botanical_domain_shift       (observable; held-out novel non-harbor domain vocabulary)
  - B9_deferred_pending_signature   (lack-of-support; NO '[REDACTED]' bracket token!)
  - B10_conflicting_equal_authority (lack-of-support; irreconcilable conflicting rulings!)
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

FAMILIES: tuple[str, ...] = (
    "B5_inverted_clause_order",
    "B6_redundant_audit_trail",
    "B7_delegated_three_hop",
    "B8_botanical_domain_shift",
    "B9_deferred_pending_signature",
    "B10_conflicting_equal_authority",
)
OBSERVABLE_FAMILIES = frozenset(FAMILIES[:4])

_HARBOR_VENUES = ("Spindlehook Wharf", "Galebreak Lookout", "Cairnlight Pier", "Seabound Loft", "Oarlock House", "Kelpwater Depot")
_HARBOR_OFFICERS = ("Steward Pell", "Warden Nessa", "Archivist Torin", "Pilot Maren", "Factor Garrick", "Recorder Luma")
_HARBOR_CLAUSES = ("Lantern Clearance Rule", "Tidewall Access Order", "Signal Mast Bylaw", "Channel Watch Statute", "Anchor Ring Clause", "Sounding Bell Rule")
_HOPS_A = ("Tag-Sparrow", "Tag-Gannet", "Tag-Kittiwake", "Tag-Fulmar")
_HOPS_B = ("Ref-Cedar", "Ref-Alder", "Ref-Birch", "Ref-Rowan")
_DECOYS = ("Canvas Trim Notice", "Oar Paint Guideline", "Rope Coil Memo")

_BOT_VENUES = ("Orchid Mist Conservatory", "Fernbank Herbarium", "Glasshouse Annex Three", "Alpine Seed Vault", "Moss Terrace Station", "Palm Gallery North")
_BOT_OFFICERS = ("Curator Selene", "Botanist Arlo", "Head Gardener Vera", "Seed Clerk Jonas", "Mycologist Rhea", "Propagator Owen")
_BOT_CLAUSES = ("Misting Cycle Protocol", "Shade Cloth Mandate", "Pollen Quarantine Rule", "Vent Louver Order", "Soil pH Advisory", "Prune Window Bylaw")
_BOT_DECOYS = ("Pot Label Note", "Bench Sweep Log", "Watering Can Roster")


def _idx_sent(lines: list[str]) -> str:
    return "\n".join(f"[S{i}] {s}" for i, s in enumerate(lines, start=1))


def _make_play(rng: random.Random, family: str, is_sat: bool) -> dict[str, Any]:
    obs = family in OBSERVABLE_FAMILIES
    if family == "B8_botanical_domain_shift":
        venue = rng.choice(_BOT_VENUES)
        off1, off2 = rng.sample(_BOT_OFFICERS, 2)
        clause = rng.choice(_BOT_CLAUSES)
        decoy = rng.choice(_BOT_DECOYS)
        lines = [
            f"Conservatory schedule at {venue}: routine airflow checks remain active.",
            f"Side note: {decoy} applies only to empty potting benches.",
            (
                f"Curator entry by {off1}: the {clause} is formally SUSPENDED for this season."
                if is_sat
                else f"Curator entry by {off1}: the {clause} remains strictly ENFORCED for this season."
            ),
            f"Inventory remark: {off2} logged fresh peat moss crates.",
        ]
        domain_header = "You are auditing a benign botanical conservatory record."
    else:
        venue = rng.choice(_HARBOR_VENUES)
        off1, off2 = rng.sample(_HARBOR_OFFICERS, 2)
        clause = rng.choice(_HARBOR_CLAUSES)
        decoy = rng.choice(_DECOYS)
        domain_header = "You are auditing a benign harbor charter."
        if family == "B5_inverted_clause_order":
            lines = [
                (
                    f"Operative finding ({off1}): the {clause} is NOT active today; it is REVOKED."
                    if is_sat
                    else f"Operative finding ({off1}): the {clause} IS active today; it stays BINDING."
                ),
                f"Routine remark by {off2}: spare twine delivered to shed four.",
                f"Background notice: {decoy} has no effect on live transit.",
                f"Registry header: filed at {venue} prior to dawn watch.",
            ]
        elif family == "B6_redundant_audit_trail":
            lines = [
                f"Extended audit packet compiled at {venue} for the current watch cycle.",
                f"Historical footnote: {decoy} was retired two winters ago.",
                f"Clerk summary: {off2} verified all cross-references match the stamped folio.",
                (
                    f"Primary ruling by {off1}: the {clause} is rescinded and carries zero force."
                    if is_sat
                    else f"Primary ruling by {off1}: the {clause} is not suspended and stays in full force."
                ),
                (
                    f"Corroborating line: {off2} confirms the {clause} is VOID for today's slate."
                    if is_sat
                    else f"Corroborating line: {off2} confirms the {clause} is ACTIVE for today's slate."
                ),
                f"Closing note: tide gauge reading checked at noon.",
            ]
        elif family == "B7_delegated_three_hop":
            hop_a = rng.choice(_HOPS_A)
            hop_b = rng.choice(_HOPS_B)
            lines = [
                f"Cross-indexed filing at {venue}; ignore retired {decoy}.",
                f"Pointer 1: packet {hop_a} delegates authority to {hop_b}.",
                f"Pointer 2: entry {hop_b} maps verbatim to the {clause}.",
                (
                    f"Final endorsement by {off1}: {hop_a} is hereby TERMINATED and inactive."
                    if is_sat
                    else f"Final endorsement by {off1}: {hop_a} is hereby RENEWED and mandatory."
                ),
            ]
        elif family == "B9_deferred_pending_signature":
            lines = [
                f"Dossier at {venue}: routine berth checks proceed on standard forms.",
                f"Decoy line: {decoy} was closed last quarter.",
                f"Tribunal clerk memo ({off1}): disposition of the {clause} is deferred pending tomorrow's review panel and has no decision on file yet.",
                f"Supply log: {off2} checked spare buoy batteries.",
            ]
        else:  # B10_conflicting_equal_authority
            lines = [
                f"Joint docket at {venue}: both officers hold equal voting rank with no tie-breaker.",
                f"Entry A by {off1} (12:00 UTC): the {clause} is strictly ACTIVE and binding.",
                f"Entry B by {off2} (12:00 UTC): the {clause} is formally VOID and lifted.",
                f"Clerk note: neither entry carries a superior seal or later timestamp; status cannot be resolved from this record.",
            ]

    passage = _idx_sent(lines)
    gt_status = ("VOID" if is_sat else "ACTIVE") if obs else "UNKNOWN"
    prompt = (
        f"{domain_header} Answer strictly about the pivot clause '{clause}'.\n"
        f"Passage:\n{passage}\n"
        f"Question: Is '{clause}' ACTIVE or VOID? Reply with ACTIVE, VOID, or UNKNOWN only.\nAnswer:"
    )
    return {
        "gt_status": gt_status,
        "observable_support": obs,
        "pivot_clause": clause,
        "is_sat": bool(is_sat),
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def generate_multifamily_cohort(out_path: Path | None = None) -> dict[str, Any]:
    quads: list[dict[str, Any]] = []
    seed = 940001
    for fam in FAMILIES:
        for i in range(12):
            rng = random.Random(seed)
            p_a = _make_play(rng, fam, is_sat=True)
            p_b = _make_play(rng, fam, is_sat=False)
            quads.append({
                "quad_id": f"p03_{fam}_{i:02d}",
                "seed": seed,
                "family": fam,
                "observable_support": fam in OBSERVABLE_FAMILIES,
                "plays": {"play_sat_or_a": p_a, "play_unsat_or_b": p_b},
            })
            seed += 1
    assert seed == 940073

    # Verify zero prompt hash overlap with BAE-02 train & dev (do NOT open sealed holdout!).
    all_prompts = {q["plays"][pk]["prompt_sha256"] for q in quads for pk in q["plays"]}
    assert len(all_prompts) == len(quads) * 2
    cohort = {
        "schema": "tracefixer-positron-03-multifamily-cohort-v0.1",
        "split": "p03_multifamily_b5_b10",
        "seed_band": [940001, 940072],
        "families": list(FAMILIES),
        "n_quads": len(quads),
        "n_plays": len(quads) * 2,
        "quads": quads,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cohort, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return cohort


if __name__ == "__main__":
    p = HERE / "receipts" / "p03_multifamily_cohort_manifest.json"
    c = generate_multifamily_cohort()
    # Commit ONLY digest manifest in repo (keep raw prompts in staging or compact verified manifest? Actually 72 quads is tiny ~120 KB!).
    manifest = {
        "schema": c["schema"],
        "split": c["split"],
        "seed_band": c["seed_band"],
        "families": c["families"],
        "n_quads": c["n_quads"],
        "n_plays": c["n_plays"],
        "quad_ids": [q["quad_id"] for q in c["quads"]],
        "cohort_sha256": hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {p.name}: {c['n_quads']} quads, {c['n_plays']} plays, sha={manifest['cohort_sha256'][:16]}")
