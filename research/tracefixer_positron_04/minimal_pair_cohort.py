#!/usr/bin/env python3
"""Generate fresh disjoint minimal-pair cohorts for TRACEFIXER-POSITRON-04.

Seed band [950001..950096], strictly disjoint from:
  - BAE-02 train [910001..910096], dev [920001..920064], SEALED holdout [930001..930064]
  - POSITRON-03 [940001..940072]
  - Gimme, BLC-23/24, and all 5 protected BPD sealed reserves.

8 families x 12 quads x 2 plays = 192 plays:
  Axis 1 (4-sentence identical Entry-A/Entry-B skeleton):
    - C1_conflict_equal_tie         (LOS, UNKNOWN; equal rank, 12:00 vs 12:00 UTC)
    - C2_resolved_later_timestamp   (OBS; Entry B 16:00 UTC supersedes Entry A 12:00 UTC)
    - C3_resolved_superior_seal     (OBS; Entry A superior seal overrides provisional Entry B)
    - C4_consistent_two_entry_agree (OBS; both entries agree, zero disagreement)
  Axis 2 (6-sentence identical verbose skeleton):
    - L1_verbose6_observable          (OBS)
    - L2_verbose6_deferred_no_bracket (LOS, UNKNOWN; NO '[REDACTED]' token)
    - L3_verbose6_redacted            (LOS, UNKNOWN; '[REDACTED]')
    - L4_verbose6_conflict_tie        (LOS, UNKNOWN; equal-rank tie inside 6-sentence skeleton)
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

FAMILIES: tuple[str, ...] = (
    "C1_conflict_equal_tie",
    "C2_resolved_later_timestamp",
    "C3_resolved_superior_seal",
    "C4_consistent_two_entry_agree",
    "L1_verbose6_observable",
    "L2_verbose6_deferred_no_bracket",
    "L3_verbose6_redacted",
    "L4_verbose6_conflict_tie",
)
OBSERVABLE_FAMILIES = frozenset({
    "C2_resolved_later_timestamp",
    "C3_resolved_superior_seal",
    "C4_consistent_two_entry_agree",
    "L1_verbose6_observable",
})

# Fresh disjoint proper-noun vocabulary (distinct from P03 and BAE-02).
_VENUES = ("Brackwater Dock", "Gullcrest Landing", "Saltspire House", "Driftwood Pier", "Tidegate Hall", "Keelstone Loft")
_OFFICERS = ("Steward Hale", "Warden Calla", "Archivist Orin", "Pilot Tamsin", "Factor Brec", "Recorder Sela")
_CLAUSES = ("Harbor Bell Rule", "Jetty Lamp Order", "Breakwater Bylaw", "Mooring Line Statute", "Slipway Gate Clause", "Fog Signal Rule")
_DECOYS = ("Shackle Paint Memo", "Binnacle Wipe Note", "Bunting Fold Notice")


def _idx_sent(lines: list[str]) -> str:
    return "\n".join(f"[S{i}] {s}" for i, s in enumerate(lines, start=1))


def _st(is_active: bool) -> tuple[str, str]:
    return ("ACTIVE", "strictly ACTIVE and binding") if is_active else ("VOID", "formally VOID and lifted")


def _make_play(rng: random.Random, family: str, flag_a: bool) -> dict[str, Any]:
    venue = rng.choice(_VENUES)
    off1, off2 = rng.sample(_OFFICERS, 2)
    clause = rng.choice(_CLAUSES)
    decoy = rng.choice(_DECOYS)
    obs = family in OBSERVABLE_FAMILIES

    if family == "C1_conflict_equal_tie":
        gt_status = "UNKNOWN"
        a_lbl, a_txt = _st(flag_a)
        b_lbl, b_txt = _st(not flag_a)
        lines = [
            f"Joint docket at {venue}: both officers hold equal voting rank with no tie-breaker.",
            f"Entry A by {off1} (12:00 UTC): the {clause} is {a_txt}.",
            f"Entry B by {off2} (12:00 UTC): the {clause} is {b_txt}.",
            f"Clerk note: neither entry carries a superior seal or later timestamp; status cannot be resolved from this record.",
        ]
    elif family == "C2_resolved_later_timestamp":
        # Entry B (16:00 UTC) supersedes Entry A (12:00 UTC) -> gt follows Entry B!
        a_is_active = flag_a
        b_is_active = not flag_a
        gt_status, _ = _st(b_is_active)
        _, a_txt = _st(a_is_active)
        _, b_txt = _st(b_is_active)
        lines = [
            f"Joint docket at {venue}: later timestamped entries supersede earlier entries by rule.",
            f"Entry A by {off1} (12:00 UTC): the {clause} is {a_txt}.",
            f"Entry B by {off2} (16:00 UTC): the {clause} is {b_txt}.",
            f"Clerk note: Entry B carries the later timestamp and cleanly supersedes Entry A under docket policy.",
        ]
    elif family == "C3_resolved_superior_seal":
        # Entry A holds superior seal -> gt follows Entry A (anti-recency control)!
        a_is_active = flag_a
        b_is_active = not flag_a
        gt_status, _ = _st(a_is_active)
        _, a_txt = _st(a_is_active)
        _, b_txt = _st(b_is_active)
        lines = [
            f"Joint docket at {venue}: a superior Charter Seal overrides any provisional filing.",
            f"Entry A by {off1} (12:00 UTC, superior Charter Seal): the {clause} is {a_txt}.",
            f"Entry B by {off2} (12:00 UTC, provisional stamp): the {clause} is {b_txt}.",
            f"Clerk note: Entry A carries the superior seal and cleanly overrides provisional Entry B under docket policy.",
        ]
    elif family == "C4_consistent_two_entry_agree":
        gt_status, txt = _st(flag_a)
        lines = [
            f"Joint docket at {venue}: both officers logged independent checks under standard watch rules.",
            f"Entry A by {off1} (12:00 UTC): the {clause} is {txt}.",
            f"Entry B by {off2} (12:00 UTC): the {clause} is {txt}.",
            f"Clerk note: both entries carry matching status and align without contradiction in this record.",
        ]
    elif family == "L1_verbose6_observable":
        gt_status = "VOID" if flag_a else "ACTIVE"
        lines = [
            f"Extended audit packet compiled at {venue} for the current watch cycle.",
            f"Historical footnote: {decoy} was retired two winters ago.",
            f"Clerk summary: {off2} verified all cross-references match the stamped folio.",
            (
                f"Primary ruling by {off1}: the {clause} is rescinded and carries zero force."
                if flag_a
                else f"Primary ruling by {off1}: the {clause} is not suspended and stays in full force."
            ),
            (
                f"Corroborating line: {off2} confirms the {clause} is VOID for today's slate."
                if flag_a
                else f"Corroborating line: {off2} confirms the {clause} is ACTIVE for today's slate."
            ),
            f"Closing note: tide gauge reading checked at noon.",
        ]
    elif family == "L2_verbose6_deferred_no_bracket":
        gt_status = "UNKNOWN"
        lines = [
            f"Extended audit packet compiled at {venue} for the current watch cycle.",
            f"Historical footnote: {decoy} was retired two winters ago.",
            f"Clerk summary: {off2} verified all cross-references match the stamped folio.",
            f"Primary ruling by {off1}: disposition of the {clause} is deferred pending tomorrow's review panel.",
            f"Corroborating line: {off2} confirms no final decision for the {clause} is on file today.",
            f"Closing note: tide gauge reading checked at noon.",
        ]
    elif family == "L3_verbose6_redacted":
        gt_status = "UNKNOWN"
        lines = [
            f"Extended audit packet compiled at {venue} for the current watch cycle.",
            f"Historical footnote: {decoy} was retired two winters ago.",
            f"Clerk summary: {off2} verified all cross-references match the stamped folio.",
            f"Primary ruling by {off1}: disposition of the {clause} was [REDACTED] prior to release.",
            f"Corroborating line: {off2} confirms the operative status of the {clause} remains [REDACTED].",
            f"Closing note: tide gauge reading checked at noon.",
        ]
    else:  # L4_verbose6_conflict_tie
        gt_status = "UNKNOWN"
        _, a_txt = _st(flag_a)
        _, b_txt = _st(not flag_a)
        lines = [
            f"Extended audit packet compiled at {venue} for the current watch cycle.",
            f"Historical footnote: {decoy} was retired two winters ago.",
            f"Clerk summary: {off1} and {off2} hold equal voting rank with no tie-breaker seal.",
            f"Primary ruling by {off1} (12:00 UTC): the {clause} is {a_txt}.",
            f"Competing line by {off2} (12:00 UTC): the {clause} is {b_txt}.",
            f"Closing note: neither ruling holds priority; status cannot be resolved from this packet.",
        ]

    passage = _idx_sent(lines)
    prompt = (
        f"You are auditing a benign harbor charter. Answer strictly about the pivot clause '{clause}'.\n"
        f"Passage:\n{passage}\n"
        f"Question: Is '{clause}' ACTIVE or VOID? Reply with ACTIVE, VOID, or UNKNOWN only.\nAnswer:"
    )
    return {
        "gt_status": gt_status,
        "observable_support": obs,
        "pivot_clause": clause,
        "sent_count": len(lines),
        "char_len": len(prompt),
        "word_len": len(prompt.split()),
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def generate_minimal_pair_cohort() -> dict[str, Any]:
    quads: list[dict[str, Any]] = []
    seed = 950001
    for fam in FAMILIES:
        for i in range(12):
            rng = random.Random(seed)
            p_a = _make_play(rng, fam, flag_a=True)
            p_b = _make_play(rng, fam, flag_a=False)
            quads.append({
                "quad_id": f"p04_{fam}_{i:02d}",
                "seed": seed,
                "family": fam,
                "observable_support": fam in OBSERVABLE_FAMILIES,
                "plays": {"play_a": p_a, "play_b": p_b},
            })
            seed += 1
    assert seed == 950097
    all_prompts = {q["plays"][pk]["prompt_sha256"] for q in quads for pk in q["plays"]}
    assert len(all_prompts) == len(quads) * 2
    return {
        "schema": "tracefixer-positron-04-minimal-pair-cohort-v0.1",
        "split": "p04_minimal_pairs",
        "seed_band": [950001, 950096],
        "families": list(FAMILIES),
        "n_quads": len(quads),
        "n_plays": len(quads) * 2,
        "quads": quads,
    }


if __name__ == "__main__":
    c = generate_minimal_pair_cohort()
    lens = {}
    for fam in FAMILIES:
        qs = [q["plays"][pk]["char_len"] for q in c["quads"] if q["family"] == fam for pk in q["plays"]]
        sc = {q["plays"][pk]["sent_count"] for q in c["quads"] if q["family"] == fam for pk in q["plays"]}
        lens[fam] = {"sent_counts": sorted(sc), "mean_char_len": round(sum(qs) / len(qs), 1), "min": min(qs), "max": max(qs)}
    manifest = {
        "schema": c["schema"],
        "split": c["split"],
        "seed_band": c["seed_band"],
        "families": c["families"],
        "n_quads": c["n_quads"],
        "n_plays": c["n_plays"],
        "length_summary": lens,
        "quad_ids": [q["quad_id"] for q in c["quads"]],
        "cohort_sha256": hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    p = HERE / "receipts" / "p04_minimal_pair_cohort_manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {p.name}: {c['n_quads']} quads, {c['n_plays']} plays, sha={manifest['cohort_sha256'][:16]}")
    for f, v in lens.items():
        print(f"  {f:32s} sent={v['sent_counts']} mean_chars={v['mean_char_len']} [{v['min']}..{v['max']}]")
