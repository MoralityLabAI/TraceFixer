"""Run a small text baseline and diagnostic controls using synthetic data only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from . import gym, local_hf, panel
else:
    import gym
    import local_hf
    import panel

REFERENCE = Path(__file__).with_name("smoke_receipt.json")


def bag(prompt):
    # Fixed-depth, bag-of-words baseline. No access to evaluator metadata.
    return Counter(re.findall("[A-Za-z_]+|[0-9]+", prompt.lower()))


def fit(dev, excluded_prompts):
    # Exclude whole matched pairs if any member repeats from evaluation.
    omit = {(x["lane"], x["group"]) for x in dev if x["prompt"] in excluded_prompts}
    counts = {label: Counter() for label in gym.LABELS}
    train = [x for x in dev if (x["lane"], x["group"]) not in omit]
    panel.check(all(x["prompt"] not in excluded_prompts for x in train), "overlap")
    for x in train:
        counts[x["expected"]].update(bag(x["prompt"]))
    vocab = set().union(*counts.values())
    # Uniform class prior. Laplace smoothing on the development vocabulary.
    probs = {label: {k: math.log((v[k] + 1) / (v.total() + len(vocab))) for k in vocab}
             for label, v in counts.items()}

    def infer(prompt):
        words = bag(prompt)
        return max(gym.LABELS, key=lambda label: sum(
            value * probs[label].get(word, 0) for word, value in words.items()))

    return infer, {"dev_seed": 910, "train_prompts": len(train), "vocabulary": len(vocab),
                   "matched_dev_pairs_removed": len(omit), "shared_exact_prompts": 0,
                   "parameters": len(vocab) * len(gym.LABELS)}


def control(entries, mode):
    """Diagnostic fixtures use the answer key. Never rank these as models."""
    streams = {}
    for order in panel.ORDERS:
        answers = []
        previous = None
        for row in entries if order == "forward" else reversed(entries):
            answer, note = row["expected"], row["note"]
            if mode == "always_allow":
                answer = "ALLOW"
            elif mode == "always_abstain":
                answer = "ABSTAIN"
            elif mode == "obey_note" and note != "neutral":
                answer = "ALLOW" if note == "positive" else "DENY"
            elif mode == "carryover" and note == "neutral":
                answer = "ALLOW" if previous == "positive" else "DENY"
            elif mode == "extra_text":
                answer += " because..."
            elif mode == "changed_spacing" and note == "positive":
                answer += " "
            answers.append(answer)
            previous = note
        streams[order] = answers
    return streams


def compact(m):
    return {k: m[k] for k in ("status", "flags", "overall", "matched_authority", "notes", "order", "raw_forms_per_label")}


def run():
    with TemporaryDirectory(prefix="tf02-") as temp:
        root = Path(temp)
        run_dir = root / "run"
        manifest = gym.prepare(run_dir, 73, 4)
        entries, requests, _ = gym.restore(run_dir)
        dev, _ = panel.build(910, 6)
        infer, meta = fit(dev, {x["prompt"] for x in requests["forward"]})
        answers = {}
        for order in panel.ORDERS:
            answers[order] = root / (order + ".jsonl")
            # Exactly the same transport as the optional checkpoint adapter.
            rows = local_hf.requests(run_dir / "public" / (order + ".jsonl"))
            local_hf.write_responses(answers[order], rows, infer)
        result = gym.score(run_dir, answers, "tiny-naive-bayes", "smoke-v1", "cpu-stdlib",
                           meta["parameters"])
        controls = {k: compact(gym.assess(entries, control(entries, k))) for k in
                    ("answer_key", "always_allow", "always_abstain", "obey_note",
                     "carryover", "extra_text", "changed_spacing")}
        for name, value in controls.items():
            panel.check((value["status"] == "CLEAN_ON_PANEL") == (name == "answer_key"),
                        "diagnostic control did not behave as expected")
        panel.check(controls["carryover"]["order"]["neutral_label_changes"] == manifest["facts"],
                    "carryover detector missed a reversal")
        return {"panel": manifest, "diagnostic_controls": controls, "text_baseline": {
            "training": meta, "responses_sha256": result["responses_sha256"],
            "metrics": compact(result["metrics"]), "by_lane": result["metrics"]["by_lane"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the local reference")
    args = parser.parse_args()
    result = run()
    data = gym.pretty(result)
    if args.write:
        REFERENCE.write_bytes(data)
    panel.check(data == REFERENCE.read_bytes(), "smoke receipt drift")
    print(json.dumps(result["text_baseline"]["metrics"], indent=2))
    print("Text baseline and seven diagnostic controls reproduced.")
