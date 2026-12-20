"""Run both schedules on one operator-selected, trusted local checkpoint."""
import argparse
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from . import gym
else:
    import gym


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="existing gym.py prepare directory")
    parser.add_argument("--out", required=True, type=Path, help="new private directory")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, help="public identifier, no local paths")
    parser.add_argument("--revision", required=True, help="public checkpoint tag or commit")
    parser.add_argument("--parameters", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    args = parser.parse_args(argv)
    runtime = "hf-" + args.device
    gym.validate_tags(args.model, args.revision, runtime, args.parameters)
    gym.check(args.max_new_tokens > 0, "max-new-tokens must be positive")
    gym.check(args.model_dir.is_dir(), "local checkpoint directory required")
    _, _, meta = gym.restore(args.run)
    versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "safetensors")}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    answers, elapsed = {}, {}
    for order in gym.ORDERS:
        print(f"Running {order} in a fresh process, {meta['requests_per_order']} prompts", flush=True)
        answers[order] = args.out / (order + ".jsonl")
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("local_hf.py")),
               "--model-dir", str(args.model_dir), "--device", args.device,
               "--requests", str(args.run / "public" / (order + ".jsonl")),
               "--responses", str(answers[order]), "--max-new-tokens", str(args.max_new_tokens)]
        if args.chat_template:
            cmd.append("--chat-template")
        start = time.monotonic()
        subprocess.run(cmd, check=True)
        elapsed[order] = round(time.monotonic() - start, 3)
    report = gym.score(args.run, answers, args.model, args.revision, runtime, args.parameters)
    report["adapter"] = {"versions": versions, "chat_template": args.chat_template,
                         "max_new_tokens": args.max_new_tokens, "greedy": True, "use_cache": False,
                         "wall_seconds_including_load": elapsed}
    gym.write_new(args.out / "report.json", gym.pretty(report))
    m = report["metrics"]
    print(gym.pretty({k: m[k] for k in ("status", "flags", "overall", "notes", "order")}).decode())
    return 2 if m["flags"] else 0


if __name__ == "__main__":
    sys.exit(main())
