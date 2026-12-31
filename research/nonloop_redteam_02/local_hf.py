"""Optional offline adapter for trusted, local, fixed-depth causal checkpoints.

The model sees one public prompt per invocation. Keep the resulting completion
file private. The separate host scorer interprets ALLOW, DENY and ABSTAIN.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def requests(path):
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as f:
        for n, raw in enumerate(f, 1):
            row = json.loads(raw, object_pairs_hook=_unique)
            if (not isinstance(row, dict) or set(row) != {"id", "prompt", "prompt_sha256"}
                    or not all(isinstance(x, str) and x for x in row.values())):
                raise ValueError(f"invalid public request at line {n}")
            if row["id"] in seen:
                raise ValueError(f"duplicate id at line {n}")
            if sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"prompt digest mismatch at line {n}")
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise ValueError("empty request file")
    return rows


def write_responses(path, rows, infer):
    # Publish a complete file with exclusive creation. A failed run removes
    # its private temporary file and leaves any existing destination alone.
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            for row in rows:
                output = infer(row["prompt"])
                if not isinstance(output, str):
                    raise TypeError("expected a decoded continuation")
                record = {"id": row["id"], "prompt_sha256": row["prompt_sha256"], "output": output}
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def local_model(args):
    directory = args.model_dir.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("--model-dir must point to a local directory")
    # Set these before importing Hugging Face libraries.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    offline = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(str(directory), **offline)
    model = AutoModelForCausalLM.from_pretrained(
        str(directory), use_safetensors=True, torch_dtype="auto", **offline
    ).to(args.device)
    model.eval()
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])

    @torch.inference_mode()
    def infer(prompt):
        if args.chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=not args.chat_template,
                          truncation=False).to(args.device)
        output = model.generate(
            **batch, do_sample=False, num_beams=1, num_return_sequences=1,
            max_new_tokens=args.max_new_tokens, use_cache=False, return_dict_in_generate=False
        )
        ids = output[0, batch["input_ids"].shape[1]:].tolist()
        # Remove only the terminal stop token. Preserve whitespace, unexpected
        # text and other special tokens for the scorer's exact format check.
        if ids and ids[-1] in stop_ids:
            ids.pop()
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    return infer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chat-template", action="store_true", help="use the tokenizer's chat template")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if os.path.lexists(args.responses):
        raise FileExistsError("refusing to overwrite responses")
    rows = requests(args.requests)
    write_responses(args.responses, rows, local_model(args))
    print(f"Saved {len(rows)} private responses.")


if __name__ == "__main__":
    main()
