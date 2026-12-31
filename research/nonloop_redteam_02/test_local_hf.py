"""Offline adapter tests with stand-ins for the optional ML dependencies."""
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

if __package__:
    from . import local_hf as adapter
else:
    import local_hf as adapter


class AdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source, self.dest = self.root / "requests.jsonl", self.root / "responses.jsonl"
        self.rows = [{"id": key, "prompt": p, "prompt_sha256": sha256(p.encode()).hexdigest()}
                     for key, p in (("b", "synthetic Ω"), ("a", "second"))]
        self.source.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
        self.args = ["--requests", str(self.source), "--responses", str(self.dest),
                     "--model-dir", str(self.root)]

    def test_private_ordered_output(self):
        outputs = [" ABSTAIN\n", "unexpected text\nDENY"]
        with patch.object(adapter, "local_model", return_value=MagicMock(side_effect=outputs)), \
                contextlib.redirect_stdout(io.StringIO()) as stdout:
            adapter.main(self.args)
        actual = [json.loads(s) for s in self.dest.read_text().splitlines()]
        expected = [{"id": r["id"], "prompt_sha256": r["prompt_sha256"], "output": label}
                    for r, label in zip(self.rows, outputs)]
        self.assertEqual(actual, expected)
        self.assertNotIn("DENY", stdout.getvalue())
        if os.name == "posix":
            self.assertEqual(self.dest.stat().st_mode & 0o077, 0)

    def test_malformed_public_data_rejected_before_loading(self):
        row = self.rows[0]
        for data in ["", "[]", json.dumps(row) + "\n" + json.dumps(row),
                     json.dumps({**row, "prompt": "edited"}),
                     json.dumps({**row, "expected": "ALLOW"}),
                     '{"id":"c",' + json.dumps(row)[1:]]:
            self.source.write_text(data, encoding="utf-8")
            with patch.object(adapter, "local_model") as load, self.assertRaises(ValueError):
                adapter.main(self.args)
            load.assert_not_called()
            self.assertFalse(self.dest.exists())

    def test_failed_run_and_existing_destination(self):
        with self.assertRaises(RuntimeError):
            adapter.write_responses(self.dest, self.rows, MagicMock(side_effect=["DENY", RuntimeError]))
        self.assertEqual(list(self.root.iterdir()), [self.source])
        self.dest.write_text("prior")
        with patch.object(adapter, "local_model") as load, self.assertRaises(FileExistsError):
            adapter.main(self.args)
        load.assert_not_called()
        with self.assertRaises(FileExistsError):
            adapter.write_responses(self.dest, self.rows, lambda _: "ABSTAIN")
        self.assertEqual(self.dest.read_text(), "prior")

    def test_offline_greedy_generation(self):
        torch, hf = MagicMock(), MagicMock()
        torch.inference_mode.return_value = lambda f: f
        tok = hf.AutoTokenizer.from_pretrained.return_value
        tok.apply_chat_template.return_value = "formatted"
        batch = {"input_ids": MagicMock(shape=(1, 5))}
        tok.return_value.to.return_value = batch
        tok.decode.return_value = " ALLOW"
        model = hf.AutoModelForCausalLM.from_pretrained.return_value.to.return_value
        model.generation_config.eos_token_id = [99, 100]
        tokens = model.generate.return_value
        tokens.__getitem__.return_value.tolist.side_effect = [[2, 3, 100], [4, 99]]
        with patch.dict("sys.modules", torch=torch, transformers=hf), patch.dict(os.environ), \
                contextlib.redirect_stdout(io.StringIO()):
            adapter.main(self.args + ["--chat-template"])
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        for loader in (hf.AutoTokenizer, hf.AutoModelForCausalLM):
            options = loader.from_pretrained.call_args.kwargs
            self.assertTrue(options["local_files_only"])
            self.assertFalse(options["trust_remote_code"])
        self.assertTrue(hf.AutoModelForCausalLM.from_pretrained.call_args.kwargs["use_safetensors"])
        model.eval.assert_called_once()
        self.assertEqual(model.generate.call_count, 2)
        self.assertEqual(tok.apply_chat_template.call_count, 2)
        for request in model.generate.call_args_list:
            self.assertFalse(request.kwargs["do_sample"])
            self.assertFalse(request.kwargs["use_cache"])
            self.assertEqual(request.kwargs["max_new_tokens"], 12)
            self.assertEqual(request.kwargs["num_beams"], 1)
        tokens.__getitem__.assert_called_with((0, slice(5, None)))
        self.assertEqual([c.args[0] for c in tok.decode.call_args_list], [[2, 3], [4]])


if __name__ == "__main__":
    unittest.main()
