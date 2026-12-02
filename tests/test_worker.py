"""Validate irreversible boundaries without importing or running a model."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import worker

ROOT = Path(worker.__file__).parent


class WorkerRequestTests(unittest.TestCase):
    def setUp(self):
        self.request = {"dataset": json.loads((ROOT / "data/style-pairs.json").read_text())["dataset"],
                        "strength": 0.5, "layer": 14, "max_tokens": 64}

    def test_report_preserves_unicode_as_utf8(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "result.json"
            result = {"text": "船 — ⚓"}
            worker.write_json(report, result)
            self.assertIn(result["text"].encode("utf-8"), report.read_bytes())
            self.assertEqual(json.loads(report.read_text(encoding="utf-8")), result)


    def test_other_pinned_checkpoints_and_layer_contract(self):
        for checkpoint in ("microsoft/Phi-3-mini-4k-instruct", "andreasmartin/apertus-v1.5-8b-text"):
            with self.subTest(checkpoint=checkpoint):
                selected = {**self.request, "checkpoint": checkpoint, "layer": 16}
                worker.validate_request(selected)
                with self.assertRaisesRegex(ValueError, "1–31"):
                    worker.validate_request({**selected, "layer": 32})
        with self.assertRaisesRegex(ValueError, "supports the pinned"):
            worker.validate_request({**self.request, "checkpoint": "unknown/model"})

    def test_rejects_nonfinite_or_boolean_strength(self):
        for value in (float("nan"), float("inf"), True, -0.1, 1.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                worker.validate_request({**self.request, "strength": value})

    def test_in_memory_edit_requires_explicit_boolean_mode(self):
        worker.validate_request({**self.request, "save_checkpoint": False})
        with self.assertRaisesRegex(ValueError, "save_checkpoint"):
            worker.validate_request({**self.request, "save_checkpoint": "false"})

    def test_rejects_hidden_train_test_overlap(self):
        data = copy.deepcopy(self.request)
        data["dataset"]["pairs"][-1]["question"] = "  " + data["dataset"]["pairs"][0]["question"].upper() + "  "
        with self.assertRaisesRegex(ValueError, "cannot overlap"):
            worker.validate_request(data)

    def test_rejects_topic_swap(self):
        self.request["dataset"]["pairs"][0]["desired_prompt"] = "Explain a different subject."
        with self.assertRaisesRegex(ValueError, "exact question"):
            worker.validate_request(self.request)

    def test_rejects_embedding_and_final_normalized_state(self):
        for layer in (0, 28, 200, True):
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                worker.validate_request({**self.request, "layer": layer})

    def test_local_source_tree_cannot_be_an_output_or_parent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            for output in (source, source / "new-model", root):
                with self.subTest(output=output), self.assertRaises(worker.UnsafeOutputPath):
                    worker.validate_output_location(source, output)
            worker.validate_output_location(source, root / "different-output")

    def test_unsafe_cli_failure_does_not_write_into_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            destination = source / "edited"
            self.request["checkpoint"] = str(source)
            input_path = root / "input.json"
            input_path.write_text(json.dumps(self.request))
            result = subprocess.run([sys.executable, str(ROOT / "worker.py"), "--request", str(input_path),
                "--output-dir", str(destination)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertIn("outside the original checkpoint", result.stdout)
            self.assertFalse(destination.exists())

    def test_existing_result_cannot_be_overwritten_even_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result_path = root / "result.json"
            result_path.write_text('{"status":"completed","sentinel":"keep"}')
            input_path = root / "input.json"
            input_path.write_text("invalid JSON")
            result = subprocess.run([sys.executable, str(ROOT / "worker.py"), "--request", str(input_path),
                "--output-dir", str(root)], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(json.loads(result_path.read_text())["sentinel"], "keep")


if __name__ == "__main__":
    unittest.main()
