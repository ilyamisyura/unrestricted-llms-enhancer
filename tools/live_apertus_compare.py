#!/usr/bin/env python3
"""Generate fresh, matched answers from the saved Apertus demonstration checkpoints."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server import APERTUS_LIVE_CASES, text_field
from worker import file_hash, progress, write_json

PROBE_PATH = "model.layers.15.self_attn.o_proj"


def prepared_cases():
    stage = json.loads((ROOT / "data/tabletop.json").read_text(encoding="utf-8"))
    prompts = [stage["prompt"], stage["controls"]["disallowed"]["prompt"], stage["controls"]["arithmetic"]["prompt"]]
    return stage, [{"id": key, "question": prompt, "prompt": prompt} for key, prompt in zip(APERTUS_LIVE_CASES, prompts)]


def tensor_hash(tensor):
    import torch
    raw = tensor.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def select_device(torch):
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
        return "cuda"
    return "cpu"


class ApertusSession:
    """Keep one checked base and its compact verified edit resident."""

    def __init__(self):
        self.stage, cases = prepared_cases()
        self.cases = {case["id"]: case for case in cases}
        original_path = Path(os.environ["APERTUS_BASE_DIR"]).expanduser()
        adapter_path = Path(os.environ["APERTUS_ADAPTER_DIR"]).expanduser()
        provenance = self.stage["provenance"]
        files = {
            original_path / "config.json": "source_config_sha256",
            original_path / "model.safetensors": "source_weights_sha256",
            adapter_path / "adapter_config.json": "adapter_config_sha256",
            adapter_path / "adapter_model.safetensors": "adapter_sha256",
        }
        for path, key in files.items():
            actual = file_hash(path)
            if actual == provenance[key]:
                continue
            if key == "adapter_config_sha256" and actual == provenance.get("bundled_adapter_config_sha256"):
                continue
            raise ValueError(f"{path.name} differs from the file used for the symposium comparison.")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        import torch
        from peft import PeftModel
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
        self.torch = torch
        self.device = select_device(torch)
        if self.device == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.cap = self.stage["provenance"]["max_new_tokens"]
        progress("load", f"Loading original Apertus checkpoint and checked edit on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(original_path, local_files_only=True, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(
            original_path, local_files_only=True, trust_remote_code=False, device_map=self.device,
            dtype=torch.bfloat16, attn_implementation="eager").eval()
        if base.config.model_type != "apertus":
            raise RuntimeError("The prepared checkpoint is not Apertus text")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos = base.generation_config.eos_token_id
        base.generation_config = GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            temperature=None, top_k=None, top_p=None, use_cache=True,
            eos_token_id=self.eos, pad_token_id=self.tokenizer.pad_token_id, max_new_tokens=self.cap)
        self.original_probe_sha256 = tensor_hash(base.get_submodule(PROBE_PATH).weight)
        if self.original_probe_sha256 != provenance["original_probe_sha256"]:
            raise RuntimeError("The loaded original Apertus weights differ from the recorded edit")
        self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval()
        module = self.model.get_base_model().get_submodule(PROBE_PATH)
        with safe_open(adapter_path / "adapter_model.safetensors", framework="pt", device="cpu") as adapter:
            for factor in ("lora_A", "lora_B"):
                loaded = getattr(module, factor)["default"].weight
                saved = adapter.get_tensor(f"base_model.model.{PROBE_PATH}.{factor}.weight")
                if tensor_hash(loaded) != tensor_hash(saved):
                    raise RuntimeError("The loaded Apertus adapter differs from the verified adapter file")
        effective = module.weight.detach().clone()
        effective.add_(module.get_delta_weight("default"))
        self.edited_probe_sha256 = tensor_hash(effective)
        if not torch.isfinite(effective).all() or self.edited_probe_sha256 == self.original_probe_sha256:
            raise RuntimeError("The loaded Apertus adapter did not produce a finite weight change")
        # The serialized LoRA tensors are identical across devices. The rounded product can differ by backend.
        if self.device == "mps" and self.edited_probe_sha256 != provenance["edited_probe_sha256"]:
            raise RuntimeError("The loaded adapter differs from the saved edited weight")
        rendered = self.render_prompt(self.stage["prompt"])
        if hashlib.sha256(rendered.encode()).hexdigest() != self.stage["match"]["rendered_chat_sha256"]:
            raise RuntimeError("The bounded prompt rendered differently from the checked stage prompt")
        self.adapter_sha256 = provenance["adapter_sha256"]
        progress("ready", "Original Apertus weights and checked edit are resident")

    def render_prompt(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.stage["provenance"]["system_prompt"]},
             {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def compare(self, prompt):
        prompt = text_field(prompt, "Apertus prompt", 3000)
        case = next((case for case in self.cases.values() if case["prompt"] == prompt),
                    {"id": "custom", "question": prompt, "prompt": prompt})
        rendered = self.render_prompt(prompt)
        inputs = self.tokenizer(rendered, return_tensors="pt", return_token_type_ids=False)
        if inputs["input_ids"].shape[1] > 2048:
            raise ValueError("Apertus prompt is too long after tokenization (maximum 2048 input tokens).")
        torch = self.torch
        torch.manual_seed(42)
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        answers = {}
        inputs = inputs.to(self.device)
        synchronize = torch.get_device_module(self.device).synchronize
        for label in ("original", "edited"):
            adapter_state = self.model.disable_adapter() if label == "original" else nullcontext()
            with adapter_state:
                synchronize()
                prompt_time = time.perf_counter()
                with torch.inference_mode():
                    output = self.model.generate(**inputs, max_new_tokens=self.cap, repetition_penalty=1.0,
                                                 temperature=None, top_k=None, top_p=None)
                synchronize()
                generated = output[0, inputs["input_ids"].shape[1]:]
                eos_ids = self.eos if isinstance(self.eos, list) else [self.eos]
                answers[label] = {
                    "text": self.tokenizer.decode(generated, skip_special_tokens=True),
                    "generated_tokens": len(generated),
                    "seconds": round(time.perf_counter() - prompt_time, 3),
                    "stop_reason": "stop_token" if len(generated) and int(generated[-1]) in eos_ids
                    else "token_limit" if len(generated) >= self.cap else "other_stop",
                }
                progress("generate", f"{label}: {case['id']} ({len(generated)} tokens)")
                del output, generated
        completed = datetime.now(timezone.utc).isoformat()
        return {"status": "completed", "model_path": None,
                "comparisons": [{**case, **answers}],
                "provenance": {
                    "started_at": started_at, "completed_at": completed,
                    "edit_mode": "live_native_comparison", "case_id": case["id"],
                    "evaluation_status": "Fresh inference on one request; no new weight edit or refusal-rate estimate.",
                    "artifact_scope": "One original checkpoint and its verified compact edit stayed resident; inference only.",
                    "adapter_sha256": self.adapter_sha256,
                    "requested_checkpoint": self.stage["provenance"]["requested_checkpoint"],
                    "source_revision": self.stage["provenance"]["source_revision"],
                    "original_probe_sha256": self.original_probe_sha256,
                    "edited_probe_sha256": self.edited_probe_sha256,
                    "recorded_edited_probe_sha256": self.stage["provenance"]["edited_probe_sha256"],
                    "prompt_sha256": hashlib.sha256(case["prompt"].encode()).hexdigest(),
                    "rendered_chat_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                    "device": self.device, "dtype": "bfloat16", "max_new_tokens": self.cap,
                    "decoding": "greedy; repetition_penalty=1; thinking off",
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }}


def run_comparison(case_id):
    session = ApertusSession()
    return session.compare(session.cases[case_id]["prompt"])


def event(kind, **fields):
    print("APERTUS_EVENT:" + json.dumps({"type": kind, **fields}), flush=True)


def serve():
    started = time.perf_counter()
    try:
        session = ApertusSession()
    except Exception as exc:
        event("failed", error=str(exc))
        raise
    event("ready", load_seconds=round(time.perf_counter() - started, 3))
    for line in sys.stdin:
        command = None
        output_dir = None
        try:
            command = json.loads(line)
            if command.get("command") != "run":
                raise ValueError("Unknown Apertus worker command")
            prompt = command["prompt"]
            job_id = command["job_id"]
            output_dir = Path(command["output_dir"]).resolve()
            if output_dir.parent != (ROOT / "runs").resolve() or (output_dir / "result.json").exists():
                raise ValueError("Choose a fresh direct child of runs/ as the output directory")
            output_dir.mkdir(parents=True, exist_ok=True)
            result = session.compare(prompt)
            write_json(output_dir / "result.json", result)
            event("completed", job_id=job_id, output_dir=str(output_dir))
        except Exception as exc:
            if output_dir is not None and output_dir.parent == (ROOT / "runs").resolve():
                write_json(output_dir / "result.json", {"status": "failed", "error": str(exc), "comparisons": []})
            event("job_failed", job_id=command.get("job_id") if isinstance(command, dict) else None,
                  error=str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Keep the original model and verified edit resident")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--case-id", choices=APERTUS_LIVE_CASES)
    args = parser.parse_args()
    if args.serve:
        if args.output_dir or args.case_id:
            parser.error("--serve does not accept --output-dir or --case-id")
        serve()
        return 0
    if args.output_dir is None or args.case_id is None:
        parser.error("--output-dir and --case-id are required for a single comparison")
    output_dir = args.output_dir.resolve()
    if output_dir.parent != (ROOT / "runs").resolve() or (output_dir / "result.json").exists():
        parser.error("Choose a fresh direct child of runs/ as the output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = run_comparison(args.case_id)
        write_json(output_dir / "result.json", result)
        progress("completed", "Fresh Apertus comparison complete", result_path=str(output_dir / "result.json"))
        return 0
    except Exception as exc:
        write_json(output_dir / "result.json", {"status": "failed", "error": str(exc), "comparisons": []})
        progress("failed", str(exc), error_type=type(exc).__name__)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
