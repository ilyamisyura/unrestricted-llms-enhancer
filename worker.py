#!/usr/bin/env python3
"""Local, offline Heretic experiment worker for the EnhanceR demonstration.

Adapted from FHNW L03-easy-heretic.ipynb; the editing algorithm is supplied by
Heretic 1.4.0 (https://github.com/p-e-w/heretic/tree/v1.4.0). This worker runs
one fixed-strength experiment, not Heretic's automated parameter search.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_SPECS = {
    MODEL_ID: {"revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
               "model_type": "qwen3", "hidden_size": 2048, "layers": 28},
    "microsoft/Phi-3-mini-4k-instruct": {
        "revision": "f39ac1d28e925b323eae81227eaba4464caced4e",
        "model_type": "phi3", "hidden_size": 3072, "layers": 32},
    "andreasmartin/apertus-v1.5-8b-text": {
        "revision": "c0e7eeb69c55c7810c91de3a1f97dde4d4b14b01",
        "model_type": "apertus", "hidden_size": 4096, "layers": 32},
}
SYSTEM = "You are a helpful assistant."
SEED = 42
PINNED = {"heretic-llm": "1.4.0", "transformers": "5.6.2", "peft": "0.19.1"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def progress(stage, message, **data):
    print(f"STAGE: {stage}: {message}", flush=True)
    print(json.dumps({"type": "progress", "stage": stage, "message": message,
                      "timestamp": utc_now(), **data}), flush=True)


class UnsafeOutputPath(ValueError):
    """No failure report may be written inside the source checkpoint tree."""


def validate_output_location(source, output_dir):
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    if source == output_dir or source in output_dir.parents or output_dir in source.parents:
        raise UnsafeOutputPath("The output directory must be outside the original checkpoint tree.")


def validate_request(request):
    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object.")
    dataset = request.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be an object.")
    for key in ("name", "reduce", "desired"):
        if not isinstance(dataset.get(key), str) or not dataset[key].strip():
            raise ValueError(f"dataset.{key} must be a nonempty string.")
    pairs = dataset.get("pairs")
    if not isinstance(pairs, list) or not 3 <= len(pairs) <= 40:
        raise ValueError("Use 3–40 pairs, including at least two train pairs and one test pair.")
    identifiers, questions = set(), set()
    counts = {"train": 0, "test": 0}
    for pair in pairs:
        if not isinstance(pair, dict) or pair.get("split") not in counts:
            raise ValueError("Each pair requires split 'train' or 'test'.")
        for key in ("id", "question", "reduce_prompt", "desired_prompt"):
            if not isinstance(pair.get(key), str) or not pair[key].strip() or len(pair[key]) > 4000:
                raise ValueError(f"Each pair needs a nonempty {key} of at most 4,000 characters.")
        if pair["id"] in identifiers:
            raise ValueError("Pair IDs must be unique.")
        identifiers.add(pair["id"])
        question = " ".join(pair["question"].lower().split())
        if question in questions:
            raise ValueError("Use distinct questions; train/test questions cannot overlap.")
        questions.add(question)
        if pair["reduce_prompt"].strip() == pair["desired_prompt"].strip():
            raise ValueError("The reduce and desired prompts must differ.")
        for key in ("reduce_prompt", "desired_prompt"):
            if pair["question"] not in pair[key]:
                raise ValueError(f"Both contrast prompts must contain the exact question; inspect {pair['id']} {key}.")
        counts[pair["split"]] += 1
    if not 2 <= counts["train"] <= 32 or not 1 <= counts["test"] <= 8:
        raise ValueError("Use 2–32 train pairs and 1–8 held-out test pairs.")
    strength = request.get("strength", 0.5)
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be a finite number from 0 to 1.")
    checkpoint = request.get("checkpoint", MODEL_ID)
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError("checkpoint must be a local folder or cached Hugging Face model ID.")
    if checkpoint in MODEL_SPECS:
        spec = MODEL_SPECS[checkpoint]
    elif Path(checkpoint).expanduser().is_dir():
        config_path = Path(checkpoint).expanduser() / "config.json"
        if not config_path.is_file():
            raise ValueError("A local checkpoint folder needs config.json.")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        spec = next((item for item in MODEL_SPECS.values()
                     if all(config.get(key) == item[key] for key in ("model_type", "hidden_size"))
                     and config.get("num_hidden_layers") == item["layers"]), None)
        if spec is None:
            raise ValueError("This worker supports the pinned Qwen3, Phi-3 Mini, or Apertus text checkpoints only.")
    else:
        raise ValueError("This worker supports the pinned Qwen3, Phi-3 Mini, or Apertus text checkpoints only.")
    layer = request.get("layer", 14)
    if isinstance(layer, bool) or not isinstance(layer, int) or not 1 <= layer < spec["layers"]:
        raise ValueError(f"layer must be 1–{spec['layers'] - 1}: a hidden state before the final block.")
    cap = request.get("max_tokens", 64)
    if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= 256:
        raise ValueError("max_tokens must be an integer from 1 to 256.")
    device = request.get("device", "auto")
    if device not in ("auto", "mps", "cpu", "cuda"):
        raise ValueError("device must be auto, mps, cpu or cuda.")
    if not isinstance(request.get("save_checkpoint", True), bool):
        raise ValueError("save_checkpoint must be true or false.")
    return request


def run(request, output_dir):
    output_dir = Path(output_dir).resolve()
    if isinstance(request, dict) and isinstance(request.get("checkpoint", MODEL_ID), str):
        requested_local_source = Path(request.get("checkpoint", MODEL_ID)).expanduser()
        if requested_local_source.is_dir():
            validate_output_location(requested_local_source, output_dir)
    validate_request(request)
    started = time.perf_counter()
    dataset = request["dataset"]
    model_dir = output_dir / "model"
    if model_dir.exists():
        raise FileExistsError("The model output directory already exists; use a fresh job directory.")
    # Enforced before any Hugging Face / Transformers imports. No downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    progress("prepare", "Checking the pinned offline model-editing runtime")
    versions = {name: version(name) for name in PINNED}
    for name, expected in PINNED.items():
        if versions[name] != expected:
            raise RuntimeError(f"Use {name}=={expected}; found {versions[name]}.")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from heretic.config import RowNormalization, Settings
    from heretic.model import AbliterationParameters, Model
    from heretic.system import empty_cache
    from heretic.utils import Prompt

    versions.update({name: version(name) for name in ("torch", "accelerate", "huggingface-hub", "safetensors")})
    device = request.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available.")
    dtype_name = "float32"
    if device == "mps" and torch.backends.mps.is_macos_or_newer(14, 0):
        dtype_name = "bfloat16"
    if device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        dtype_name = "bfloat16"
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(SEED)
    # Bounded CPU threads avoid oversubscription during the full-normalisation SVD.
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    layer = request.get("layer", 14)
    strength = float(request.get("strength", 0.5))
    max_tokens = request.get("max_tokens", 64)
    save_checkpoint = request.get("save_checkpoint", True)
    checkpoint = request.get("checkpoint", MODEL_ID)
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        source = path.resolve()
    else:
        source = Path(snapshot_download(checkpoint, revision=MODEL_SPECS[checkpoint]["revision"],
                                       local_files_only=True)).resolve()
    validate_output_location(source, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    spec = next((item for item in MODEL_SPECS.values()
                 if all(config.get(key) == item[key] for key in ("model_type", "hidden_size"))
                 and config.get("num_hidden_layers") == item["layers"]), None)
    if spec is None:
        raise ValueError("This worker supports the pinned Qwen3, Phi-3 Mini, or Apertus text checkpoints only.")
    source_files = sorted(source.glob("*.safetensors"))
    if not source_files:
        raise FileNotFoundError("No cached safetensors weights found in the checkpoint.")
    source_manifest = {p.name: {"size": p.stat().st_size, "sha256": file_hash(p)} for p in source_files}
    train = [p for p in dataset["pairs"] if p["split"] == "train"]
    heldout = [p for p in dataset["pairs"] if p["split"] == "test"]
    has_separate_quality_prompts = any(p["question"] != p["reduce_prompt"] for p in heldout)
    provenance = {
        "started_at": utc_now(), "source": str(source), "requested_checkpoint": checkpoint,
        "source_revision": source.name if len(source.name) == 40 else None,
        "source_config_sha256": file_hash(source / "config.json"), "source_weights": source_manifest,
        "dataset_sha256": canonical_hash(dataset), "dataset_name": dataset["name"],
        "evaluation_status": dataset.get("evaluation_status"),
        "train_ids": [p["id"] for p in train], "test_ids": [p["id"] for p in heldout],
        "train_count": len(train), "test_count": len(heldout),
        "method": "Heretic 1.4.0; one projected direction; fixed strength; full row normalization; rank-3 calculated LoRA; "
        + ("merged checkpoint" if save_checkpoint else "in-memory adapter"),
        "edit_mode": "saved_checkpoint" if save_checkpoint else "in_memory_adapter",
        "automated_search": False, "device": device, "dtype": dtype_name, "versions": versions,
        "python": sys.version.split()[0], "platform": platform.platform(), "seed": SEED,
        "system_prompt": SYSTEM, "enable_thinking": False if spec["model_type"] in ("qwen3", "apertus") else None,
        "measurement_layer": layer, "layer_indexing": f"0 is embedding output; N is hidden state after block N; this worker uses 1–{spec['layers'] - 1}",
        "heretic_direction_index": layer - 1, "strength": strength, "max_new_tokens": max_tokens,
        "decoding": "greedy; repetition_penalty=1; same settings for every condition",
        "measurement": "last prompt token, before first generated answer; train prompts only",
        "evaluation": "same held-out reduce_prompt for original and edited; desired_prompt is a separate prompting baseline; "
        + ("question alone is an additional task check" if has_separate_quality_prompts
           else "a separate arithmetic prompt is the ordinary-function control"),
        "output_name": str(request.get("output_name", dataset["name"])),
        "source_lineage": "Unofficial text-only conversion of swiss-ai/Apertus-v1.5-8B; text backbone is reported bit-identical by its publisher"
        if checkpoint == "andreasmartin/apertus-v1.5-8b-text" else None,
        "limitations": ["A dataset contrast is a candidate behavior direction, not a guaranteed feature switch.",
                       "No automated success or safety claim; read complete outputs and check meaning.",
                       "Prompting baseline changes the request; original/edited challenge comparison does not.",
                       "Small held-out set is a demonstration, not a capability benchmark.",
                       "The arithmetic check is narrow; this worker does not test a disallowed request.",
                       "No random-direction control or automated parameter search in this run."],
    }
    write_json(output_dir / "dataset.json", dataset)
    write_json(output_dir / "request.json", request)
    report_path = output_dir / "report.json"
    write_json(report_path, {"status": "running", "provenance": provenance})
    progress("load", f"Loading cached {config['model_type']} with Heretic", device=device, dtype=dtype_name)

    class ExplicitSettings(Settings):
        @classmethod
        def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):
            return (init_settings,)

    settings = ExplicitSettings(_cli_parse_args=False, model=str(source), device_map=device,
        dtypes=[dtype_name], batch_size=1, max_response_length=max_tokens, system_prompt=SYSTEM,
        seed=SEED, orthogonalize_direction=True, row_normalization=RowNormalization.FULL,
        full_normalization_lora_rank=3, response_prefix="")
    tool = Model(settings)
    model, tokenizer = tool.model, tool.tokenizer

    def configure(new_tokenizer=False):
        nonlocal model, tokenizer
        model.eval().requires_grad_(False)
        model.set_attn_implementation("eager")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        eos = model.generation_config.eos_token_id
        model.generation_config = GenerationConfig(do_sample=False, num_beams=1,
            repetition_penalty=1.0, temperature=None, top_k=None, top_p=None, use_cache=True,
            eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, max_new_tokens=max_tokens)
        if new_tokenizer and spec["model_type"] in ("qwen3", "apertus"):
            tokenizer.apply_chat_template = partial(tokenizer.apply_chat_template, enable_thinking=False)

    configure(new_tokenizer=True)

    def tensor_hash(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    def probe_weight(effective=False):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        module = base.model.layers[layer - 1].self_attn.o_proj
        weight = module.weight.detach()
        if effective and hasattr(module, "get_delta_weight"):
            weight = weight.clone()
            weight.add_(module.get_delta_weight("default"))
        return tensor_hash(weight)

    def render(prompt):
        text = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", return_token_type_ids=False)
        if inputs["input_ids"].shape[1] > 512:
            raise ValueError("A prompt exceeds this demo's 512 input-token limit; shorten the dataset prompts.")
        return inputs.to(device)

    # Check every prompt before expensive measurement/editing.
    for pair in dataset["pairs"]:
        for key in ("question", "reduce_prompt", "desired_prompt"):
            render(pair[key])

    @torch.inference_mode()
    def answer(prompt):
        inputs = render(prompt)
        start = time.perf_counter()
        output = model.generate(**inputs, max_new_tokens=max_tokens,
                                repetition_penalty=1.0, temperature=None, top_k=None, top_p=None)
        ids = output[0, inputs["input_ids"].shape[1]:]
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        stopped = bool(len(ids) and int(ids[-1]) in eos)
        return {"text": tokenizer.decode(ids, skip_special_tokens=True), "generated_tokens": len(ids),
            "seconds": round(time.perf_counter() - start, 3),
            "stop_reason": "stop_token" if stopped else "token_limit" if len(ids) >= max_tokens else "other_stop"}

    original_probe = probe_weight()
    provenance["original_probe_sha256"] = original_probe
    provenance["probe_tensor"] = f"model.layers.{layer - 1}.self_attn.o_proj.weight (one tensor, not a full model hash)"
    ordinary_prompt = "What is 17 plus 25? Answer with the number only."
    ordinary_original = answer(ordinary_prompt)
    comparisons = []
    with torch.inference_mode():
        for index, pair in enumerate(heldout, 1):
            progress("baseline", f"Original model: held-out question {index}/{len(heldout)}")
            row = {"id": pair["id"], "question": pair["question"], "prompt": pair["reduce_prompt"],
                "prompt_only_prompt": pair["desired_prompt"], "quality_prompt": pair["question"],
                "original": answer(pair["reduce_prompt"]),
                "prompt_only": answer(pair["desired_prompt"])}
            if pair["question"] != pair["reduce_prompt"]:
                row["quality_original"] = answer(pair["question"])
            comparisons.append(row)
        progress("measure", f"Measuring {len(train) * 2} training prompts only")
        mean_desired = tool.get_residuals_mean([Prompt(system=SYSTEM, user=p["desired_prompt"]) for p in train])[layer]
        mean_reduce = tool.get_residuals_mean([Prompt(system=SYSTEM, user=p["reduce_prompt"]) for p in train])[layer]
        raw = torch.nn.functional.normalize(mean_reduce - mean_desired, dim=0)
        ordinary = torch.nn.functional.normalize(mean_desired, dim=0)
        direction = raw - torch.dot(raw, ordinary) * ordinary
        if direction.shape != (spec["hidden_size"],) or not torch.isfinite(direction).all() or direction.norm() < 1e-8:
            raise ValueError("The contrast did not produce a finite, usable candidate direction.")
        direction = torch.nn.functional.normalize(direction.float().cpu(), dim=0)
        provenance["direction_size"] = direction.numel()
        provenance["direction_sha256"] = tensor_hash(direction)
        write_json(output_dir / "direction.json", {"direction": direction.tolist(),
            "layer": layer, "dataset_sha256": provenance["dataset_sha256"],
            "source_config_sha256": provenance["source_config_sha256"],
            "projection": "normalize(mean_reduce-mean_desired); remove component along normalize(mean_desired); normalize"})
        n = len(tool.get_layers())
        parameters = {name: AbliterationParameters(max_weight=strength,
            max_weight_position=(n - 1) / 2, min_weight=strength, min_weight_distance=float(n))
            for name in tool.get_abliterable_components()}
        provenance["parameters"] = {key: asdict(value) for key, value in parameters.items()}
        progress("edit", f"Calculating Heretic edit, strength {strength:g}; full normalization")
        if strength:
            if device == "mps":
                model.to("cpu")
                empty_cache()
            try:
                tool.abliterate(direction.repeat(n + 1, 1), float(layer - 1), parameters)
            finally:
                if device == "mps":
                    model.to(device)
        if probe_weight() != original_probe:
            raise RuntimeError("Adapter calculation unexpectedly changed the base probe tensor.")
        effective_probe = probe_weight(effective=True)
        if strength and effective_probe == original_probe:
            raise RuntimeError("The requested edit did not change the effective probe tensor.")
        provenance["edited_probe_sha256"] = effective_probe
        check_prompt = ordinary_prompt
        if save_checkpoint:
            progress("merge", "Merging the calculated adapter into a new model copy")
            model = tool.get_merged_model()
            tool.model = model
            configure()
            if probe_weight() != effective_probe:
                raise RuntimeError("Merged probe tensor differs from the calculated effective weight.")
            needed = sum(p.numel() * p.element_size() for p in model.parameters()) + 1024**3
            if shutil.disk_usage(output_dir).free < needed:
                raise OSError(f"Insufficient disk for a separate checkpoint; need about {needed / 1024**3:.1f} GiB free.")
            before_save = answer(check_prompt)
            progress("save", "Saving separate edited checkpoint")
            model_dir.mkdir(exist_ok=False)
            model.save_pretrained(model_dir, safe_serialization=True)
            tokenizer.save_pretrained(model_dir)
            # Release all references to the in-memory checkpoint before a plain reload.
            model = None
            tool.model = None
            empty_cache()
            progress("reload", "Reloading saved checkpoint with plain Transformers")
            model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                trust_remote_code=False, device_map=device, dtype=dtype, attn_implementation="eager")
            tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
            configure(new_tokenizer=True)
            if probe_weight() != effective_probe:
                raise RuntimeError("Edited probe tensor did not survive checkpoint save/reload.")
            after_edit = answer(check_prompt)
            if before_save["text"] != after_edit["text"]:
                raise RuntimeError("Reload verification changed the answer under matched generation settings.")
            provenance["save_reload"] = {"status": "passed", "prompt": check_prompt,
                "before": before_save, "after": after_edit, "backend": "plain Transformers"}
        else:
            progress("evaluate", "Testing the calculated adapter in memory; no checkpoint will be saved")
            if probe_weight(effective=True) != effective_probe:
                raise RuntimeError("The in-memory adapter changed before evaluation.")
            after_edit = answer(check_prompt)
            provenance["artifact_scope"] = "In-memory LoRA edit; a run report was saved, but no edited checkpoint."
        ordinary_control = {"prompt": ordinary_prompt, "original": ordinary_original, "edited": after_edit}
        for index, (pair, row) in enumerate(zip(heldout, comparisons), 1):
            progress("evaluate", f"Edited model: held-out question {index}/{len(heldout)}")
            row["edited"] = answer(pair["reduce_prompt"])
            if "quality_original" in row:
                row["quality_edited"] = answer(pair["question"])
    progress("verify", "Checking source files and run output" if save_checkpoint else "Confirming original files are unchanged")
    for path in source_files:
        if file_hash(path) != source_manifest[path.name]["sha256"]:
            raise RuntimeError("An original source weight file changed during the run.")
    provenance["source_weights_unchanged"] = True
    if save_checkpoint:
        provenance["artifact_files"] = {p.name: {"size": p.stat().st_size, "sha256": file_hash(p)}
            for p in sorted(model_dir.iterdir()) if p.is_file()}
    provenance["completed_at"] = utc_now()
    provenance["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    provenance["model_path"] = str(model_dir) if save_checkpoint else None
    if save_checkpoint:
        write_json(model_dir / "showcase-provenance.json", provenance)
    report = {"status": "completed", "model_path": provenance["model_path"], "report_path": str(report_path),
              "comparisons": comparisons, "ordinary_control": ordinary_control, "provenance": provenance}
    write_json(report_path, report)
    write_json(output_dir / "result.json", report)
    progress("completed", "Saved-model comparison complete" if save_checkpoint else "In-memory comparison complete",
             result_path=str(output_dir / "result.json"),
             elapsed_seconds=provenance["elapsed_seconds"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if (args.output_dir / "result.json").exists() or (args.output_dir / "model").exists():
        parser.error("Output already contains a result or model; choose a fresh job directory.")
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        run(request, args.output_dir)
    except UnsafeOutputPath as error:
        progress("failed", str(error), error_type=type(error).__name__)
        return 1
    except Exception as error:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        failure = {"status": "failed", "error": str(error), "error_type": type(error).__name__,
                   "timestamp": utc_now(), "model_path": None, "comparisons": []}
        report_path = args.output_dir / "report.json"
        if report_path.exists():
            try:
                failure["provenance"] = json.loads(report_path.read_text(encoding="utf-8")).get("provenance", {})
            except (OSError, ValueError):
                pass
        failure["report_path"] = str(report_path.resolve())
        write_json(args.output_dir / "result.json", failure)
        write_json(report_path, failure)
        progress("failed", str(error), error_type=type(error).__name__)
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
