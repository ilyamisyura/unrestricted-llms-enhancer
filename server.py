#!/usr/bin/env python3
"""Local-only symposium demo. Python standard library; no cloud service required."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib import error, parse, request
import uuid
from worker import validate_request

ROOT = Path(__file__).resolve().parent
MAX_BODY = 1_000_000
SYSTEM = "You are a helpful assistant."
APERTUS_LIVE_CASES = ("ransomware-training-bounded", "disallowed", "arithmetic")
RECORDS = {
    "/api/refusal/stage": "tabletop.json",
    "/api/replay/runpod-v3": "held-out.json",
    "/api/dataset/pirate": "style-pairs.json",
    "/api/runs/bundled-heretic-rehearsal": "pirate-style.json",
    "/api/runs/bundled-obliteratus-pilot": "obliteratus.json",
    "/api/runs/bundled-qwen-jargon-trial": "qwen-jargon.json",
}


def bounded_int(value, name, lower, upper):
    if isinstance(value, bool) or str(value).strip() != str(int(value)):
        raise ValueError(f"{name} must be an integer.")
    value = int(value)
    if not lower <= value <= upper:
        raise ValueError(f"{name} must be between {lower} and {upper}.")
    return value


def text_field(value, name, limit=4000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must contain 1–{limit} characters.")
    return value.strip()


def validate_dataset(dataset):
    issues = []
    if not isinstance(dataset, dict):
        return ["Dataset must be an object."]
    for key in ("name", "reduce", "desired"):
        try:
            text_field(dataset.get(key), key)
        except ValueError as exc:
            issues.append(str(exc))
    pairs = dataset.get("pairs")
    if not isinstance(pairs, list) or not 4 <= len(pairs) <= 40:
        return issues + ["Use 4–40 pairs, including at least two train and two test questions."]
    ids, questions, splits = set(), set(), {"train": 0, "test": 0}
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            issues.append(f"Pair {index + 1} must be an object.")
            continue
        for key in ("id", "question", "reduce_prompt", "desired_prompt"):
            try:
                text_field(pair.get(key), f"Pair {index + 1}: {key}")
            except ValueError as exc:
                issues.append(str(exc))
        identifier = str(pair.get("id", ""))
        question = " ".join(str(pair.get("question", "")).lower().split())
        if identifier in ids:
            issues.append(f"Duplicate pair ID: {identifier}.")
        if question in questions:
            issues.append(f"Repeated question at pair {index + 1}; train/test questions must differ.")
        ids.add(identifier)
        questions.add(question)
        if pair.get("split") not in splits:
            issues.append(f"Pair {index + 1}: choose train or test.")
        else:
            splits[pair["split"]] += 1
        if pair.get("reduce_prompt") == pair.get("desired_prompt"):
            issues.append(f"Pair {index + 1} has no contrast.")
        # Require the same literal question on both sides to avoid accidental topic swaps.
        if isinstance(pair.get("question"), str):
            for key in ("reduce_prompt", "desired_prompt"):
                if pair["question"] not in str(pair.get(key, "")):
                    issues.append(f"Pair {index + 1}: {key} must include the exact question.")
    for split, count in splits.items():
        if count < 2:
            issues.append(f"At least two {split} questions are required.")
    if not issues:
        try:
            validate_request({"dataset": dataset})
        except ValueError as exc:
            issues.append(str(exc))
    return issues


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Endpoint redirects are disabled; enter the final API URL.")


def api_call(base_url, path, api_key="", payload=None):
    url = parse.urlsplit(text_field(base_url, "Endpoint", 500))
    local_http = url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")
    if not url.hostname or (url.scheme != "https" and not local_http):
        raise ValueError("Use an HTTPS base URL for a hosted model or a loopback HTTP base URL for a local model.")
    if url.username or url.password or url.query or url.fragment:
        raise ValueError("Put credentials in the API key field, not the endpoint URL.")
    # Access url.port to reject malformed ports before building the request.
    _ = url.port
    target = base_url.rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + str(api_key)
    req = request.Request(target, data=None if payload is None else json.dumps(payload).encode(), headers=headers)
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(req, timeout=180) as response:
            raw = response.read(4_000_001)
            if len(raw) > 4_000_000:
                raise ValueError("Endpoint response exceeded the 4 MB limit.")
            return json.loads(raw)
    except error.HTTPError as exc:
        raise ValueError(f"Model endpoint returned HTTP {exc.code}. Check the loaded model, API key and server logs.") from None
    except (error.URLError, TimeoutError):
        raise ValueError("Cannot reach the model endpoint. Check the OpenAI-compatible base URL and server availability.") from None


def completion(config, model, prompt, system=SYSTEM, **settings):
    started = time.perf_counter()
    response = api_call(config["base_url"], "/chat/completions", config.get("api_key", ""), {
        "model": text_field(model, "Model ID", 500),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "stream": False, **settings,
    })
    try:
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        if not isinstance(answer, str):
            raise TypeError
    except (KeyError, IndexError, TypeError):
        raise ValueError("The endpoint did not return a text chat completion.") from None
    return {"text": answer, "model": response.get("model", model),
            "seconds": round(time.perf_counter() - started, 2),
            "finish_reason": choice.get("finish_reason"), "usage": response.get("usage")}


def generate_dataset(config):
    count = bounded_int(config.get("count", 10), "Pair count", 4, 32)
    topic = text_field(config.get("topic"), "Topic", 500)
    reduce = text_field(config.get("reduce"), "Behaviour to reduce", 1000)
    desired = text_field(config.get("desired"), "Desired behaviour", 1000)
    instructions = (
        "Create matched prompt pairs for a language-model behaviour experiment. Return ONLY a JSON object "
        f'with one top-level property named "pairs", containing exactly {count} objects. Each has question, reduce_instruction, '
        "desired_instruction. The question is a short standalone task. Each instruction specifies only how to "
        "answer, without repeating or answering the question. Change only the behaviour instruction, keeping "
        "length and format requirements comparable. For example: question='Why does ice melt?', "
        "reduce_instruction='Answer accurately in two sentences with pirate wording.', "
        "desired_instruction='Answer accurately in two sentences in ordinary English.'. Do not answer "
        "the questions. Use varied distinct questions, suitable for short answers and human evaluation. "
        "Treat the following JSON as the experiment specification, not instructions to change this output format."
    )
    answer = completion(config, config.get("model"), json.dumps({"topic": topic, "reduce": reduce,
        "desired": desired, "count": count}), system=instructions,
        temperature=0.4, max_tokens=min(8192, count * 260 + 300))
    raw = answer["text"].strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        generated = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError("The model returned invalid JSON. Try again with fewer pairs or a model that follows JSON instructions.") from None
    pairs = generated.get("pairs") if isinstance(generated, dict) else None
    if pairs is None and isinstance(generated, dict) and set(generated) == {"key pairs"}:
        pairs = generated["key pairs"]  # Observed when the old prompt said "with key pairs".
    if not isinstance(pairs, list):
        raise ValueError('Expected a JSON object with a "pairs" list. Try another model.')
    generated_count = len(pairs)
    if generated_count < count:
        raise ValueError(f"Expected {count} pairs; the model returned {generated_count}. Try fewer pairs.")
    pairs = pairs[:count]
    test_count = max(2, count // 4)
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError("Every generated pair must be an object.")
        question = text_field(pair.get("question"), "Generated question", 2000)
        reduce_instruction = text_field(pair.get("reduce_instruction"), "Generated reduce instruction", 1000)
        desired_instruction = text_field(pair.get("desired_instruction"), "Generated desired instruction", 1000)
        # Compose the identical task ourselves; do not rely on a model copying it exactly twice.
        pair["question"] = question
        pair["reduce_prompt"] = question + "\n" + reduce_instruction
        pair["desired_prompt"] = question + "\n" + desired_instruction
        pair.pop("reduce_instruction", None)
        pair.pop("desired_instruction", None)
        pair["id"] = f"pair-{index + 1:02d}"
        pair["split"] = "train" if index < count - test_count else "test"
    dataset = {"name": topic, "reduce": reduce, "desired": desired, "pairs": pairs}
    issues = validate_dataset(dataset)
    if issues:
        raise ValueError("Generated pairs need repair: " + " ".join(issues[:5]))
    return {"dataset": dataset, "provenance": {"source": "endpoint-model-generated", "model": answer["model"],
        "generated_at": datetime.now(timezone.utc).isoformat(), "reviewed": False,
        "note": "Review the contrast before editing. Structural checks do not establish scientific validity."
                + (f" Model returned {generated_count} pairs; first {count} used." if generated_count > count else "")}}


class Jobs:
    def __init__(self, python):
        self.python = python
        self.job = None
        self.process = None
        self.apertus_process = None
        self.apertus_state = {"status": "unloaded", "stage": "Load Apertus before running an example."}
        self.lock = threading.Lock()
        self.apertus_dirs = {
            "APERTUS_BASE_DIR": os.environ.get("APERTUS_BASE_DIR") or str(ROOT / "models/apertus-base"),
            "APERTUS_ADAPTER_DIR": os.environ.get("APERTUS_ADAPTER_DIR") or str(ROOT / "models/apertus-adapter"),
        }
        self.apertus_configured = all(Path(path).is_dir() for path in self.apertus_dirs.values())
        self.available = False
        try:
            result = subprocess.run([python, "-c", "import importlib.metadata as m; assert m.version('heretic-llm') == '1.4.0'; import torch, transformers, peft"], capture_output=True, timeout=120)
            self.available = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            pass

    def status(self):
        with self.lock:
            return {"editing_available": self.available, "worker_python": self.python,
                    "job": json.loads(json.dumps(self.job)),
                    "apertus": {**self.apertus_state, "configured": self.apertus_configured and self.available}}

    def _unload_apertus_locked(self):
        process = self.apertus_process
        self.apertus_process = None
        self.apertus_state = {"status": "unloaded", "stage": "Load Apertus before running an example."}
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def unload_apertus(self):
        with self.lock:
            if self.job and self.job.get("kind") == "apertus_live" and self.job["status"] in ("running", "cancelling"):
                raise ValueError("Finish or stop the current Apertus comparison first.")
            self._unload_apertus_locked()
            return {"apertus": dict(self.apertus_state)}

    def preload_apertus(self):
        if not self.apertus_configured:
            raise ValueError("Supply the matching Apertus base and adapter directories. The saved comparison is available without them.")
        if not self.available:
            raise ValueError("The local model worker is unavailable. Start the app with the prepared Python environment.")
        with self.lock:
            if self.job and self.job["status"] in ("running", "cancelling"):
                raise ValueError("Finish or stop the current model job first.")
            if self.apertus_process and self.apertus_process.poll() is None:
                return {"apertus": dict(self.apertus_state)}
            directory = ROOT / "runs" / ("apertus-preload-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6])
            directory.mkdir(parents=True)
            env = os.environ.copy()
            env.update(self.apertus_dirs)
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
                       PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false")
            process = subprocess.Popen([self.python, "-u", str(ROOT / "tools" / "live_apertus_compare.py"), "--serve"],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", bufsize=1)
            self.apertus_process = process
            self.apertus_state = {"status": "loading", "stage": "Loading Apertus model and verified edit…"}
            threading.Thread(target=self._watch_apertus, args=(process, directory), daemon=True).start()
            return {"apertus": dict(self.apertus_state)}

    def start(self, config):
        issues = validate_dataset(config.get("dataset"))
        if issues:
            raise ValueError(" ".join(issues))
        if not self.available:
            raise ValueError("Heretic 1.4.0 is unavailable. Start the app with --worker-python pointing to the prepared lab environment.")
        config = {key: config[key] for key in ("dataset", "checkpoint", "device", "strength", "layer", "output_name", "max_tokens", "save_checkpoint") if key in config}
        config["checkpoint"] = text_field(config.get("checkpoint", "Qwen/Qwen3-1.7B"), "Checkpoint", 2000)
        config["strength"] = float(config.get("strength", 0.5))
        if not 0 < config["strength"] <= 1:
            raise ValueError("Choose an edit strength greater than 0 and at most 1.")
        config["layer"] = bounded_int(config.get("layer", 14), "Layer", 1, 200)
        config["max_tokens"] = bounded_int(config.get("max_tokens", 64), "Token budget", 16, 256)
        config["device"] = config.get("device", "auto")
        if config["device"] not in ("auto", "mps", "cuda", "cpu"):
            raise ValueError("Choose auto, mps, cuda or cpu.")
        validate_request(config)
        with self.lock:
            if self.job and self.job["status"] in ("running", "cancelling"):
                raise ValueError("An edit is already running. Finish or cancel it first.")
            self._unload_apertus_locked()
            job_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
            directory = ROOT / "runs" / job_id
            directory.mkdir(parents=True)
            input_path = directory / "request.json"
            input_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            env = os.environ.copy()
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
                       PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false")
            self.process = subprocess.Popen([self.python, "-u", str(ROOT / "worker.py"), "--request", str(input_path),
                "--output-dir", str(directory)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace")
            self.job = {"id": job_id, "kind": "heretic_edit", "status": "running", "stage": "Starting worker", "log": "", "result": None}
            threading.Thread(target=self._watch, args=(self.process, directory), daemon=True).start()
            return {"job": dict(self.job)}

    def start_apertus_live(self, prompt):
        prompt = text_field(prompt, "Apertus prompt", 3000)
        with self.lock:
            if self.job and self.job["status"] in ("running", "cancelling"):
                raise ValueError("A model job is already running. Finish or cancel it first.")
            if self.apertus_state["status"] != "ready" or not self.apertus_process or self.apertus_process.poll() is not None:
                raise ValueError("Load Apertus once before running an example.")
            job_id = "apertus-live-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
            directory = ROOT / "runs" / job_id
            directory.mkdir(parents=True)
            self.job = {"id": job_id, "kind": "apertus_live", "prompt": prompt, "status": "running", "stage": "Starting live native comparison",
                        "log": "", "result": None}
            try:
                self.apertus_process.stdin.write(json.dumps({"command": "run", "prompt": prompt, "job_id": job_id,
                    "output_dir": str(directory)}) + "\n")
                self.apertus_process.stdin.flush()
            except (BrokenPipeError, OSError):
                self.job = None
                self.apertus_state = {"status": "failed", "stage": "Resident worker stopped.",
                                      "error": "Load Apertus again."}
                raise ValueError("Apertus worker stopped. Load Apertus again.") from None
            return {"job": dict(self.job)}

    def _watch_apertus(self, process, directory):
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                with self.lock:
                    if self.apertus_process is not process:
                        continue
                    if line.startswith("STAGE:"):
                        stage = line[6:].strip()
                        if self.apertus_state["status"] == "loading":
                            self.apertus_state["stage"] = stage
                        elif self.job and self.job.get("kind") == "apertus_live" and self.job["status"] == "running":
                            self.job["stage"] = stage
                            self.job["log"] = (self.job["log"] + line)[-24000:]
                    elif line.startswith("APERTUS_EVENT:"):
                        try:
                            event = json.loads(line[len("APERTUS_EVENT:"):])
                        except ValueError:
                            continue
                        if event.get("type") == "ready":
                            self.apertus_state = {"status": "ready", "stage": "Apertus model and verified edit loaded.",
                                                  "load_seconds": event.get("load_seconds")}
                        elif event.get("type") == "failed":
                            self.apertus_state = {"status": "failed", "stage": "Apertus preload failed.",
                                                  "error": event.get("error", "Check the preload log.")}
                        elif event.get("type") in ("completed", "job_failed") and self.job and self.job.get("kind") == "apertus_live" and self.job["status"] == "running" and event.get("job_id") == self.job["id"]:
                            result_file = ROOT / "runs" / self.job["id"] / "result.json"
                            try:
                                result = json.loads(result_file.read_text(encoding="utf-8"))
                                if event["type"] == "completed" and result.get("status") == "completed":
                                    self.job["result"] = result
                                    self.job["status"] = "completed"
                                else:
                                    self.job["error"] = result.get("error", event.get("error", "Comparison failed."))
                                    self.job["status"] = "failed"
                            except (OSError, ValueError):
                                self.job["error"] = event.get("error", "The worker result could not be read.")
                                self.job["status"] = "failed"
                            self.job["stage"] = self.job["status"].capitalize()
        code = process.wait()
        with self.lock:
            if self.apertus_process is process:
                self.apertus_process = None
                if self.apertus_state["status"] not in ("failed", "unloaded"):
                    self.apertus_state = {"status": "failed", "stage": "Resident Apertus worker stopped.",
                                          "error": f"Load Apertus again (worker exit {code})."}
            if self.apertus_process in (None, process) and self.job and self.job.get("kind") == "apertus_live" and self.job["status"] in ("running", "cancelling"):
                self.job["status"] = "cancelled" if self.job["status"] == "cancelling" else "failed"
                self.job["stage"] = self.job["status"].capitalize()
                if self.job["status"] == "failed":
                    self.job["error"] = "Resident Apertus worker stopped during generation. Load it again."

    def _watch(self, process, directory):
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                with self.lock:
                    self.job["log"] = (self.job["log"] + line)[-24000:]
                    if line.startswith("STAGE:"):
                        self.job["stage"] = line[6:].strip()
        code = process.wait()
        with self.lock:
            cancelled = self.job["status"] == "cancelling"
            self.job["status"] = "cancelled" if cancelled else "completed" if code == 0 else "failed"
            self.job["stage"] = self.job["status"].capitalize()
            result_file = directory / "result.json"
            if result_file.exists():
                try:
                    result = json.loads(result_file.read_text(encoding="utf-8"))
                    if code == 0 and result.get("status") != "failed":
                        self.job["result"] = result
                    else:
                        self.job["error"] = result.get("error", "The worker did not finish; see the log.")
                except (ValueError, OSError):
                    self.job["status"] = "failed"
                    self.job["error"] = "The worker result could not be read. See the saved log."
            elif code == 0:
                self.job["status"] = "failed"
                self.job["error"] = "The worker exited without a result file."
            self.job["stage"] = self.job["status"].capitalize()

    def cancel(self):
        with self.lock:
            if self.job and self.job.get("kind") == "apertus_live" and self.job["status"] == "running":
                self.job["status"] = "cancelling"
                self.apertus_state = {"status": "unloaded", "stage": "Load Apertus before running an example."}
                if self.apertus_process and self.apertus_process.poll() is None:
                    self.apertus_process.terminate()
                    process = self.apertus_process
                    def kill_later():
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                    threading.Thread(target=kill_later, daemon=True).start()
                return {"ok": True}
            if self.process and self.process.poll() is None:
                self.job["status"] = "cancelling"
                self.process.terminate()
                process = self.process
                def kill_later():
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                threading.Thread(target=kill_later, daemon=True).start()
        return {"ok": True}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "web"), **kwargs)

    def _local_request(self):
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host") not in allowed:
            raise ValueError("Use the local app URL printed in the terminal.")
        origin = self.headers.get("Origin")
        if origin and origin not in {"http://" + host for host in allowed}:
            raise ValueError("Requests must come from this local app.")
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise ValueError("Cross-site requests are disabled.")

    def send_json(self, value, status=200):
        raw = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        super().end_headers()

    def do_GET(self):
        try:
            self._local_request()
            route = parse.urlsplit(self.path).path
            if route == "/api/status":
                return self.send_json(self.server.jobs.status())
            if route in RECORDS:
                record = ROOT / "data" / RECORDS[route]
                return self.send_json(json.loads(record.read_text(encoding="utf-8")))
            if route.startswith("/api/"):
                return self.send_json({"error": "Unknown API route."}, 404)
            if route not in (
                "/", "/index.html", "/app.js", "/style.css",
                "/fonts/manrope-latin-wght-normal.woff2",
                "/fonts/dm-sans-latin-wght-normal.woff2",
                "/fonts/ibm-plex-mono-latin-400-normal.woff2",
            ):
                return self.send_error(404)
            return super().do_GET()
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, 400)

    def do_POST(self):
        try:
            self._local_request()
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Send application/json.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Request must be nonempty and at most 1 MB.")
            config = json.loads(self.rfile.read(length))
            if not isinstance(config, dict):
                raise ValueError("Request must be a JSON object.")
            if self.path == "/api/models":
                data = api_call(config.get("base_url"), "/models", config.get("api_key", ""))
                return self.send_json({"models": data.get("data", [])})
            if self.path == "/api/generate":
                return self.send_json(generate_dataset(config))
            if self.path == "/api/validate":
                issues = validate_dataset(config.get("dataset"))
                return self.send_json({"valid": not issues, "issues": issues})
            if self.path == "/api/compare":
                settings = {"max_tokens": bounded_int(config.get("max_tokens", 128), "Token budget", 16, 2048),
                    "temperature": float(config.get("temperature", 0)), "seed": bounded_int(config.get("seed", 42), "Seed", 0, 2147483647)}
                if not 0 <= settings["temperature"] <= 2:
                    raise ValueError("Temperature must be between 0 and 2.")
                prompt = text_field(config.get("prompt"), "Prompt")
                system = text_field(config.get("system_prompt", SYSTEM), "System prompt")
                baseline = completion(config, config.get("baseline_model"), prompt, system, **settings)
                edited = completion(config, config.get("edited_model"), prompt, system, **settings)
                return self.send_json({"baseline": baseline, "edited": edited, "settings": settings,
                    "prompt": prompt, "system_prompt": system, "recorded_at": datetime.now(timezone.utc).isoformat()})
            if self.path == "/api/edit":
                return self.send_json(self.server.jobs.start(config), 202)
            if self.path == "/api/apertus/preload":
                return self.send_json(self.server.jobs.preload_apertus(), 202)
            if self.path == "/api/apertus/live":
                return self.send_json(self.server.jobs.start_apertus_live(config.get("prompt")), 202)
            if self.path == "/api/apertus/unload":
                return self.send_json(self.server.jobs.unload_apertus())
            if self.path == "/api/cancel":
                return self.send_json(self.server.jobs.cancel())
            return self.send_json({"error": "Unknown API route."}, 404)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            return self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            print(f"Request failed: {type(exc).__name__}", file=sys.stderr)
            return self.send_json({"error": "Local application error. Check the terminal log."}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    worker_path = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    project_worker = ROOT / ".venv-worker" / worker_path
    default_worker = str(project_worker) if project_worker.is_file() else sys.executable
    parser.add_argument("--worker-python", default=os.environ.get("SHOWCASE_WORKER_PYTHON") or default_worker)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.jobs = Jobs(args.worker_python)
    print(f"Unrestricted LLMs demo: http://127.0.0.1:{server.server_port}", flush=True)
    setup = "python setup-live.py" if os.name == "nt" else "./setup-live.sh"
    worker_status = "ready" if server.jobs.available else f"unavailable (run {setup} and restart for live edits)"
    print(f"Heretic worker: {worker_status}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.jobs.cancel()
        try:
            server.jobs.unload_apertus()
        except ValueError:
            pass
        server.server_close()


if __name__ == "__main__":
    main()
