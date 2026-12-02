#!/usr/bin/env python3
"""Prepare the live Qwen worker on Windows."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from worker import MODEL_ID, MODEL_SPECS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-build", choices=("cpu", "cu128"), default="cpu",
                        help="Use cu128 for a compatible NVIDIA GPU (default: cpu).")
    args = parser.parse_args()
    if os.name != "nt" or not (3, 10) <= sys.version_info[:2] <= (3, 13) or sys.maxsize <= 2**32:
        parser.error("Use 64-bit Python 3.10–3.13 on Windows.")

    root = Path(__file__).resolve().parent
    venv = root / ".venv-worker"
    scripts = venv / "Scripts"
    python = scripts / "python.exe"
    if not python.is_file() or not (scripts / "pip.exe").is_file():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    pip = [str(python), "-m", "pip", "install"]
    build = args.torch_build
    subprocess.run([*pip, f"torch==2.9.1+{build}", "--index-url", f"https://download.pytorch.org/whl/{build}"], check=True)
    subprocess.run([*pip, "-r", str(root / "requirements-worker.txt")], check=True)
    subprocess.run([str(scripts / "hf.exe"), "download", MODEL_ID,
                    "--revision", MODEL_SPECS[MODEL_ID]["revision"]], check=True)
    print("Live Qwen demo ready. Start the app with python server.py.")


if __name__ == "__main__":
    main()
