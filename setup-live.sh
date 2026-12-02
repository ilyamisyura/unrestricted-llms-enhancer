#!/bin/sh
set -eu
cd "$(dirname "$0")"
worker=.venv-worker/bin/python
if command -v uv >/dev/null 2>&1; then
    if [ ! -x "$worker" ]; then uv venv --python 3.10 .venv-worker; fi
    uv pip install --python "$worker" torch==2.9.1 -r requirements-worker.txt
else
    if [ ! -x "$worker" ]; then python3.10 -m venv .venv-worker; fi
    "$worker" -m pip install torch==2.9.1 -r requirements-worker.txt
fi
.venv-worker/bin/hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
echo 'Live Qwen demo ready. Start the app with python3 server.py.'
