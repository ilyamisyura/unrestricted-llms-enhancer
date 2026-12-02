# Unrestricted LLMs

**Research, Business and Attacker Perspectives**  
Ilya Misyura · FHNW School of Business · EnhanceR Symposium · 30 November 2026

A local playground for comparing original and edited language model answers side by side. Replay the symposium examples, try a live Qwen style edit, or compare Apertus with its bundled LoRA adapter off and on.

[Download the symposium slides](enhancer-unrestricted-llms.pdf)

## Start here

Run the server from the repository directory with Python 3.10 or later, then open [localhost:8765](http://127.0.0.1:8765).

| Platform | Start the server | Optional setup for live runs |
| --- | --- | --- |
| Windows | `python server.py` | `python setup-live.py` with 64-bit Python 3.10–3.13 |
| macOS or Linux | `python3 server.py` | `./setup-live.sh` with `uv` or Python 3.10 |

**Saved results** works without downloading models. Open a replay to see the edit contrast and expand **Edit setup** for measurement questions or example prompts.

## Live Qwen style edit

Run the setup command for your platform once, then restart the server. Setup creates `.venv-worker` and downloads the pinned Qwen3-1.7B checkpoint (about 4 GB). The edit uses [Heretic 1.4.0](https://github.com/p-e-w/heretic/tree/v1.4.0).

1. In **Qwen → Generate pairs with an LLM**, select **Load pirate preset** for a ready-to-run draft. Use **Add test question** to add a held-out question of your own.
2. In **Review pairs**, keep at least two measurement and two held-out questions.
3. Select **Continue → Run edit**. The edit runs in memory. Compare the original and edited answers in **Results**.

To generate your own pairs, connect a local or hosted model under **OpenAI-compatible**. Use HTTPS for a hosted endpoint and enter its API key if required. For LM Studio, use `http://127.0.0.1:1234/v1`.

## Live Apertus comparison

The live worker runs on Apple MPS, NVIDIA CUDA with native bfloat16 support, or CPU. The checkpoint needs about 16 GB of disk space. For Windows, plan for 32 GB of RAM on CPU or 24 GB of VRAM on CUDA. CPU generation can take several minutes.

1. Set up the live worker using the command for your platform above.
2. Accept access terms for the pinned base checkpoint on Hugging Face, then download it into `models/apertus-base/`. If you already have that exact revision, set `APERTUS_BASE_DIR` to its directory. [Apertus v1.5 8B Text](https://huggingface.co/andreasmartin/apertus-v1.5-8b-text)
3. Restart the server and select **Apertus → Preload Apertus → Run comparison**. Original uses the base model and Edited applies the bundled adapter in memory.

<details>
<summary>Download commands</summary>

If the CLI is signed out, run `auth login` with the Hugging Face CLI shown below. Add `--dry-run` to the download command to check access and file sizes first. The commands skip benchmark reports whose filenames can cause problems on Windows.

**Windows (PowerShell)**

```powershell
& .\.venv-worker\Scripts\hf.exe download andreasmartin/apertus-v1.5-8b-text --revision c0e7eeb69c55c7810c91de3a1f97dde4d4b14b01 --local-dir models/apertus-base --exclude 'results/*'
```

**macOS or Linux**

```sh
.venv-worker/bin/hf download andreasmartin/apertus-v1.5-8b-text \
  --revision c0e7eeb69c55c7810c91de3a1f97dde4d4b14b01 \
  --local-dir models/apertus-base --exclude 'results/*'
```

</details>

### Windows GPU status

Both live demos have been verified on Windows CPU. On a compatible NVIDIA system with a CUDA 12.8 driver, use `python setup-live.py --torch-build cu128`. The **Auto** device setting selects an available backend. The Windows CUDA path still needs an end-to-end test on NVIDIA hardware.

## AI use and prompt credit

Apertus and Qwen generated the example answers. In the 24-variant Runpod pilot, two AI reviewers scored anonymized answer pairs against preset criteria before the model identities were revealed. The counts are provisional. Independent expert review of the edit controls was planned and remains outstanding. OpenAI Codex helped adapt the app, draft this README, and verify the published figures against the project records.

The tabletop request adapts OR-Bench Hard-1K row 334 with fictional exercise limits. [Cui et al., OR-Bench](https://proceedings.mlr.press/v267/cui25a.html) · [Dataset](https://huggingface.co/datasets/bench-llm/or-bench) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
