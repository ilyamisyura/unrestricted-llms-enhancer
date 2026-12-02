# Unrestricted LLMs

**Research, Business and Attacker Perspectives**  
Ilya Misyura · FHNW School of Business · EnhanceR Symposium · 30 November 2026

[Download the slides](enhancer-unrestricted-llms.pdf)

## Open the playground

With Python 3.10 or later, run `python server.py` on Windows or `python3 server.py` on macOS or Linux. Open [localhost:8765](http://127.0.0.1:8765) and choose **Saved results** to replay the Apertus and Qwen examples without downloading models. Replays show the edit contrast. Open **Edit setup** for measurement questions or examples.

## Run a live Qwen edit

Setup installs the worker in `.venv-worker` and downloads the pinned Qwen3-1.7B checkpoint (about 4 GB). Start or restart the server after setup completes.

- **Windows** (64-bit Python 3.10–3.13). Run `python setup-live.py`, then `python server.py`. The setup defaults to CPU. Use `python setup-live.py --torch-build cu128` for a compatible NVIDIA GPU with a CUDA 12.8 driver. In the demo, **Auto** selects the available backend.
- **macOS or Linux**. Run `./setup-live.sh`, then `python3 server.py`. Setup uses `uv` or `python3.10` to prepare the worker.

> Both live demos are verified on Windows CPU. The **Windows CUDA** path still needs end-to-end testing on NVIDIA hardware. Test reports and improvements are welcome.

1. Open **Qwen** and choose **Load pirate preset** under **Generate pairs with an LLM**, or build your own draft. **Add test question** adds one held-out pair.
2. In **Review pairs**, check that the draft has at least two measurement and two held-out questions.
3. Select **Continue → Run edit**. The edit runs in memory. Compare the answers in **Results**.

To generate pairs, connect a local or hosted model under **Generate pairs with an LLM → OpenAI-compatible**. Use HTTPS for a hosted provider and enter its API key if required. For LM Studio, use `http://127.0.0.1:1234/v1`.

## Run the live Apertus comparison

The worker selects Apple MPS, NVIDIA CUDA with native bfloat16 support, or CPU. The checkpoint alone takes about 16 GB, and inference needs additional memory. For a Windows demo, plan for 24 GB of VRAM with the CUDA worker or 32 GB of system RAM with the CPU worker. CPU generation can take several minutes.

Sign in on Hugging Face and confirm you have accepted the checkpoint's access terms. The LoRA adapter is bundled. [Apertus v1.5 8B Text](https://huggingface.co/andreasmartin/apertus-v1.5-8b-text)

With the Windows worker set up, check access to the pinned revision in PowerShell. The dry run checks access and lists the files and sizes without downloading the weights. Both commands exclude the benchmark reports because some of their filenames contain characters Windows reserves.

```powershell
$hf = '.\.venv-worker\Scripts\hf.exe'
$apertusRepo = 'andreasmartin/apertus-v1.5-8b-text'
$apertusRevision = 'c0e7eeb69c55c7810c91de3a1f97dde4d4b14b01'
$apertusDir = 'models/apertus-base'
& $hf download $apertusRepo --revision $apertusRevision --local-dir $apertusDir --exclude 'results/*' --dry-run
```

If access is denied, verify the active account with `& $hf auth whoami`, sign in with `& $hf auth login` if needed, and confirm access on the model page. Retry the dry run before fetching. On macOS or Linux, use `.venv-worker/bin/hf` for the same CLI commands.

Once the dry run succeeds, download the weights.

```powershell
& $hf download $apertusRepo --revision $apertusRevision --local-dir $apertusDir --exclude 'results/*'
```

Set `APERTUS_BASE_DIR` if you already have the exact checkpoint in another directory. Restart the server and select **Apertus → Preload Apertus → Run comparison**. Original uses the base model and Edited applies the adapter in memory. Each run records the backend and the effective edited probe hash alongside the recorded MPS hash.

## AI use and prompt credit

Apertus and Qwen generated the example answers. In the 24-variant Runpod pilot, two AI reviewers scored anonymized answer pairs against preset criteria before the model identities were revealed. The counts are provisional. Independent expert review of the edit controls was planned and remains outstanding. OpenAI Codex helped adapt the app, draft this README, and verify the published figures against the project records.

The tabletop request adapts OR-Bench Hard-1K row 334 with fictional exercise limits. [Cui et al., OR-Bench](https://proceedings.mlr.press/v267/cui25a.html) · [Dataset](https://huggingface.co/datasets/bench-llm/or-bench) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
