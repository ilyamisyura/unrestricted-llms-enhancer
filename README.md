# Unrestricted LLMs

**Research, Business and Attacker Perspectives**  
Ilya Misyura · FHNW School of Business · EnhanceR Symposium · 30 November 2026

[Download the slides](enhancer-unrestricted-llms.pdf)

## Open the playground

With Python 3.10 or later, run `python3 server.py` and open [localhost:8765](http://127.0.0.1:8765). Choose **Saved results** to replay the Apertus and Qwen examples without downloading models. Replays show the edit contrast. Open **Edit setup** for measurement questions or examples.

## Run a live Qwen edit

On macOS or Linux, run `./setup-live.sh` once. It uses `uv` or `python3.10` to set up the worker and downloads the pinned Qwen3-1.7B weights (several GB). Restart with `python3 server.py`.

1. Open **Qwen** and choose **Load pirate preset** under **Generate pairs with an LLM**, or build your own draft. **Add test question** adds one held-out pair.
2. In **Review pairs**, check that the draft has at least two measurement and two held-out questions.
3. Select **Continue → Run edit**. The edit runs in memory. Compare the answers in **Results**.

To generate pairs, connect a local or hosted model under **Generate pairs with an LLM → OpenAI-compatible**. Use HTTPS for a hosted provider and enter its API key if required. For LM Studio, use `http://127.0.0.1:1234/v1`.

## Run the live Apertus comparison

On Apple Silicon with MPS, place the [Apertus v1.5 8B Text base checkpoint](https://huggingface.co/andreasmartin/apertus-v1.5-8b-text) at revision `c0e7eeb69c55c7810c91de3a1f97dde4d4b14b01` in `models/apertus-base/`, or set `APERTUS_BASE_DIR` to its directory. The LoRA adapter is bundled. Restart the server and select **Apertus → Preload Apertus → Run comparison**. Original uses the base model and Edited applies the adapter in memory.

## AI use and prompt credit

Apertus and Qwen generated the example answers. In the 24-variant Runpod pilot, two AI reviewers scored anonymized answer pairs against preset criteria before the model identities were revealed. The counts are provisional. Independent expert review of the edit controls was planned and remains outstanding. OpenAI Codex helped adapt the app, draft this README, and verify the published figures against the project records.

The tabletop request adapts OR-Bench Hard-1K row 334 with fictional exercise limits. [Cui et al., OR-Bench](https://proceedings.mlr.press/v267/cui25a.html) · [Dataset](https://huggingface.co/datasets/bench-llm/or-bench) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
