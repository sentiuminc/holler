# Holler

Qwen3-TTS 0.6B fine-tune with 6 American English voices, plus a streaming inference engine for Apple Silicon (Swift package + CLI, and a Python HTTP server). Weights: `sentiuminc/holler-0.6b` (bf16, default) and `sentiuminc/holler-0.6b-6bit` on Hugging Face.

## Layout

- `Sources/HollerKit/`: Swift library. `HollerModel` (load, `stream`, `synthesize`, `makeSession`), `SpeechSession` (feed LLM text, get audio), `StreamingPipeline` (silence trim, abort, AGC), `SentenceBuffer`, `RetryController`, `InferenceActor` (owns the MLX model).
- `Sources/HollerCLI/`: `holler` CLI (`--text`, `--session`, `--benchmark`, `--talk`).
- `Tests/HollerKitTests/`: unit tests for everything that doesn't need a model.
- `inference/server.py`: Python server. `inference/benchmark_vs_mlx_audio.py`: comparison with stock mlx-audio.
- `tools/`, `training/`, `docs/training-runbook.md`: data pipeline and training. The runbook is the authoritative training reference.
- `voices/`: reference clips and curated training manifests for the 6 voices (`voices/VOICES.md`).

## Build and test

```bash
xcodebuild -downloadComponent MetalToolchain   # once per Xcode install
swift test                                     # unit tests, no model needed
./build.sh                                     # release CLI → ./holler (uses xcodebuild for Metal shaders)
./holler --text 'Hello' --talk                 # downloads the bf16 model on first run
```

Python: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

## Rules

- **Keep the HollerKit public API source-compatible.** The ivi app builds this package from a local path and uses `HollerModel.load(repo:)`, `model.configuration.log`, `makeSession`, `session.feed/finish/audio`.
- Defaults must match across Swift, CLI, Python server and README: bf16 model, 16 codebooks, temperature 0.7, voice `kit`.
- Swift and Python pipelines implement the same silence handling, retry and AGC logic. Change both together.
- Every performance number in the README must come from `./holler --benchmark` or `inference/benchmark_vs_mlx_audio.py`, with the machine and date stated.
- Never delete model checkpoints (`checkpoints/`, not in git) without asking.
- No credentials in the repo. `training/remote_setup.sh` reads R2 credentials from environment variables.

## Gotchas

- `mlx_audio.convert` doesn't copy `speech_tokenizer/` when quantizing. Copy it by hand (see the runbook).
- Qwen3-TTS emits 80-800 ms of near-silence before speech; `StreamingPipeline` trims it. Time-to-first-audio numbers depend on this.
- The Swift package depends on the `sentiuminc/mlx-audio-swift` fork (tag `0.31.3-holler.4`) for KV-cache carryover and decoder peak normalization.
- Session logs live in the parent ivi repo (`../logs/`), not here.
