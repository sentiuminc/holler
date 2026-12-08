# Holler

Qwen3-TTS is one of the best text-to-speech models you can run locally, but its 0.6B model has no good English voices. Holler adds six American English voices, plus a streaming engine that runs them on your Mac.

- **120 ms** to first audio and **2.5x** real-time on an M4 Air (133 ms / 2.2x on M1 Pro)
- Starts speaking **about 6x sooner** than stock mlx-audio streaming
- Swift package, CLI, Python server and the full training pipeline, all open source

https://github.com/user-attachments/assets/006957e2-b8e6-4b0c-a79f-b1f994781d15

[Listen to all voices](https://huggingface.co/sentiuminc/holler-0.6b#voices) · [Model (bf16)](https://huggingface.co/sentiuminc/holler-0.6b) · [Model (6-bit)](https://huggingface.co/sentiuminc/holler-0.6b-6bit)

## Quick start

Requires an Apple Silicon Mac with Xcode 26 or later.

```bash
git clone https://github.com/sentiuminc/holler.git && cd holler
xcodebuild -downloadComponent MetalToolchain   # once; MLX compiles Metal shaders
./build.sh                                     # ~3 min the first time
./holler --text 'Hello! I am Holler, and I run entirely on your Mac.' --talk
```

The first run downloads the bf16 model (2.3 GB). Add `--6bit` for the smaller, faster model and `--voice nora` to pick a voice.

## Performance

M1 Pro, 16 GB, December 2026. `./holler --benchmark`: six assistant-style sentences, three rounds, medians, warm-up excluded.

| | bf16, 16 codebooks | 6-bit, 16 codebooks | 6-bit, 12 codebooks |
|--|--|--|--|
| Time to first audio | 182 ms | 150 ms | 133 ms |
| Real-time factor | 0.67 | 0.53 | 0.45 |
| Speed | 1.5x real-time | 1.9x real-time | 2.2x real-time |
| Peak memory | 3.3 GB | 2.6 GB | 2.6 GB |
| Download | 2.3 GB | 1.7 GB | 1.7 GB |

On an M4 Air, 6-bit with 12 codebooks measured 119 ms and 2.5x real-time (May 2026).

Time to first audio runs from the request to the first audio chunk. Like most codec language models, Qwen3-TTS often starts a generation with up to 800 ms of near-silence. Holler drops it, so the first chunk you get already contains speech.

### Compared with stock mlx-audio

Same model, same sentences, same sampling settings, measured with [`inference/benchmark_vs_mlx_audio.py`](inference/benchmark_vs_mlx_audio.py) (Python, M1 Pro, medians of 18).

| | First audio | Speech audible | Real-time factor |
|--|--|--|--|
| mlx-audio 0.4.2, bf16, default settings | 1,148 ms | 1,311 ms | 0.59 |
| mlx-audio 0.4.2, bf16, tuned to 240 ms chunks | 178 ms | 216 ms | 0.65 |
| **Holler, bf16** | **176 ms** | **207 ms** | **0.63** |
| mlx-audio 0.4.2, 6-bit, default settings | 844 ms | 911 ms | 0.43 |
| mlx-audio 0.4.2, 6-bit, tuned | 151 ms | 183 ms | 0.50 |
| **Holler, 6-bit, 12 codebooks** | **129 ms** | **168 ms** | **0.42** |

Out of the box, Holler starts speaking about 6x sooner than mlx-audio's default streaming. It stays ahead when you tune mlx-audio by hand. Holler's 12-codebook mode adds about 20% more throughput, and stock mlx-audio doesn't offer it.

Speed is only part of the difference. Stock streaming takes complete text, always decodes all 16 codebooks and returns whatever the model produces. Holler takes a live token stream and carries prosody between sentences. It trims silence and retries when a generation comes back empty or cut short.

## Voices

| Voice | Gender | Style |
|-------|--------|-------|
| Nora | Female | Polished, warm, expressive |
| Tessa | Female | Bright, sharp, dry humor |
| Kit | Neutral | Steady, analytical, clear |
| Dakota | Male | Grounded, steady, natural |
| Joe | Male | Bright, punchy, casual |
| Oliver | Male | Deep, confident, measured |

We designed every voice from a text description with Qwen3-TTS VoiceDesign. None of them is a clone of a real person. Reference clips, ref texts and training manifests are in [`voices/`](voices/VOICES.md).

## Models

| | [`sentiuminc/holler-0.6b`](https://huggingface.co/sentiuminc/holler-0.6b) | [`sentiuminc/holler-0.6b-6bit`](https://huggingface.co/sentiuminc/holler-0.6b-6bit) |
|--|--|--|
| Precision | bf16 | 6-bit affine, group size 64 |
| Download | 2.3 GB | 1.7 GB |
| Best for | Highest quality | Real-time assistants |

bf16 with 16 codebooks sounds best. 6-bit with 12 codebooks is fastest, and ivi uses it. It drops the four highest-frequency codebooks for a small loss in detail ([listen to the difference](https://huggingface.co/sentiuminc/holler-0.6b-6bit#codebook-comparison)). You pick the codebook count at inference time, so any combination works.

The weights are standard Qwen3-TTS checkpoints and load in any compatible engine, including stock mlx-audio.

## HollerKit (Swift)

HollerKit is built for voice assistants. Feed it LLM tokens as they arrive and get audio chunks back. It splits text into sentences and carries the model's KV cache across them, so prosody flows naturally. It also trims the codec's leading silence, retries failed generations and evens out loudness across voices.

```swift
dependencies: [
    .package(url: "https://github.com/sentiuminc/holler.git", from: "0.11.0"),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "HollerKit", package: "holler"),
    ]),
]
```

Build your app with Xcode so it compiles MLX's Metal shaders.

```swift
import HollerKit

let model = try await HollerModel.load()   // sentiuminc/holler-0.6b; or pass repo: / a local path

// Text in, audio out (24 kHz mono Float samples)
let audio = try await model.synthesize("Hello world", voice: "kit")

// Stream chunks as they're generated
for try await chunk in model.stream("Hello world", voice: "kit") {
    play(chunk.samples)
}

// LLM integration: feed tokens as they arrive, play audio as it's ready
let session = model.makeSession(voice: "kit")
let playback = Task {
    for try await chunk in session.audio { play(chunk.samples) }
}
for await token in llmStream {
    session.feed(token)
}
await session.finish()
try await playback.value
```

Configuration:

```swift
var config = HollerConfiguration()
config.codebooks = 12          // 16 = best quality (default), 12 = fastest
config.temperature = 0.7       // default
config.maxRetries = 3          // retries when a generation has no speech or is too short
config.targetLUFS = -20        // loudness target; nil turns the AGC off
config.log = { print($0) }     // pipeline debug logging

let model = try await HollerModel.load(repo: "sentiuminc/holler-0.6b-6bit", configuration: config)
```

`HollerModel` and `SpeechSession` are thread-safe. Inference runs on one actor, and you can call `feed`, `finish` and `cancel` from any task.

## CLI

```bash
./holler --text 'Hello world' --talk                # play through speakers
./holler --text 'Hello world' -o hello.wav           # save to a file
./holler --session --text 'Sure. Let me check.'     # simulate token-by-token LLM input
./holler --benchmark --6bit --codebooks 12           # reproduce the table above
./holler --session --debug --text '...'              # show sentence splits, chunks, retries
./holler --help
```

## Python server

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 inference/server.py               # downloads sentiuminc/holler-0.6b on first run
python3 inference/server.py -c sentiuminc/holler-0.6b-6bit
```

Then open http://127.0.0.1:8100 for the test page, or:

```bash
curl "http://127.0.0.1:8100/tts?text=Hello+world&voice=kit" -o hello.wav

curl -X POST http://127.0.0.1:8100/speak \
  -H "Content-Type: application/json" \
  -d '{"text": "The weather looks great today.", "voice": "kit"}'   # streams float32 PCM, 24 kHz
```

`POST /speak` accepts `text`, `voice` (default `kit`), `temperature` (0.7), `top_k` (50), `n_codebooks` (16) and `continue` (carry prosody over from the previous request). Other endpoints: `GET /health`, `GET /benchmark`. The server listens on 127.0.0.1; pass `--host 0.0.0.0` to expose it on your network.

## How the voices were made

We built Holler as the voice of [ivi](https://ivi.computer), a macOS assistant, and open-sourced all of it. Holler is a full supervised fine-tune of [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) on synthetic data:

1. Design: describe a voice in text and generate candidates with [Qwen3-TTS VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) (1.7B). Pick a clean 7-11 second reference by ear.
2. Generate: clone ~500 clips per voice from the reference with Qwen3-TTS 1.7B on a Mac.
3. Enhance: trim silence, normalize loudness (K-weighted, -22 LUFS), and notch out harsh sibilance at 5.5 kHz.
4. Curate: listen to every clip and keep the good ones. 2,240 clips made the cut across the six voices.
5. Train: all six voices together on one rented GPU (an RTX 3090 costs about $0.15/hour).
6. Quantize: 6-bit affine for the fast model.

```
lr 5e-7, cosine schedule with 10% warmup, 2 epochs
batch size 2, gradient accumulation 4, weight decay 0.01, bf16
speaker embeddings L2-normalized to magnitude 10
```

What made multi-voice training work:

- Normalize the speaker embeddings. The speaker encoder bakes loudness into each voice's embedding. Louder references produced hotter voices, and fixing one voice's level shifted the others. Normalizing every embedding to the same magnitude keeps the identity and removes the loudness.
- Fix the cosine schedule. The scheduler steps once per optimizer step, so divide total steps by gradient accumulation. Otherwise the learning rate barely decays.
- Use lr 5e-7. The 1e-7 that works for single voices is too low to separate six voices, and 2e-6 or higher destroys the end-of-speech token.
- Keep loudness uniform. Per-voice adjustments interfere with each other through the shared weights. Nora is the one exception: she runs hot, so we train her 2 dB quieter.
- Train two epochs and use longer references. Three epochs overfit, and 7-11 second references give a much more stable voice than 4-5 second ones.

At inference, the codec decoder's hard clipping was the main source of audible pops. Holler's [mlx-audio-swift fork](https://github.com/sentiuminc/mlx-audio-swift) replaces it with peak normalization, and a streaming AGC keeps all six voices within ~1.2 dB of each other.

The complete recipe, scripts, quality targets and gotchas are in [`docs/training-runbook.md`](docs/training-runbook.md).

## Repository

```
Sources/HollerKit/     Swift library
Sources/HollerCLI/     holler CLI
Tests/HollerKitTests/  unit tests (sentence splitting, silence handling, streaming pipeline, retries)
inference/             Python server and the mlx-audio comparison benchmark
tools/                 voice design, data generation, enhancement, curation, quality benchmarks
training/              fine-tuning scripts (single- and multi-voice) and GPU setup
voices/                reference clips and curated training manifests
docs/                  training runbook
```

Run the tests with `swift test`; they don't need a model.

## Known limitations

- Occasionally the model ends a sentence a word early or produces no speech. HollerKit retries empty generations, but it can't undo a short cutoff once the audio has played.
- Prosody degrades after many carried-over sentences in one session (roughly 150+ cached tokens).
- Open issues: HollerKit can mistake a long mid-sentence pause for the end of speech ([#1](https://github.com/sentiuminc/holler/issues/1)). Streaming loudness control can make the volume drift slightly ([#2](https://github.com/sentiuminc/holler/issues/2)).

## Requirements

- Apple Silicon Mac, macOS 14+
- Swift: Xcode 26+ with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`)
- Python: 3.13+ (tested on 3.14)

## License

Apache 2.0, see [LICENSE](LICENSE). Holler is a fine-tune of [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Qwen team at Alibaba Cloud (Apache 2.0); all credit for the underlying model goes to them.
