# Training runbook

How the Holler voices were made, and how to train new ones. Everything here is what produced the released model.

## Pipeline

| Step | Tool | Runs on |
|------|------|---------|
| 1. Design a voice | `tools/generate_voice_batch.py` (Qwen3-TTS VoiceDesign 1.7B) | Mac |
| 2. Generate ~500 training clips | `tools/generate_training_data.py`, `tools/generate_training_data_quotes.py` | Mac, ~25 min per voice on M1 Pro |
| 3. Enhance | `tools/enhance_clean.py` | Mac, seconds |
| 4. Curate by ear | `tools/curate_clips.py` | Mac |
| 5. Check quality | `tools/analyze_voice_quality.py` | Mac |
| 6. Build the training JSONL | `training/build_combined_jsonl.py` | Mac |
| 7. Train | `training/remote_setup.sh`, `training/remote_train_multivoice.sh` | CUDA GPU, 24 GB |
| 8. Quantize | `mlx_audio.convert` | Mac |
| 9. Evaluate | `tools/benchmark_quality.py` | Mac |

Two Python environments: `.venv` (`requirements.txt`, for generation and inference) and `.venv-enhance-audio` (`requirements-enhance.txt`, Python 3.13, for enhancement and analysis).

## Recipe

- **Base model:** `Qwen/Qwen3-TTS-12Hz-0.6B-Base`, full-model SFT.
- **Multi-voice (what shipped):** lr 5e-7 with cosine schedule and 10% warmup, 2 epochs, batch size 2, gradient accumulation 4, AdamW weight decay 0.01, bf16.
- **Single-voice:** lr 1e-7, otherwise the same. 1e-7 is too low for multi-voice; the model can't separate voices.
- **Cosine schedule:** `total_optimizer_steps = (steps_per_epoch × num_epochs) // grad_accum`. The scheduler steps once per optimizer step, not per batch. Without the division the schedule only covers ~25% of its curve and the learning rate barely decays.
- **Embedding normalization:** L2-normalize every ECAPA-TDNN speaker embedding to magnitude 10.0 before injection. The speaker encoder bakes loudness into the embedding; voices with louder references came out hotter, and loudness changes to one voice leaked into others through the shared weights. Normalizing keeps the direction (voice identity) and drops the magnitude (loudness).
- **Loudness:** all training clips and references at -22 LUFS, except Nora at -24. Nora's voice ran 3-4 dB hot even with normalized embeddings; training her 2 dB quieter brought her output within ~1 dB of the others. Don't use per-voice adjustments otherwise; they cause unpredictable cross-voice effects.
- **Epochs:** 2. Three overfits.
- **Weight decay:** 0.01. 0.05 flattened the voices' character.
- **Loss:** 12-14 at lr 5e-7 is normal. Much lower loss at a higher learning rate means overfitting, not quality.
- **Inference temperature:** 0.7. Training data was generated at 0.85; 0.6 makes speech sound rushed and flat.

### Rules that matter

- **Don't raise the learning rate.** 2e-6 and above destroys the EOS token: the model keeps generating until `max_new_tokens`.
- **EOS is the diagnostic.** If a short sentence runs to the token limit, the checkpoint is broken.
- **Check on the GPU with PyTorch first.** It's ground truth; MLX problems are separate from training problems.
- **Use full SFT, not LoRA.** LoRA only touches attention/MLP weights. A voice needs its speaker embedding slot in `codec_embedding` co-trained with the model, which LoRA never updates.
- **One code patch is required:** wrap `text_embedding` with `text_projection` in the forward pass (the 0.6B model's text embedding is 2048-dim, the codec embedding 1024-dim). Both training scripts include it.

### Multi-voice details (`training/sft_12hz_multivoice.py`)

- Each JSONL row has a `voice_name`; the script caches one speaker embedding per voice and writes each into its own slot. `spk_id` in the saved config maps voice names to slots.
- **Inject the cached embedding, not the live encoder output.** In mixed-voice batches the zero-padded reference mels corrupt the shorter voice's live embedding.
- **Pad reference mels on the time axis (dim 1).** Upstream `collate_fn` concatenates them and assumes equal lengths, which fails as soon as two voices have different reference lengths.
- **Slots:** 3000-3071 in `codec_embedding.weight` (3072 × 1024). Slots 0-2047 are codec tokens; never write there.
- Mixed-voice batches are fine (standard for multi-speaker TTS).

## 1. Design a voice

VoiceDesign turns a text description into a reference clip:

```python
from mlx_audio.tts import load
model = load("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit")
for result in model.generate_voice_design(
    text=TARGET_TEXT, instruct=description, language="english", temperature=0.9, stream=False
):
    chunks.append(result.audio)
```

`tools/generate_voice_batch.py` generates batches of candidates from randomized descriptions. Generate several rounds, narrow down by ear, pick one.

- VoiceDesign controls timbre, pitch and pace, **not accent**. Every Holler voice is American English for this reason.
- "Velvety", "smooth", "warm", "natural" produced cleaner male voices than "gravelly" or "rough" (about 40% vs 13% usable).
- Use an assistant-style target text for assistant voices; dramatic text makes voices sound like movie characters.

## 2. Prepare the reference clip

- **7-11 seconds.** Short references (4-5 s) give a vaguer embedding and a less stable voice.
- **Normalize it to the same LUFS as the training clips** with `enhance_clean.py`.
- **The reference text must match the audio exactly**, or clones break.
- **End the clip cleanly.** The cloner can echo the last words of the reference at the start of generated speech.

## 3. Generate training clips

```bash
.venv/bin/python tools/generate_training_data.py --voice <name> --ref-text "<exact transcript of ref.wav>"
```

Clones ~500 clips from `voices/<name>/ref.wav` with `Qwen3-TTS-12Hz-1.7B-Base-bf16` (full precision, not 8-bit) at temperature 0.85 (0.6 is monotone). Writes `voices/<name>/training-data/audio-original/` and `train.jsonl`. `generate_training_data_quotes.py` is a second text set with more emotional range. Don't append trailing silence; it hides early cutoffs.

## 4. Enhance

```bash
.venv-enhance-audio/bin/python tools/enhance_clean.py \
  --input voices/<name>/training-data/audio-original \
  --output voices/<name>/training-data/audio \
  --lufs -22
```

Trim silence → K-weighted LUFS normalization → IIR notch at 5.5 kHz to tame sibilance. That's all. Neural denoisers (DeepFilterNet, ClearVoice) added artifacts to already-clean synthetic audio, and cascading enhancers made it worse (see "Amplifying Artifacts with Speech Enhancement", arXiv:2506.11542).

## 5. Curate

```bash
.venv-enhance-audio/bin/python tools/curate_clips.py --voice <name>
```

A local web page for listening to every clip and keeping or rejecting it. Writes `train_curated.jsonl`. The shipped voices kept 331-414 of ~500 clips each. Listening catches prosody problems that metrics miss.

## 6. Check quality

```bash
.venv-enhance-audio/bin/python tools/analyze_voice_quality.py \
  --source voices/<name>/training-data/audio --label "<name>" --n 80
```

| Metric | Target | Why |
|--------|--------|-----|
| Peak | -4 to -1 dBFS | Headroom |
| Harshness (2-4 kHz) | < 2% | Predicts ear fatigue better than volume |
| Sibilance (4-10 kHz) | < 3% | Too much is tiring |
| Presence (1-5 kHz) | 8-20% | Too low is muffled, too high is sharp |
| HNR | > 14 dB | Clarity |
| DNSMOS overall | > 3.0 | General quality |

Harshness matters more than loudness: two of Qwen's built-in voices with similar peaks (-3.6 vs -3.1 dBFS) differ sharply in harshness (1.6% vs 5.7%), and only the harsh one is uncomfortable to listen to.

Voices with a high crest factor (> 17 dB, sharp transients) land 1-2 dB under the LUFS target because the peak ceiling clamps them. That's fine; the transients are part of the voice.

## 7. Train

**GPU:** 24 GB VRAM (tokenization peaks at ~23 GB; training itself uses ~10 GB), CUDA 12.x with bf16, NVIDIA driver ≥ 550 for the `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` image, 80 GB disk. An RTX 3090 on Vast.ai costs about $0.12-0.16/hour.

```bash
# On your Mac: build the combined JSONL from each voice's train_curated.jsonl
python training/build_combined_jsonl.py --voices kit dakota nora joe oliver tessa

# Upload voices/<name>/training-data/{audio/,ref.wav} and training/train_multivoice.jsonl
# to your bucket (layout in the header of remote_setup.sh), then on the instance:
bash remote_setup.sh                    # needs R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT
scp training/sft_12hz_multivoice.py <instance>:/workspace/
bash remote_train_multivoice.sh kit:3000 dakota:3001 nora:3002 joe:3003 oliver:3004 tessa:3005
```

`remote_setup.sh` installs torch 2.6, flash-attn 2.7.3 and qwen-tts, downloads the base model and tokenizer, and pulls the training data. If you keep a dependency cache (`instance-cache/` in the bucket), setup takes ~5-8 minutes instead of 15-25. Training takes about 5 minutes per 400 clips on an A100, 10-15 on a 3090.

Single voice: `bash remote_train.sh <voice>` with `training/sft_12hz.py`.

Before downloading, check the checkpoint with PyTorch on the GPU: voices sound distinct, EOS terminates, audio length tracks text length, peaks stay under 1.0.

## 8. Quantize

```python
from mlx_audio.convert import convert
convert(hf_path="checkpoints/<name>", mlx_path="checkpoints/<name>-6bit",
        quantize=True, q_bits=6, q_group_size=64, q_mode="affine")
```

**`mlx_audio.convert` does not copy `speech_tokenizer/`.** Without it the model decodes silence or fails with "Speech tokenizer not loaded". Copy the whole directory (`model.safetensors`, `config.json`, `configuration.json`, `preprocessor_config.json`) from any checkpoint; it's identical across all of them.

| Variant | Size | Result |
|---------|------|--------|
| affine 6-bit g64 | 1.1 GB* | Shipped. Very close to bf16. |
| affine 4-bit g64 | 960 MB* | Works, less presence. |
| affine 3-bit g64 | 893 MB* | Broken: EOS destroyed. |
| mxfp8 | 1.2 GB* | Worse than 6-bit despite more bits. |

\* Model weights only, without the 682 MB speech tokenizer. The codec and speaker embedding layers stay bf16.

## 9. Evaluate

```bash
.venv/bin/python tools/benchmark_quality.py -c checkpoints/<name> --raw --temperature 0.7 --label <name>
.venv/bin/python tools/benchmark_quality.py --compare out/holler-bench/<a> out/holler-bench/<b>
```

Generates paragraphs with the `holler` CLI and transcribes them with Whisper (word timestamps): word error rate, unnatural gaps, early cutoffs. `--raw` turns off retries and silence handling to measure the model itself.

## Inference audio pipeline

The codec decoder's `clip(wav, -1, 1)` caused audible distortion on hot voices: raw output can exceed 1.0 by up to 40%. It was the main source of pops, not chunk boundaries or quantization (pops also appeared in bf16 and did not line up with chunk boundaries).

1. **Peak normalization in the decoder** (in the [`sentiuminc/mlx-audio-swift`](https://github.com/sentiuminc/mlx-audio-swift) fork): any chunk peaking above 0.9 is scaled down as a whole. Quiet chunks pass through unchanged.
2. **Streaming AGC** (`StreamingPipeline.swift`, and the same in `inference/server.py`): per-chunk RMS gain toward -20 LUFS with 0.3 smoothing, max 4x boost, and a hard 0.9 peak ceiling. Brings all voices to within ~1.2 dB of each other.

## Technical notes

- Voice selection: voice name → `talker_config.spk_id` → slot → embedding injected at codec position 6.
- The speaker encoder (ECAPA-TDNN) is not trained; embedding norms are ~10.0-10.5 for good references.
- Qwen3-TTS (like most codec language models) emits ~80-800 ms of near-silence at the start of every generation. The training clips also had 25-212 ms of leading silence. Holler trims it at inference.

## Environment gotchas

- flash-attn 2.7.3 works with torch 2.6; 2.8.3 does not (ABI mismatch). Install `wheel` and `setuptools` first; it builds from source.
- `sdpa` attention is a fine fallback if flash-attn won't build.
- `prepare_data.py` needs the `sox` binary (apt).
- JSONL relative paths resolve from the working directory.
- Python buffers stdout over SSH: use `python -u` or `PYTHONUNBUFFERED=1` on remote runs.
- `generate_custom_voice()` returns a tensor, tuple or list depending on the qwen-tts version.

## Open questions

- Whether 30 voices in one checkpoint holds up (tested with 2 and 6).
- The minimum clip count per voice (50 trains cleanly; quality untested).
- Whether trimming leading silence from training clips shortens the model's own leading silence.
- Early EOS on ~2-4% of generations is model-level; inference retries hide it but don't fix it.
