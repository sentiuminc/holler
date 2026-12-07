# Voices

Holler ships 6 American English voices. Each was designed from a text description with [Qwen3-TTS VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign), so none of them is a clone of a real person. VoiceDesign shapes timbre, pitch and pace but not accent, so all six speak with a general American accent.

| Voice | Slot | Gender | Character | Reference clip | Curated training clips |
|-------|------|--------|-----------|----------------|------------------------|
| Kit | 3000 | Neutral | Steady, analytical, clear, warm | 10.8 s | 414 |
| Dakota | 3001 | Male | Grounded, steady, natural | 10.2 s | 374 |
| Nora | 3002 | Female | Polished, warm, expressive | 7.5 s | 394 |
| Joe | 3003 | Male | Bright, punchy, casual | 7.4 s | 367 |
| Oliver | 3004 | Male | Deep, confident, measured | 11.3 s | 360 |
| Tessa | 3005 | Female | Bright, sharp, dry humor | 10.4 s | 331 |

Total: 2,240 curated clips. `<voice>/ref.wav` is the reference clip; `<voice>/training-data/train_curated.jsonl` lists the clips used for training (the audio itself is not in git).

## Reference texts

Training clips were cloned from each voice's reference clip. The reference text must match what is spoken in `ref.wav` exactly.

**Assistant** (Kit, Dakota, Oliver; Tessa's clip starts at "So I looked into it and here's what I found"):
> "Okay, so I looked into it and here is what I found. The file you were working on got saved to your Downloads folder, not your Desktop. Want me to move it over, or would you rather keep it where it is?"

**Reactive** (Nora):
> "Oh wow, that actually worked! Can you believe it? I honestly thought we were going to have to start over but no, it just clicked."

**Casual** (Joe):
> "Oh hey, that's actually a really good idea. Let me look into it — I think there might be a way to make this work that's way simpler than what we were thinking."

## Adding a voice

See [`docs/training-runbook.md`](../docs/training-runbook.md): design a reference clip, clone ~500 training clips from it, enhance, curate by ear, then retrain all voices together. New voices take the next free slot (3006+).
