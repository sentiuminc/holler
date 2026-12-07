"""Compare Holler's streaming pipeline with stock mlx-audio streaming.

Same model, same sentences, same sampling (temperature 0.7, top-k 50). Stock
mlx-audio runs twice: with its default streaming interval (2 s chunks) and
tuned to Holler's 240 ms chunks. Stock mlx-audio always decodes all 16
codebooks; Holler can use fewer (--codebooks 12).

Reports per pipeline:
  first chunk     time until the first audio chunk arrives
  time to speech  time until you hear speech, if playback starts with the first
                  chunk: arrival of the first chunk + how far into the stream the
                  speech starts (or the arrival of that chunk, if later)
  RTF             generation time / audio duration (lower is faster)

Usage:
  python inference/benchmark_vs_mlx_audio.py
  python inference/benchmark_vs_mlx_audio.py -c sentiuminc/holler-0.6b-6bit --rounds 3
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from mlx_audio.tts import load

sys.path.insert(0, str(Path(__file__).parent))
import server  # noqa: E402

SR = 24000
SENTENCES = [
    "Okay so I checked and the meeting got moved to three thirty tomorrow.",
    "The file you were looking for is in your Downloads folder, not your Desktop.",
    "I found three options that fit your budget, want me to walk you through them?",
    "Your flight lands at four fifteen and there is a shuttle that runs every twenty minutes from the terminal.",
    "I compared both and honestly the second option has way better reviews, I would go with that one if the budget allows.",
    "Sure, I can look into that for you. Give me a second and I will have an answer ready.",
]


def speech_start(audio, threshold=server.SPEECH_THRESHOLD_RMS):
    """First sample of speech: same 2-of-3 10 ms window rule as the pipeline, no pre-roll."""
    window = SR // 100
    recent = [False, False, False]
    for i, j in enumerate(range(0, len(audio) - window, window)):
        recent[i % 3] = float(np.sqrt(np.mean(audio[j:j + window] ** 2))) >= threshold
        if sum(recent) >= 2:
            return max(0, j - 2 * window)
    return None


def measure(chunks_iter):
    """Consume a chunk generator; return (first_chunk_s, time_to_speech_s, total_s, audio_s)."""
    t0 = time.perf_counter()
    first = None
    arrivals = []  # (arrival time, start sample of this chunk)
    audio = []
    n = 0
    for chunk in chunks_iter:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            continue
        now = time.perf_counter() - t0
        if first is None:
            first = now
        arrivals.append((now, n))
        audio.append(chunk)
        n += chunk.size
    total = time.perf_counter() - t0
    if not audio:
        return None
    audio = np.concatenate(audio)
    onset = speech_start(audio)
    if onset is None:
        return None
    arrival_of_onset = max(t for t, start in arrivals if start <= onset)
    speech = max(first + onset / SR, arrival_of_onset)
    return first, speech, total, audio.size / SR


def stock_chunks(interval):
    def run(model, text, voice):
        for result in model.generate(
            text, voice=voice, lang_code="english", temperature=0.7, top_k=50,
            stream=True, streaming_interval=interval,
        ):
            yield np.array(result.audio)
    return run


def holler_chunks(codebooks):
    def run(model, text, voice):
        yield from server.generate_audio(model, text, voice=voice, temperature=0.7, top_k=50,
                                         n_codebooks=codebooks)
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", "-c", default="sentiuminc/holler-0.6b")
    ap.add_argument("--voice", "-v", default="kit")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--codebooks", type=int, default=16, help="Codebooks for Holler (stock always uses 16)")
    args = ap.parse_args()

    print(f"Loading {args.checkpoint}...", flush=True)
    model = load(args.checkpoint)
    server.prepare_model(model)

    pipelines = {
        "mlx-audio (default, 2 s chunks)": stock_chunks(2.0),
        "mlx-audio (240 ms chunks)": stock_chunks(0.24),
        f"holler ({args.codebooks} codebooks)": holler_chunks(args.codebooks),
    }
    results = {name: [] for name in pipelines}

    for name, fn in pipelines.items():  # warm-up, not counted
        measure(fn(model, "Warming up.", args.voice))

    for r in range(args.rounds):
        for text in SENTENCES:
            for name, fn in pipelines.items():
                m = measure(fn(model, text, args.voice))
                if m is None:
                    print(f"  [{name}] no speech: {text[:50]}")
                    continue
                results[name].append(m)
        print(f"round {r + 1}/{args.rounds} done", flush=True)

    print(f"\n{args.checkpoint}, voice {args.voice}, {len(SENTENCES)} sentences x {args.rounds} rounds (medians)\n")
    print(f"{'pipeline':<34}{'first chunk':>12}{'time to speech':>16}{'RTF':>8}{'n':>5}")
    for name, rows in results.items():
        if not rows:
            continue
        first = statistics.median(r[0] for r in rows) * 1000
        speech = statistics.median(r[1] for r in rows) * 1000
        rtf = statistics.median(r[2] / r[3] for r in rows)
        print(f"{name:<34}{first:>10.0f}ms{speech:>14.0f}ms{rtf:>8.2f}{len(rows):>5}")


if __name__ == "__main__":
    main()
