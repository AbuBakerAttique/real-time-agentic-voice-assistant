"""Speech recognition accuracy and speed: Whisper Small vs Parakeet on the same audio.

    uv run python benchmarks/stt_accuracy.py whisper
    uv run python benchmarks/stt_accuracy.py parakeet
    uv run python benchmarks/stt_accuracy.py compare

Clean: 320 LibriSpeech test-clean sentences, 8 from each of 40 speakers.
Noisy: the same sentences with kitchen or cafeteria noise at 20, 10 and 0 dB SNR.
Noise only: 60 three-second clips without a speaker, where any text is invented.

Each model runs as the assistant uses it. LibriSpeech is read audiobooks, not talking to
an assistant. Parakeet was trained on other LibriSpeech speakers, so this data favours it.
"""

import argparse
import json

import numpy as np
from common import RESULTS, save, summarise
from speech_data import NOISES, RATE, librispeech, mix_at_snr, noise, random_part
from wer import Errors, bootstrap_interval, count_errors, normalise, wer

from voiceagent.core.settings import enforce_offline

enforce_offline()

SNRS = (20, 10, 0)
PER_SPEAKER = 8
NOISE_CLIPS = 30  # per noise type


def run(name: str) -> None:
    import mlx.core as mx

    from voiceagent.stt.filters import rejection_reason

    if name == "whisper":
        from voiceagent.stt.whisper import WhisperSTT as Model
    else:
        from voiceagent.stt.parakeet import ParakeetSTT as Model

    mx.random.seed(0)  # Whisper retries difficult audio with random sampling
    clips = librispeech(PER_SPEAKER)
    stt = Model()
    stt.warm_up()
    for clip in clips[:3]:
        stt.transcribe(clip.audio)  # warm-up on real speech, not measured

    def measure(condition: str, clip_id: str, speaker: str, text: str, audio: np.ndarray) -> dict:
        t = stt.transcribe_detailed(audio)
        return {
            "condition": condition,
            "id": clip_id,
            "speaker": speaker,
            "reference": text,
            "heard": t.text,
            "rejected": rejection_reason(t),
            "audio_s": round(t.audio_s, 2),
            "ms": round(t.processing_s * 1000, 1),
        }

    rows = [measure("clean", c.id, c.speaker, c.text, c.audio) for c in clips]
    print("clean done", flush=True)
    for kind in NOISES:
        background = noise(kind)
        rng = np.random.default_rng(1)
        parts = [random_part(background, len(c.audio), rng) for c in clips]
        for snr in SNRS:
            for clip, part in zip(clips, parts, strict=True):
                audio = mix_at_snr(clip.audio, part, snr)
                rows.append(measure(f"{kind} {snr} dB", clip.id, clip.speaker, clip.text, audio))
            print(f"{kind} {snr} dB done", flush=True)
        for i in range(NOISE_CLIPS):
            part = random_part(background, 3 * RATE, rng)
            # As loud as quiet speech, so that it is a fair trap.
            part = part * (0.05 / np.sqrt(np.mean(part**2)))
            rows.append(measure("noise only", f"{kind}-{i}", "", "", np.clip(part, -1, 1)))
    peak = round(mx.get_peak_memory() / 1e9, 2)
    path = save(f"stt_{name}", {"model": name, "peak_mlx_memory_gb": peak, "samples": rows})
    print(f"Saved {path}")


def errors_of(rows: list[dict]) -> list[Errors]:
    return [count_errors(normalise(r["reference"]), normalise(r["heard"])) for r in rows]


def compare() -> None:
    names = ("whisper", "parakeet")
    data = {n: json.loads((RESULTS / f"stt_{n}.json").read_text()) for n in names}
    conditions = list(dict.fromkeys(r["condition"] for r in data["whisper"]["samples"]))
    summary: dict = {"wer_percent": {}, "noise_only": {}, "speed": {}}
    for condition in conditions:
        rows = {n: [r for r in data[n]["samples"] if r["condition"] == condition] for n in names}
        assert [r["id"] for r in rows["whisper"]] == [r["id"] for r in rows["parakeet"]]
        if condition == "noise only":
            summary["noise_only"] = {
                n: {
                    "clips": len(rows[n]),
                    "invented_text": sum(bool(normalise(r["heard"])) for r in rows[n]),
                    "left_after_filter": sum(not r["rejected"] for r in rows[n]),
                }
                for n in names
            }
            continue
        speakers = [r["speaker"] for r in rows["whisper"]]
        errors = {n: errors_of(rows[n]) for n in names}
        entry: dict = {}
        for n in names:
            low, high = bootstrap_interval(speakers, errors[n])
            entry[n] = {
                "wer": round(wer(errors[n]), 2),
                "interval_95": [round(low, 2), round(high, 2)],
                "substitutions": sum(e.substitutions for e in errors[n]),
                "deletions": sum(e.deletions for e in errors[n]),
                "insertions": sum(e.insertions for e in errors[n]),
                "words": sum(e.words for e in errors[n]),
                "speech_rejected_by_filter": sum(bool(r["rejected"]) for r in rows[n]),
            }
        low, high = bootstrap_interval(speakers, errors["whisper"], minus=errors["parakeet"])
        entry["whisper_minus_parakeet_95"] = [round(low, 2), round(high, 2)]
        summary["wer_percent"][condition] = entry
    for n in names:
        clean = [r for r in data[n]["samples"] if r["condition"] == "clean"]
        short = [r for r in clean if r["audio_s"] <= 5]
        summary["speed"][n] = {
            "clean_ms": summarise([r["ms"] for r in clean]),
            "clean_up_to_5_s_ms": summarise([r["ms"] for r in short]),
            "all_speech_ms": summarise([r["ms"] for r in data[n]["samples"] if r["speaker"]]),
            "peak_mlx_memory_gb": data[n]["peak_mlx_memory_gb"],
            "power": data[n]["environment"]["power"],
        }
    path = save("stt_comparison", summary)
    print(f"{'':16} {'Whisper':>22} {'Parakeet':>22}   difference (95%)")
    for condition, e in summary["wer_percent"].items():
        cells = [f"{e[n]['wer']:6.2f} {e[n]['interval_95']!s:>14}" for n in names]
        print(f"{condition:16} {cells[0]:>22} {cells[1]:>22}   {e['whisper_minus_parakeet_95']}")
    print(json.dumps({k: summary[k] for k in ("noise_only", "speed")}, indent=1))
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["whisper", "parakeet", "compare"])
    action = parser.parse_args().action
    compare() if action == "compare" else run(action)


if __name__ == "__main__":
    main()
