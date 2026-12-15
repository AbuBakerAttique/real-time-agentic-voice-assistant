"""Accented, conversational English: Whisper Small vs Parakeet on the same audio.

    uv run python benchmarks/stt_accents.py whisper
    uv run python benchmarks/stt_accents.py parakeet
    uv run python benchmarks/stt_accents.py compare

Data: EdAcc (Sanabria et al. 2023, CC BY-SA), real conversations between friends, in 3 of
its 10 test files, so only some of its accents. Up to 40 clips per speaker, each with at
least 4 words and at most 30 s; clips marked as overlapping, foreign or without speech are
left out. With 1 to 4 speakers per accent, a per-accent number describes those speakers,
not the accent. Conversation is harder than reading aloud whatever the accent, so compare
the models with each other here, not these numbers with the LibriSpeech ones.
"""

import argparse
import json

import numpy as np
from common import RESULTS, save, summarise
from speech_data import RATE, RAW, decode_flac
from stt_accuracy import errors_of
from wer import bootstrap_interval, normalise, wer

MODELS = ("whisper", "parakeet")
SKIP = ("<OVERLAP>", "<FOREIGN>", "<NO-SPEECH>", "<DTMF>")
PER_SPEAKER = 40


def edacc() -> list[dict]:
    import pyarrow.parquet as pq

    by_speaker: dict[str, list[dict]] = {}
    for path in sorted((RAW / "edacc" / "data").glob("*.parquet")):
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            if any(tag in row["text"] for tag in SKIP) or len(normalise(row["text"])) < 4:
                continue
            row["id"] = f"{path.name[:10]}-{i}"
            by_speaker.setdefault(row["speaker"], []).append(row)
    rng = np.random.default_rng(0)
    clips = []
    for speaker in sorted(by_speaker):
        rows = by_speaker[speaker]
        for i in sorted(rng.permutation(len(rows))[:PER_SPEAKER]):
            row = rows[i]
            audio = decode_flac(row["audio"]["bytes"])  # ffmpeg detects the format
            if len(audio) <= 30 * RATE:
                clips.append({**row, "audio": audio})
    return clips


def run(name: str) -> None:
    import mlx.core as mx

    from voiceagent.stt.filters import rejection_reason

    if name == "whisper":
        from voiceagent.stt.whisper import WhisperSTT as Model
    else:
        from voiceagent.stt.parakeet import ParakeetSTT as Model

    mx.random.seed(0)
    clips = edacc()
    stt = Model()
    stt.warm_up()
    for clip in clips[:3]:
        stt.transcribe(clip["audio"])  # warm-up, not measured
    rows = []
    for clip in clips:
        t = stt.transcribe_detailed(clip["audio"])
        rows.append(
            {
                "id": clip["id"],
                "speaker": clip["speaker"],
                "accent": clip["accent"],
                "reference": clip["text"],
                "heard": t.text,
                "rejected": rejection_reason(t),
                "audio_s": round(t.audio_s, 2),
                "ms": round(t.processing_s * 1000, 1),
            }
        )
    print(f"Saved {save(f'stt_accents_{name}', {'model': name, 'samples': rows})}")


def compare() -> None:
    rows = {
        n: json.loads((RESULTS / f"stt_accents_{n}.json").read_text())["samples"] for n in MODELS
    }
    assert [r["id"] for r in rows["whisper"]] == [r["id"] for r in rows["parakeet"]]
    speakers = [r["speaker"] for r in rows["whisper"]]
    errors = {n: errors_of(rows[n]) for n in MODELS}
    summary: dict = {"clips": len(speakers), "speakers": len(set(speakers)), "overall": {}}
    for n in MODELS:
        summary["overall"][n] = {
            "wer": round(wer(errors[n]), 2),
            "interval_95": [round(x, 2) for x in bootstrap_interval(speakers, errors[n])],
            "substitutions": sum(e.substitutions for e in errors[n]),
            "deletions": sum(e.deletions for e in errors[n]),
            "insertions": sum(e.insertions for e in errors[n]),
            "words": sum(e.words for e in errors[n]),
            "speech_rejected_by_filter": sum(bool(r["rejected"]) for r in rows[n]),
            "ms": summarise([r["ms"] for r in rows[n]]),
        }
    difference = bootstrap_interval(speakers, errors["whisper"], minus=errors["parakeet"])
    summary["whisper_minus_parakeet_95"] = [round(x, 2) for x in difference]
    summary["by_accent"] = {}
    for accent in sorted({r["accent"] for r in rows["whisper"]}):
        picks = [i for i, r in enumerate(rows["whisper"]) if r["accent"] == accent]
        summary["by_accent"][accent] = {
            "speakers": len({speakers[i] for i in picks}),
            "clips": len(picks),
            **{n: round(wer([errors[n][i] for i in picks]), 1) for n in MODELS},
        }
    print(json.dumps(summary, indent=1))
    print(f"Saved {save('stt_accents_comparison', summary)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=[*MODELS, "compare"])
    action = parser.parse_args().action
    compare() if action == "compare" else run(action)


if __name__ == "__main__":
    main()
