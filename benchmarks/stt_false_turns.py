"""How often would background noise alone make the assistant answer?

    uv run python benchmarks/stt_false_turns.py

Five minutes each of kitchen and cafeteria noise, with nobody speaking to the assistant,
go through the real Silero VAD and endpointer. Each utterance that comes out goes to both
models and through the transcript filter; whatever is left would have been answered.

Part 1: the models alone, at the recorded level and raised to RMS 0.05.
Part 2: Parakeet with the loudness gate, after one normal turn from a user at -25 dBFS
(measured on three real recordings from the MacBook microphone). The noise as a whole is
set to 25, 20, 15 or 10 dB quieter than the user. The gate's 12 dB margin was chosen from
speech recordings before this test was run.
"""

import json

import numpy as np
from common import save
from speech_data import NOISES, noise

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

USER_LEVEL = -25.0


def main() -> None:
    import mlx.core as mx

    from voiceagent.stt.filters import rejection_reason
    from voiceagent.stt.parakeet import ParakeetSTT
    from voiceagent.stt.whisper import WhisperSTT
    from voiceagent.vad.endpointer import Endpointer, Utterance
    from voiceagent.vad.loudness import LoudnessGate, speech_level
    from voiceagent.vad.silero import SileroVAD

    mx.random.seed(0)
    models = {"whisper": WhisperSTT(), "parakeet": ParakeetSTT()}
    vad = SileroVAD()
    n = vad.frame_size

    def turns_in(audio: np.ndarray) -> list[Utterance]:
        vad.reset()
        endpointer = Endpointer.from_settings(Settings(), frame_size=n)
        frames = (audio[i : i + n] for i in range(0, len(audio) - n + 1, n))
        events = [endpointer.push(frame, vad.probability(frame)) for frame in frames]
        return [e for e in events if isinstance(e, Utterance)]

    results = []
    for kind in NOISES:
        recorded = noise(kind)
        loud = np.clip(recorded * (0.05 / np.sqrt(np.mean(recorded**2))), -1, 1)
        for level, audio in (("as recorded", recorded), ("raised", loud)):
            turns = turns_in(audio)
            entry = {"noise": kind, "level": level, "minutes": 5, "utterances": len(turns)}
            for name, stt in models.items():
                heard = [stt.transcribe_detailed(t.audio) for t in turns]
                entry[name] = {
                    "would_be_answered": sum(rejection_reason(t) is None for t in heard),
                    "texts": [[t.text, rejection_reason(t)] for t in heard],
                }
            results.append(entry)
            print(json.dumps(entry, ensure_ascii=False))

    gated = []
    for kind in NOISES:
        recorded = noise(kind)
        for gap in (25, 20, 15, 10):
            target = USER_LEVEL - gap
            audio = recorded * 10 ** ((target - speech_level(recorded)) / 20)
            turns = turns_in(np.clip(audio, -1, 1))
            gate = LoudnessGate(Settings().background_margin_db)
            gate.learn(USER_LEVEL)
            without_gate = with_gate = 0
            for turn in turns:
                heard = models["parakeet"].transcribe_detailed(turn.audio)
                answered = rejection_reason(heard) is None
                without_gate += answered
                level = speech_level(turn.audio)
                if answered and not gate.too_quiet(level):
                    with_gate += 1
                    gate.learn(level)  # as in the assistant: it now counts as the user
            entry = {
                "noise": kind,
                "db_quieter_than_user": gap,
                "utterances": len(turns),
                "answered_without_gate": without_gate,
                "answered_with_gate": with_gate,
            }
            gated.append(entry)
            print(json.dumps(entry))
    print(f"Saved {save('stt_false_turns', {'results': results, 'loudness_gate': gated})}")


if __name__ == "__main__":
    main()
