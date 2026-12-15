"""How often would background noise alone make the assistant answer?

    uv run python benchmarks/stt_false_turns.py

Five minutes each of kitchen and cafeteria noise, with nobody speaking to the assistant,
go through the real Silero VAD and endpointer. Each utterance that comes out goes to both
models and through the transcript filter; whatever is left would have been answered.
Run at the recorded level and raised to RMS 0.05, about as loud as quiet speech.
"""

import json

import numpy as np
from common import save
from speech_data import NOISES, noise

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()


def main() -> None:
    import mlx.core as mx

    from voiceagent.stt.filters import rejection_reason
    from voiceagent.stt.parakeet import ParakeetSTT
    from voiceagent.stt.whisper import WhisperSTT
    from voiceagent.vad.endpointer import Endpointer, Utterance
    from voiceagent.vad.silero import SileroVAD

    mx.random.seed(0)
    models = {"whisper": WhisperSTT(), "parakeet": ParakeetSTT()}
    vad = SileroVAD()
    n = vad.frame_size
    results = []
    for kind in NOISES:
        recorded = noise(kind)
        loud = np.clip(recorded * (0.05 / np.sqrt(np.mean(recorded**2))), -1, 1)
        for level, audio in (("as recorded", recorded), ("raised", loud)):
            vad.reset()
            endpointer = Endpointer.from_settings(Settings(), frame_size=n)
            events = [
                endpointer.push(audio[i : i + n], vad.probability(audio[i : i + n]))
                for i in range(0, len(audio) - n + 1, n)
            ]
            turns = [e for e in events if isinstance(e, Utterance)]
            entry = {"noise": kind, "level": level, "minutes": 5, "utterances": len(turns)}
            for name, stt in models.items():
                heard = [stt.transcribe_detailed(t.audio) for t in turns]
                entry[name] = {
                    "would_be_answered": sum(rejection_reason(t) is None for t in heard),
                    "texts": [[t.text, rejection_reason(t)] for t in heard],
                }
            results.append(entry)
            print(json.dumps(entry, ensure_ascii=False))
    print(f"Saved {save('stt_false_turns', {'results': results})}")


if __name__ == "__main__":
    main()
