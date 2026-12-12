"""Voice activity detection with Silero (ONNX)."""

import numpy as np
import onnxruntime as ort

from voiceagent.core.settings import Settings


class SileroVAD:
    """Gives the probability of speech for each 32 ms frame of 16 kHz audio."""

    sample_rate = 16_000
    frame_size = 512
    context_size = 64  # the model also needs the tail of the previous frame

    def __init__(self, settings: Settings | None = None):
        settings = settings or Settings()
        path = settings.model_path("silero-vad") / "onnx" / "model.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(self.context_size, dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        if len(frame) != self.frame_size:
            raise ValueError(f"frame must have {self.frame_size} samples, got {len(frame)}")
        x = np.concatenate([self.context, frame.astype(np.float32)])
        output, self.state = self.session.run(
            None,
            {
                "input": x[None, :],
                "state": self.state,
                "sr": np.array(self.sample_rate, dtype=np.int64),
            },
        )
        self.context = x[-self.context_size :]
        return float(output[0, 0])

    def probabilities(self, audio: np.ndarray) -> list[float]:
        self.reset()
        n = self.frame_size
        return [self.probability(audio[i : i + n]) for i in range(0, len(audio) - n + 1, n)]
