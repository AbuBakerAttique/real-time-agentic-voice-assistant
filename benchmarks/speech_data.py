"""Test audio for the speech recognition benchmark, read from data/raw (never committed).

LibriSpeech test-clean: Panayotov et al. 2015, CC BY 4.0, openslr.org/12
DEMAND noise: Thiemann et al. 2013, CC BY 4.0, zenodo.org/records/1227121
"""

import io
import subprocess
import tarfile
import zipfile
from dataclasses import dataclass

import numpy as np
from scipy.io import wavfile

from voiceagent.core.settings import PROJECT_ROOT

RAW = PROJECT_ROOT / "data" / "raw"
RATE = 16_000
NOISES = {"kitchen": "DKITCHEN", "cafeteria": "PCAFETER"}


@dataclass(frozen=True)
class Clip:
    id: str
    speaker: str
    text: str
    audio: np.ndarray


def decode_flac(data: bytes) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le"]
    command += ["-ac", "1", "-ar", str(RATE), "pipe:1"]
    result = subprocess.run(command, input=data, capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype=np.float32)


def librispeech(per_speaker: int, seed: int = 0) -> list[Clip]:
    """The same random sentences every time, equally many from each of the 40 speakers."""
    with tarfile.open(RAW / "test-clean.tar.gz") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        texts: dict[str, str] = {}
        for name, member in members.items():
            if name.endswith(".trans.txt"):
                for line in tar.extractfile(member).read().decode().splitlines():
                    key, text = line.split(" ", 1)
                    texts[key] = text
        audio_files = {name.split("/")[-1][:-5]: name for name in members if name.endswith(".flac")}
        rng = np.random.default_rng(seed)
        chosen: list[str] = []
        for speaker in sorted({key.split("-")[0] for key in texts}):
            keys = sorted(key for key in texts if key.split("-")[0] == speaker)
            chosen += sorted(rng.choice(keys, size=per_speaker, replace=False).tolist())
        return [
            Clip(
                key,
                key.split("-")[0],
                texts[key],
                decode_flac(tar.extractfile(members[audio_files[key]]).read()),
            )
            for key in chosen
        ]


def noise(name: str) -> np.ndarray:
    """Five minutes of real background sound (first microphone channel)."""
    folder = NOISES[name]
    with zipfile.ZipFile(RAW / "demand" / f"{folder}_16k.zip") as archive:
        rate, audio = wavfile.read(io.BytesIO(archive.read(f"{folder}/ch01.wav")))
    assert rate == RATE and audio.dtype == np.int16
    return audio.astype(np.float32) / 32768


def mix_at_snr(speech: np.ndarray, background: np.ndarray, snr_db: float) -> np.ndarray:
    """Add noise so that speech power / noise power, over the whole clip, is snr_db.

    0 dB: speech and noise equally loud. 10 dB: speech has ten times the power.
    """
    ratio = np.mean(speech**2) / np.mean(background**2) / 10 ** (snr_db / 10)
    mixed = speech + background * np.sqrt(ratio)
    return (mixed / max(1.0, float(np.abs(mixed).max()))).astype(np.float32)


def random_part(audio: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    start = int(rng.integers(len(audio) - length))
    return audio[start : start + length]
