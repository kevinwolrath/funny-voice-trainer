"""Shared fixtures. All audio is synthesised tones: no personal recordings."""

import math
import struct
import wave
from pathlib import Path

import pytest

from funny_voice_trainer import VoiceLibrary


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv("FUNNY_VOICE_DATA_ROOT", raising=False)
    monkeypatch.delenv("FUNNY_VOICE_MAX_BUDGET_USD", raising=False)


@pytest.fixture
def data_root(tmp_path) -> Path:
    return tmp_path / "library data"


@pytest.fixture
def library(data_root) -> VoiceLibrary:
    return VoiceLibrary(data_root)


@pytest.fixture
def make_wav(tmp_path):
    """Write a tone; a different ``hz`` gives different audio content."""

    def make(name="tone.wav", hz=440, seconds=0.5, rate=16000) -> Path:
        path = tmp_path / name
        samples = (
            int(12000 * math.sin(2 * math.pi * hz * i / rate))
            for i in range(int(seconds * rate))
        )
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"".join(struct.pack("<h", s) for s in samples))
        return path

    return make
