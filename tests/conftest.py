"""Shared fixtures. All audio is synthesised tones: no personal recordings."""

import math
import os
import struct
import wave
from pathlib import Path

import pytest

from funny_voice_trainer import VoiceLibrary

# The miniature model is fastest on one thread; more only compete with each other.
os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv("FUNNY_VOICE_DATA_ROOT", raising=False)
    monkeypatch.delenv("FUNNY_VOICE_MAX_BUDGET_USD", raising=False)
    # Never talk to a real GPU controller, whatever the environment or .env says.
    monkeypatch.setenv("CGC_SERVER", "http://127.0.0.1:9")
    monkeypatch.setenv("CLOUD_GPU_CONTROLLER", "/no/such/controller")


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


@pytest.fixture(scope="session")
def tiny_base_model(tmp_path_factory):
    """A miniature, randomly initialised SpeechT5 with the real architecture.

    It runs the genuine training and inference code without a download. It
    cannot produce intelligible speech, so it says nothing about quality.
    """
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import sentencepiece
    from transformers import (
        SpeechT5Config,
        SpeechT5FeatureExtractor,
        SpeechT5ForTextToSpeech,
        SpeechT5HifiGan,
        SpeechT5HifiGanConfig,
        SpeechT5Tokenizer,
    )

    root = tmp_path_factory.mktemp("tiny-speecht5")
    corpus = root / "corpus.txt"
    corpus.write_text("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ .,!?'\n" * 20, encoding="utf-8")
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(root / "spm"), model_type="char", vocab_size=62,
        hard_vocab_limit=False, bos_id=0, pad_id=1, eos_id=2, unk_id=3, minloglevel=2,
    )
    tokenizer = SpeechT5Tokenizer(str(root / "spm.model"))
    model = SpeechT5ForTextToSpeech(
        SpeechT5Config(
            vocab_size=len(tokenizer) + 2, hidden_size=32, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
            conv_dim=(8, 8), conv_stride=(5, 2), conv_kernel=(10, 3), num_feat_extract_layers=2,
            speech_decoder_prenet_units=16, speech_decoder_postnet_units=16,
        )
    )
    model.save_pretrained(root / "base")
    tokenizer.save_pretrained(root / "base")
    SpeechT5FeatureExtractor().save_pretrained(root / "base")
    SpeechT5HifiGan(SpeechT5HifiGanConfig(upsample_initial_channel=16)).save_pretrained(root / "vocoder")
    return root


@pytest.fixture
def tiny_engine(tiny_base_model, monkeypatch):
    monkeypatch.setenv("FUNNY_VOICE_BASE_MODEL", str(tiny_base_model / "base"))
    monkeypatch.setenv("FUNNY_VOICE_VOCODER", str(tiny_base_model / "vocoder"))
