"""REQ-03/04/12: genuine training and inference on a miniature model."""

import wave

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import SpeechT5ForTextToSpeech  # noqa: E402

from funny_voice_trainer import BackendError, InvalidInput, VoiceService  # noqa: E402

pytestmark = pytest.mark.usefixtures("tiny_engine")


@pytest.fixture
def service(library, make_wav):
    for s, speaker in enumerate(["Kevin", "Steve"]):
        for m, mood in enumerate(["normal", "angry", "sarcastic"]):
            for i in range(2):
                wav = make_wav(f"{speaker}{mood}{i}.wav", 150 + 200 * s + 90 * m + 20 * i, 1.0, 22050)
                library.add_recording(speaker, mood, wav, f"Line {i} for {mood}")
    return VoiceService(library)


def test_training_changes_weights_and_reduces_loss(service, tiny_base_model):
    messages = []
    model = service.train("Kevin", steps=150, progress=messages.append)
    assert model.moods == ("angry", "normal", "sarcastic")
    assert model.details["last_loss"] < model.details["first_loss"]
    assert (model.details["steps"], model.details["clips"]) == (150, 6)
    assert any("Step 150 of 150" in m for m in messages)
    before = SpeechT5ForTextToSpeech.from_pretrained(tiny_base_model / "base").state_dict()
    after = SpeechT5ForTextToSpeech.from_pretrained(model.path / "model").state_dict()
    for key in ("speecht5.encoder.wrapped_encoder.layers.0.feed_forward.output_dense.weight", "speech_decoder_postnet.feat_out.weight"):
        assert not torch.equal(before[key], after[key])


def test_two_speakers_and_three_moods_condition_the_model_differently(service):
    models = {name: service.train(name, steps=40) for name in ("Kevin", "Steve")}
    vectors = {name: load_file(model.path / "voice.safetensors") for name, model in models.items()}
    assert not torch.allclose(vectors["Kevin"]["speaker"], vectors["Steve"]["speaker"])
    offsets = vectors["Kevin"]["moods"]
    assert all(not torch.allclose(offsets[a], offsets[b]) for a, b in [(0, 1), (0, 2), (1, 2)])

    from funny_voice_trainer.speecht5 import Voice

    voice = Voice(models["Kevin"].path)
    ids = voice.tokenizer("A new phrase", return_tensors="pt").input_ids.to(voice.device)
    mel = torch.zeros(1, 4, 80, device=voice.device)
    outputs = []
    with torch.inference_mode():
        for offset in voice.vectors["moods"]:
            torch.manual_seed(0)
            outputs.append(voice.model(input_ids=ids, decoder_input_values=mel, speaker_embeddings=(voice.vectors["speaker"] + offset)[None]).spectrogram)
    assert not torch.allclose(outputs[0], outputs[1]) and not torch.allclose(outputs[1], outputs[2])

    for name in models:
        for mood in ("normal", "angry", "sarcastic"):
            with wave.open(str(service.speak(name, mood, "I have 3 pet dragons! Really."))) as wav:
                assert (wav.getframerate(), wav.getsampwidth()) == (16000, 2)
                assert wav.getnframes() > 0


def test_unusable_recordings_are_explained(library, make_wav, tmp_path):
    silent = tmp_path / "silent.wav"
    with wave.open(str(silent), "wb") as wav:
        wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 16000)
    library.add_recording("Kevin", "normal", silent, "Nothing")
    messages = []
    with pytest.raises(InvalidInput, match="None of the recordings"):
        VoiceService(library).train("Kevin", steps=5, progress=messages.append)
    assert any("silent" in m for m in messages)


def test_missing_base_model_is_explained(service, tmp_path, monkeypatch):
    monkeypatch.setenv("FUNNY_VOICE_BASE_MODEL", str(tmp_path / "nowhere"))
    with pytest.raises(BackendError, match="base speech model"):
        service.train("Kevin", steps=5)


def test_long_text_is_split_without_losing_words():
    from funny_voice_trainer.speecht5 import _split

    text = "Hello there. " + "word " * 100 + "end!"
    parts = _split(text)
    assert " ".join(parts) == " ".join(text.split())
    assert max(map(len, parts)) <= 180
