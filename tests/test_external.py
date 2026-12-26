"""Owner request 2026-12-26: experimental engines beside SpeechT5, chosen on the website.

A stand-in worker replaces the engines, so these tests cover the bridge only: the
protocol, reference clips, cancelling and failures. They say nothing about speech.
"""

import json
import sys

import pytest

pytest.importorskip("psutil")
pytest.importorskip("soundfile")
pytest.importorskip("soxr")

from funny_voice_trainer import BackendError, BackendUnavailable, InvalidInput, TrainingCancelled, VoiceService  # noqa: E402
from funny_voice_trainer.audio import inspect_wav  # noqa: E402
from funny_voice_trainer.external import Engine, ExternalBackend, Worker, graphics_card  # noqa: E402

WORKER = '''
import json, sys, time, wave
print("noise from a library")
say = lambda **m: print("@@" + json.dumps(m), flush=True)
say(ready=True)
for line in sys.stdin:
    r = json.loads(line)
    if r["action"] == "train":
        say(progress="Step 1 of 2")
        if r["steps"] == 99: time.sleep(60)
        import pathlib; (pathlib.Path(r["model"]) / "weights").mkdir()
        say(done={"steps": r["steps"], "clip_count": len(r["clips"])})
    elif r["text"] == "Break": say(error="it broke")
    elif r["text"] == "Die": sys.exit(3)
    else:
        say(progress="Talking...")
        with wave.open(r["output"], "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(bytes(4800))
        say(done={"seconds": 1})
'''


@pytest.fixture
def backends(tmp_path):
    folder = tmp_path / "engines" / "fake"
    (folder / ".venv").mkdir(parents=True)
    (folder / "worker.py").write_text(WORKER, encoding="utf-8")

    class FakeWorker(Worker):
        python = type(tmp_path)(sys.executable)

    worker = FakeWorker("fake", tmp_path / "engines")
    engine = Engine("fake", "Fake", "none")
    yield [ExternalBackend(engine, worker, tuned) for tuned in (False, True)]
    worker.stop()


@pytest.fixture
def service(library, make_wav, backends):
    for i, (mood, seconds) in enumerate([("normal", 5), ("normal", 4), ("normal", 14), ("angry", 2), ("angry", 1)]):
        library.add_recording("Kevin", mood, make_wav(f"{i}.wav", 200 + i, seconds), f"Line {i}")
    return VoiceService(library, backends)


def test_instant_copy_keeps_one_reference_per_mood(service):
    model = service.train("Kevin", engine="fake-clone")
    assert (model.backend, model.moods) == ("fake-clone", ("angry", "normal"))
    references = json.loads((model.path / "references.json").read_text(encoding="utf-8"))
    # Joined until long enough, never past the limit, and only from the same mood.
    assert references["normal"]["text"] == "Line 0. Line 1."
    assert references["angry"]["text"] == "Line 3. Line 4."
    assert inspect_wav(model.path / "references" / references["normal"]["audio"]).duration == pytest.approx(9.25, abs=0.05)
    assert inspect_wav(service.speak("Kevin", "angry", "Hello")).sample_rate == 24000


def test_tuning_needs_enough_speech_and_reports_details(service, make_wav):
    with pytest.raises(InvalidInput, match="60 seconds"):
        service.train("Kevin", engine="fake-tuned")
    service.library.add_recording("Kevin", "sad", make_wav("long.wav", 700, 45), "Long")
    messages = []
    model = service.train("Kevin", engine="fake-tuned", steps=7, progress=messages.append)
    assert model.moods == ("angry", "normal") and any("Left out" in m and "sad" in m for m in messages)
    assert "Step 1 of 2" in messages and model.details["steps"] == 7 and model.details["clip_count"] == 6


def test_only_long_clips_are_refused(service, make_wav):
    service.library.add_recording("Steve", "sad", make_wav("steve.wav", 700, 45), "Long")
    with pytest.raises(InvalidInput, match="12 seconds or less"):
        service.train("Steve", engine="fake-clone")


def test_engine_failures_are_reported_and_recoverable(service):
    service.train("Kevin", engine="fake-clone")
    with pytest.raises(BackendError, match="it broke"):
        service.speak("Kevin", "angry", "Break")
    with pytest.raises(BackendError, match="stopped unexpectedly"):
        service.speak("Kevin", "angry", "Die")
    assert service.speak("Kevin", "angry", "Hello").is_file()


def test_cancelling_stops_the_engine(service, backends, make_wav):
    service.library.add_recording("Kevin", "sad", make_wav("long.wav", 700, 45), "Long")

    def cancel(message):
        if message.startswith("Step"):
            raise TrainingCancelled("stopped")

    with pytest.raises(TrainingCancelled):
        service.train("Kevin", engine="fake-tuned", steps=99, progress=cancel)
    assert backends[1].worker._process is None and service.library.list_models() == []


def test_speaking_says_what_is_happening(service):
    service.train("Kevin", engine="fake-clone")
    messages = []
    service.speak("Kevin", "normal", "Hello <angry>Go away</angry>", progress=messages.append)
    assert messages == ["Part 1 of 2: Starting the engine...", "Part 1 of 2: Talking...", "Part 2 of 2: Talking..."]


def test_waiting_for_the_graphics_card_is_shown_and_can_be_stopped(service):
    def cancel(message):
        if "Waiting for another voice" in message:
            raise TrainingCancelled("stopped")

    service.train("Kevin", engine="fake-clone")
    with graphics_card.use(object(), lambda: None, lambda message: None):
        with pytest.raises(TrainingCancelled):
            service.speak("Kevin", "normal", "Hello", progress=cancel)
    assert service.speak("Kevin", "normal", "Hello").is_file()


def test_engine_choice_is_checked(service, tmp_path):
    with pytest.raises(InvalidInput, match="Unknown engine"):
        service.train("Kevin", engine="nope")
    with pytest.raises(BackendUnavailable, match="this computer"):
        service.train("Kevin", engine="fake-clone", device="runpod", budget=1, approved=True)
    missing = ExternalBackend(Engine("gone", "Gone", "none"), Worker("gone", tmp_path), False)
    with pytest.raises(BackendUnavailable, match="setup.bat gone"):
        VoiceService(service.library, [missing]).train("Kevin", engine="gone-clone")
