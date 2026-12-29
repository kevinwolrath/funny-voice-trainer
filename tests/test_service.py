"""REQ-06/12/16 orchestration: preflight, versioning, routing and isolation.

RecordingBackend is a test double for the orchestration contract only. It says
nothing about real training or speech; test_real_backend covers that.
"""

import json
import wave

import pytest

from funny_voice_trainer.audio import inspect_wav
from funny_voice_trainer import (
    ApprovalRequired,
    BackendError,
    BackendUnavailable,
    InvalidInput,
    NotFound,
    TrainingResult,
    VoiceBackend,
    VoiceLibrary,
    VoiceService,
    default_backends,
)


class RecordingBackend(VoiceBackend):
    name = "test-double"
    devices = ("local",)

    def __init__(self):
        self.jobs, self.requests, self.fail = [], [], False

    def train(self, job):
        rows = (job.dataset.path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        self.jobs.append([json.loads(row) for row in rows])
        (job.output_dir / "weights.bin").write_bytes(b"partial")
        if self.fail:
            raise RuntimeError("out of memory")
        job.progress("halfway")
        return TrainingResult(moods=sorted({r["mood"] for r in self.jobs[-1]}), details={"steps": 1})

    def synthesize(self, request):
        self.requests.append(request)
        assert (request.model_dir / "weights.bin").is_file()
        if self.fail:
            request.output_path.write_bytes(b"garbage")
            return
        with wave.open(str(request.output_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\1\0" * 1600)


@pytest.fixture
def backend():
    return RecordingBackend()


@pytest.fixture
def service(library, backend, make_wav):
    library.add_recording("Kevin", "angry", make_wav("ka.wav", 200), "Same words")
    library.add_recording("Kevin", "sarcastic", make_wav("ks.wav", 300), "Oh great")
    library.add_recording("Steve", "happy", make_wav("sh.wav", 400), "Same words")
    return VoiceService(library, [backend])


def test_training_uses_only_the_selected_speaker_and_accumulates(service, backend, make_wav):
    messages = []
    first = service.train("Kevin", progress=messages.append)
    assert {r["speaker"] for r in backend.jobs[0]} == {"Kevin"}
    assert messages == ["halfway"]
    service.library.add_recording("Kevin", "happy", make_wav("new.wav", 500), "More")
    second = service.train("Kevin")
    assert [len(job) for job in backend.jobs] == [2, 3]
    assert (first.version, second.version) == (1, 2)
    assert first.path != second.path and first.path.is_dir()
    assert service.library.list_models("Steve") == []
    assert VoiceLibrary(service.library.root).list_models("Kevin") == [first, second]


def test_failed_training_keeps_existing_models_and_leaves_no_partials(service, backend):
    good = service.train("Kevin")
    backend.fail = True
    with pytest.raises(BackendError, match="out of memory"):
        service.train("Kevin")
    assert service.library.list_models("Kevin") == [good]
    assert (good.path / "weights.bin").is_file()
    assert [p for p in (service.library.root / "models").iterdir()] == [good.path]
    assert list((service.library.root / "datasets").iterdir()) == []  # Neither run leaves its copy of the clips.


def test_deleting_a_recording_during_training_keeps_the_finished_model(service, library):
    recording = library.list_recordings("Kevin")[0]
    model = service.train("Kevin", progress=lambda message: library.delete_recording(recording.id))
    assert model.dataset_id is None
    assert library.list_models("Kevin") == [model]


def test_training_preflight(service, library, backend):
    with pytest.raises(NotFound):
        service.train("Nobody")
    library.create_speaker("Bob")
    with pytest.raises(InvalidInput, match="no recordings"):
        service.train("Bob")
    with pytest.raises(InvalidInput):
        service.train("Kevin", device="mainframe")
    recording = library.list_recordings("Kevin")[0]
    library.audio_path(recording).unlink()
    with pytest.raises(InvalidInput, match="missing"):
        service.train("Kevin")
    assert backend.jobs == []


def test_without_a_backend_nothing_is_faked(library, service, tmp_path):
    bare = VoiceService(library, [])
    with pytest.raises(BackendUnavailable):
        bare.train("Kevin")
    assert library.list_models() == []
    assert not (library.root / "datasets").exists() or not any((library.root / "datasets").iterdir())


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_cloud_budget_must_be_a_real_amount(service, backend, budget):
    with pytest.raises(InvalidInput, match="[Bb]udget"):
        service.train("Kevin", device="runpod", budget=budget)
    assert backend.jobs == []


@pytest.mark.parametrize("budget, expected", [(None, 2), (0.5, 0.5), (5, 5)])
def test_cloud_budget_defaults_to_two_dollars_and_can_be_changed(service, backend, monkeypatch, budget, expected):
    """Owner revision 2026-12-26: US$2 is the default, not a fixed cap."""
    backend.devices = ("local", "runpod")
    seen, train = [], backend.train
    monkeypatch.setattr(backend, "train", lambda job: seen.append(job.budget) or train(job))
    service.train("Kevin", device="runpod", budget=budget, approved=True)
    assert seen == [expected]


def test_cloud_budget_cap_is_configurable(service, monkeypatch):
    monkeypatch.setenv("FUNNY_VOICE_MAX_BUDGET_USD", "1")
    with pytest.raises(InvalidInput, match="[Bb]udget"):
        service.train("Kevin", device="runpod", budget=2)


def test_cloud_never_starts_without_approval(service, backend):
    backend.devices = ("local", "runpod")
    with pytest.raises(ApprovalRequired):
        service.train("Kevin", device="runpod", budget=2)
    assert backend.jobs == []


def test_speech_routes_speaker_mood_and_text(service, backend, tmp_path):
    service.train("Kevin")
    latest = service.train("Kevin")
    service.train("Steve")
    output = service.speak("kevin", "Sarcastic", "I pooped my pants!", tmp_path / "funny.wav")
    request = backend.requests[-1]
    assert (request.speaker.name, request.mood, request.text) == ("Kevin", "sarcastic", "I pooped my pants!")
    assert request.model_dir == latest.path
    with wave.open(str(output)) as wav:
        assert wav.getnframes() == 1600
    service.speak("Kevin", "angry", "Again", version=1)
    assert backend.requests[-1].model_dir != latest.path


def test_generated_speech_defaults_to_data_root(service):
    service.train("Kevin")
    output = service.speak("Kevin", "angry", "Hello")
    assert output.is_file() and output.is_relative_to(service.library.root / "generated")


def test_speech_rejects_bad_requests(service, tmp_path):
    with pytest.raises(NotFound, match="train"):
        service.speak("Kevin", "angry", "Hello")
    service.train("Kevin")
    with pytest.raises(NotFound):
        service.speak("Nobody", "angry", "Hello")
    with pytest.raises(InvalidInput):
        service.speak("Kevin", "angry", "  ")
    with pytest.raises(InvalidInput):
        service.speak("Kevin", "angry", "Hello", tmp_path / "funny.txt")


def test_speech_never_silently_overwrites_or_accepts_invalid_audio(service, backend, tmp_path):
    service.train("Kevin")
    output = tmp_path / "funny.wav"
    output.write_bytes(b"precious")
    with pytest.raises(InvalidInput, match="exists"):
        service.speak("Kevin", "angry", "Hello", output)
    backend.fail = True
    with pytest.raises(BackendError):
        service.speak("Kevin", "angry", "Hello", output, overwrite=True)
    assert output.read_bytes() == b"precious"
    backend.fail = False
    service.speak("Kevin", "angry", "Hello", output, overwrite=True)
    with wave.open(str(output)) as wav:
        assert wav.getnframes() > 0


def test_deleting_a_speaker_removes_all_their_artifacts_only(service):
    service.train("Kevin")
    service.speak("Kevin", "angry", "Hello")
    kept = service.train("Steve")
    root = service.library.root
    service.library.delete_speaker("Kevin")
    assert service.library.list_models() == [kept]
    assert [p for p in (root / "models").iterdir()] == [kept.path]
    assert list((root / "recordings").rglob("*.wav")) == [
        service.library.audio_path(service.library.list_recordings("Steve")[0])
    ]
    assert not list((root / "generated").rglob("*.wav"))


@pytest.mark.skipif(not default_backends(), reason="speech extra not installed")
def test_real_backend_trains_and_speaks(library, make_wav, tiny_engine):
    """Runs automatically once a genuine backend is registered; never uses a double."""
    for i in range(3):
        library.add_recording("Kevin", "normal", make_wav(f"{i}.wav", 200 + 100 * i, 2), f"Sentence {i}")
    service = VoiceService(library)
    service.train("Kevin", steps=20)
    with wave.open(str(service.speak("Kevin", "normal", "A brand new phrase"))) as wav:
        assert wav.getnframes() > 0


def test_tags_change_mood_and_pace_within_a_line(service, backend):
    service.train("Kevin")
    backend.supports_speed = True
    line = "Listen. <Sarcastic>Oh great! <slow>Just great.</slow></sarcastic> Now <angry fast>go!</>"
    output = service.speak("Kevin", "angry", line)
    assert [(r.text, r.mood, r.speed) for r in backend.requests] == [
        ("Listen.", "angry", 1), ("Oh great!", "sarcastic", 1), ("Just great.", "sarcastic", 0.75), ("Now", "angry", 1), ("go!", "angry", 1.3),
    ]
    assert inspect_wav(output).duration == pytest.approx(5 * 0.1 + 4 * 0.2)


def test_a_missing_mood_is_logged_and_said_as_normal(service, backend, make_wav):
    """Owner revision 2026-12-29: do not stop for a mood the voice lacks."""
    service.train("Kevin")
    log = []
    service.speak("Kevin", "angry", "Hello. <scared>Eek!</scared>", log=log.append)  # No "normal": the line's own mood.
    service.speak("Kevin", "scared", "Hello", log=log.append)  # Nor that: the voice's first mood.
    assert [(r.text, r.mood) for r in backend.requests] == [("Hello. Eek!", "angry"), ("Hello", "angry")]
    assert len(log) == 2 and all('"scared"' in note and '"angry"' in note for note in log)

    service.library.add_recording("Kevin", "normal", make_wav("normal.wav", 900), "Plain")
    service.train("Kevin")
    backend.requests.clear()
    log.clear()
    service.speak("Kevin", "angry", "Hello. <scared>Eek! <angry>Go!</> Run!</scared> <scared>Help!</>", log=log.append)
    assert [(r.text, r.mood) for r in backend.requests] == [("Hello.", "angry"), ("Eek!", "normal"), ("Go!", "angry"), ("Run! Help!", "normal")]
    assert len(log) == 1 and '"scared"' in log[0] and '"normal"' in log[0]
    service.speak("Kevin", "angry", "Hello", log=log.append)
    assert len(log) == 1


def test_drawn_out_words_sounds_and_pauses(service, backend):
    service.train("Kevin")
    output = service.speak("Kevin", "angry", "<hmm> You're <long>so stupid</long>! <pause 1.5> <sarcastic>My, <Long>my</></sarcastic>! <pause><haha>")
    assert [(r.text, r.mood) for r in backend.requests] == [
        ("Hmmmm... You're sooooo stuuuuupid!", "angry"), ("My, myyyyy!", "sarcastic"), ("Ha ha ha ha!", "angry"),
    ]
    assert inspect_wav(output).duration == pytest.approx(3 * 0.1 + 1.5 + 0.7)


def test_unusable_tags_are_explained_before_anything_is_said(service, backend):
    service.train("Kevin")
    with pytest.raises(InvalidInput, match='"scared".*Available: angry, sarcastic'):
        service.speak("Kevin", "angry", "Hello. <scared>Eek!</scared>", strict=True)
    with pytest.raises(InvalidInput, match="cannot change pace"):
        service.speak("Kevin", "angry", "<slow>Hello</slow>")
    with pytest.raises(InvalidInput, match="no words"):
        service.speak("Kevin", "angry", "<angry>...</angry>")
    with pytest.raises(InvalidInput, match="Write a pause like"):
        service.speak("Kevin", "angry", "Wait <pause forever> go")
    with pytest.raises(InvalidInput, match="around the words"):
        service.speak("Kevin", "angry", "<long>So stupid")
    assert backend.requests == []
    service.speak("Kevin", "angry", "2 < 3, and 4 > 3")
    assert backend.requests[-1].text == "2 < 3, and 4 > 3"
