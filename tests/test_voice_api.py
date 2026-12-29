"""Ticket #8, frozen: discovery, dry validation and tagged speech for other programs. Invented data only."""

import json
import logging
import socket
import wave
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from funny_voice_trainer import NotFound, TagError, VoiceService, tags  # noqa: E402
from funny_voice_trainer.cli import main  # noqa: E402
from funny_voice_trainer.external import external_backends  # noqa: E402
from funny_voice_trainer.web import create_app  # noqa: E402

from test_service import RecordingBackend  # noqa: E402

SECRET = "zanzibar marmalade"
ROOT = Path(__file__).resolve().parents[1]


class Paced(RecordingBackend):
    name, title, supports_speed = "paced", "Paced engine", True


class Plain(RecordingBackend):
    name, title = "plain", "Plain engine"


@pytest.fixture
def backends():
    return [Paced(), Plain()]


@pytest.fixture
def service(library, backends, make_wav):
    """Version 1: paced, one mood. Version 2: plain, more moods."""
    service = VoiceService(library, backends)
    library.add_recording("Test Robot", "calm", make_wav(f"{SECRET}.wav", 200), SECRET)
    service.train("Test Robot", engine="paced")
    for i, mood in enumerate(("slow", "tired, but cheerful")):
        library.add_recording("Test Robot", mood, make_wav(f"{i}.wav", 300 + 100 * i), f"{SECRET} {i}")
    service.train("Test Robot", engine="plain")
    library.create_speaker("Untrained")
    return service


@pytest.fixture
def voice(service):
    return service.library.get_speaker("Test Robot").id


@pytest.fixture
def client(service):
    with TestClient(create_app(service.library, service.backends), base_url="http://localhost:8000") as client:
        yield client


def files(service):
    return sorted((str(p), p.stat().st_size) for p in service.library.root.rglob("*") if p.is_file() and "-wal" not in p.name and "-shm" not in p.name)


# REQ-01: discovery


def test_req01_voices(client, service, voice):
    listed = client.get("/api/voices").json()
    assert listed == service.voices()
    assert listed == {"schema_version": "1.1", "voices": [{"id": voice, "name": "Test Robot", "versions": [1, 2]}]}


def test_req01_capabilities_of_two_versions(client, service, voice):
    first, second = (client.get(f"/api/voices/{voice}/capabilities", params={"version": v}).json() for v in (1, 2))
    assert first == service.capabilities(voice, 1)
    assert client.get(f"/api/voices/{voice}/capabilities").json() == second  # The newest is the default.
    assert (first["schema_version"], first["grammar_version"], first["voice_id"], first["version"]) == ("1.1", tags.GRAMMAR_VERSION, voice, 1)
    assert first["engine"] == {"id": "paced", "title": "Paced engine", "installed": True}
    assert second["engine"]["id"] == "plain"
    assert first["moods"] == [{"label": "calm", "tag": "calm"}]
    assert second["moods"] == [
        {"label": "calm", "tag": "calm"}, {"label": "slow", "tag": "mood:slow"}, {"label": "tired, but cheerful", "tag": "tired, but cheerful"}]
    assert first["pace"] == {"supported": True, "tags": tags.PACES}
    assert second["pace"] == {"supported": False, "tags": {}}


def test_req01_metadata_comes_from_the_parser(client, voice, monkeypatch):
    get = lambda: client.get(f"/api/voices/{voice}/capabilities").json()  # noqa: E731
    now = get()
    assert now["sounds"] == list(tags.SOUNDS) and now["elongation"] == ["long"]
    assert now["pause"] == {"tag": "pause", "default_seconds": 0.7, "max_seconds": 10, "transition_gap_seconds": 0.2}
    monkeypatch.setitem(tags.SOUNDS, "eek", "Eeeek!")
    monkeypatch.setattr(tags, "MAX_PAUSE", 5)
    assert get()["sounds"][-1] == "eek" and get()["pause"]["max_seconds"] == 5


def test_req01_unknown_voice_or_version(client, service, voice):
    untrained = service.library.get_speaker("Untrained").id
    for path in ("/api/voices/nobody/capabilities", f"/api/voices/{voice}/capabilities?version=9", f"/api/voices/{untrained}/capabilities"):
        assert client.get(path).status_code == 404
    assert client.post("/api/voices/nobody/validate", json={"mood": "calm", "text": "Hi"}).status_code == 404
    with pytest.raises(NotFound):
        service.capabilities("nobody")
    with pytest.raises(NotFound):
        service.validate(voice, "calm", "Hi", version=9)


def test_req01_an_engine_that_is_not_installed_claims_nothing(service, voice):
    bare = VoiceService(service.library, [])
    assert bare.capabilities(voice, 1)["engine"] == {"id": "paced", "title": "paced", "installed": False}
    assert bare.capabilities(voice, 1)["pace"] == {"supported": False, "tags": {}}


def test_req01_qwen_does_not_claim_pace():
    speeds = {b.name: b.supports_speed for b in external_backends()}
    assert speeds["qwen3-clone"] is False and speeds["qwen3-tuned"] is False


# REQ-02: privacy


def test_req02_responses_hold_only_allowed_fields(client, service, voice):
    result = client.get(f"/api/voices/{voice}/capabilities").json()
    assert set(result) == {"schema_version", "grammar_version", "voice_id", "version", "engine", "moods", "pace", "sounds", "elongation", "pause"}
    text = json.dumps([result, client.get("/api/voices").json()])
    recordings = service.library.list_recordings("Test Robot")
    models = service.library.list_models("Test Robot")
    private = [SECRET, str(service.library.root), service.library.root.name, *(r.id for r in recordings), *(m.id for m in models), *(m.dataset_id for m in models)]
    for value in filter(None, private):
        assert value not in text and json.dumps(value)[1:-1] not in text
    assert "Test Robot" not in json.dumps(result)


def test_req02_other_websites_and_computers_are_refused(client, voice):
    for headers in ({"origin": "https://example.com"}, {"host": "192.168.1.5:8000"}):
        assert client.get("/api/voices", headers=headers).status_code == 403
        assert client.get(f"/api/voices/{voice}/capabilities", headers=headers).status_code == 403
        assert client.post(f"/api/voices/{voice}/validate", json={"mood": "calm", "text": "Hi"}, headers=headers).status_code == 403


# REQ-03: dry validation


def test_req03_valid_text(client, service, voice):
    body = {"mood": "calm", "text": "Hi <tired, but cheerful>there</> <pause 1.5> <hmm> <mood:slow><long>so</long></mood:slow><pause 2>", "version": 2}
    result = client.post(f"/api/voices/{voice}/validate", json=body).json()
    assert result == service.validate(voice, **body)
    assert result == {
        "schema_version": "1.1", "grammar_version": tags.GRAMMAR_VERSION, "voice_id": voice, "version": 2, "strict": True, "valid": True, "problems": [],
        "segments": [
            {"text": "Hi", "mood": "calm", "speed": 1.0, "silence_before": 0.0, "silence_after": 0.0, "explicit_pause": False},
            {"text": "there", "mood": "tired, but cheerful", "speed": 1.0, "silence_before": 0.2, "silence_after": 0.0, "explicit_pause": False},
            {"text": "Hmmmm...", "mood": "calm", "speed": 1.0, "silence_before": 1.5, "silence_after": 0.0, "explicit_pause": True},
            {"text": "sooooo", "mood": "slow", "speed": 1.0, "silence_before": 0.2, "silence_after": 2.0, "explicit_pause": False},
        ],
    }


@pytest.mark.parametrize("text, version, code", [
    ("<scared>Eek</scared>", 2, "unavailable_mood"), ("<slow>Hi</slow>", 2, "unsupported_pace"), ("<slow>Hi", 1, "unclosed_tag"),
    ("Hi</calm>", 2, "orphan_closing_tag"), ("Hi <pause 6><pause 6> you", 2, "pause_too_long"), ("<pause 1>", 2, "no_words"), ("  ", 2, "invalid_text"),
    ("Hi \u0007", 2, "invalid_text"),
])
def test_req03_invalid_text(client, voice, text, version, code):
    response = client.post(f"/api/voices/{voice}/validate", json={"mood": "calm", "text": text, "version": version})
    assert response.status_code == 200
    result = response.json()
    assert result["valid"] is False and result["segments"] == []
    problem = next(p for p in result["problems"] if p["code"] == code)
    assert set(problem) == {"code", "message", "start", "end"}


def test_req03_strict_is_the_default_and_can_be_turned_off(client, voice):
    body = {"mood": "calm", "text": "<calm>Hi"}
    assert client.post(f"/api/voices/{voice}/validate", json=body).json()["valid"] is False
    assert client.post(f"/api/voices/{voice}/validate", json={**body, "strict": False}).json()["valid"] is True


def test_req03_validation_has_no_side_effects(client, service, voice, backends, monkeypatch, caplog, capsys):
    before, trained = files(service), [len(b.jobs) for b in backends]

    def forbidden(*args, **kwargs):
        raise AssertionError("validation must not do this")

    for backend in backends:
        for name in ("synthesize", "train", "check_ready", "quote"):
            monkeypatch.setattr(backend, name, forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    caplog.set_level(logging.DEBUG)
    for text in (f"{SECRET} <hmm>", f"<{SECRET}>Hi"):
        service.validate(voice, "calm", text)
        service.capabilities(voice)
    monkeypatch.undo()
    for text in (f"{SECRET} <hmm>", f"<{SECRET}>Hi"):
        assert client.post(f"/api/voices/{voice}/validate", json={"mood": "calm", "text": text}).status_code == 200
    assert files(service) == before and [len(b.jobs) for b in backends] == trained
    assert all(b.requests == [] for b in backends)
    printed = capsys.readouterr()
    assert SECRET not in caplog.text + printed.out + printed.err


@pytest.mark.parametrize("text", [
    "Hi", "<calm>Hi", "<scared>Hi</scared>", "<slow>Hi</slow>", "Hi <pause 6><pause 6> you", "<hmm> <long>so</long> <pause 2>", "Hi</>", "2 < 3", "...",
])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_req03_validation_agrees_with_synthesis(service, voice, text, strict, version):
    valid = service.validate(voice, "calm", text, version=version, strict=strict)["valid"]
    try:
        service.speak("Test Robot", "calm", text, version=version, strict=strict)
    except TagError:
        assert not valid
    else:
        assert valid


# Submitting tagged speech


def test_speech_can_be_submitted_by_voice_id(client, service, voice, backends):
    response = client.post(f"/api/voices/{voice}/speech", json={"mood": "calm", "text": "Hi <mood:slow>there</> <pause 1>", "version": 2, "transition_gap": 0.5})
    assert response.status_code == 200
    audio = client.get(response.json()["url"])
    path = service.library.root / "copy.wav"
    path.write_bytes(audio.content)
    with wave.open(str(path)) as wav:
        assert wav.getnframes() / wav.getframerate() == pytest.approx(0.1 + 0.5 + 0.1 + 1)
    said = len(backends[1].requests)
    bad = client.post(f"/api/voices/{voice}/speech", json={"mood": "calm", "text": "<scared>Hi", "version": 2})
    assert bad.status_code == 422 and bad.json()["error"]
    assert [p["code"] for p in bad.json()["problems"]] == ["unavailable_mood", "unclosed_tag"]
    assert len(backends[1].requests) == said
    assert client.post("/api/voices/nobody/speech", json={"mood": "calm", "text": "Hi"}).status_code == 404


def test_python_can_speak_by_voice_id(service, voice, tmp_path):
    assert service.speak_as(voice, "calm", "Hi", tmp_path / "a.wav").is_file()
    with pytest.raises(TagError):
        service.speak_as(voice, "calm", "<calm>Hi")


# REQ-04: interoperability


def test_req04_schema_is_versioned_and_served(client):
    published = json.loads((ROOT / "docs" / "voice-api.schema.json").read_text(encoding="utf-8"))
    assert client.get("/api/voices/schema").json() == published
    assert published["$id"].endswith("1.1") and {"Voices", "Capabilities", "Validation", "ValidationRequest", "SpeechRequest"} <= set(published["$defs"])


def test_req04_command_line(service, voice, capsys):
    run = lambda *args: main(["--data-dir", str(service.library.root), *args], backends=service.backends)  # noqa: E731
    assert run("voices") == 0
    assert json.loads(capsys.readouterr().out) == service.voices()
    assert run("capabilities", "--speaker", "Test Robot", "--model-version", "1") == 0
    assert json.loads(capsys.readouterr().out) == service.capabilities(voice, 1)
    assert run("validate", "--speaker", "Test Robot", "--mood", "calm", "--text", "Hi <hmm>") == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    assert run("validate", "--speaker", "Test Robot", "--mood", "calm", "--text", "<calm>Hi") == 2
    assert json.loads(capsys.readouterr().out)["problems"][0]["code"] == "unclosed_tag"
    assert run("validate", "--speaker", "Test Robot", "--mood", "calm", "--text", "<calm>Hi", "--forgiving") == 0
    assert run("speak", "--speaker", "Test Robot", "--mood", "calm", "--text", "<calm>Hi") == 0
    assert run("speak", "--speaker", "Test Robot", "--mood", "calm", "--text", "<calm>Hi", "--strict") == 2
    assert run("speak", "--speaker", "Test Robot", "--mood", "calm", "--text", "Hi", "--transition-gap", "0") == 0


def test_req04_the_speak_page_still_works(client):
    response = client.post("/api/speak", json={"speaker": "Test Robot", "mood": "calm", "text": "<calm>Hi"})
    assert response.status_code == 200 and client.get(response.json()["url"]).status_code == 200
    model = next(s for s in client.get("/api/state").json()["speakers"] if s["name"] == "Test Robot")["models"][1]
    assert model["mood_tags"] == ["calm", "mood:slow", "tired, but cheerful"]


def test_req04_examples_in_the_guide_are_valid_json():
    guide = (ROOT / "docs" / "voice-api.md").read_text(encoding="utf-8")
    blocks = [block.split("```")[0] for block in guide.split("```json")[1:]]
    assert len(blocks) >= 4 and all(json.loads(block) for block in blocks)
