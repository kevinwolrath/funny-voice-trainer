"""REQ-01/02/07/08/09/10/11/13/14/16: website API over the shared library."""

import shutil
import subprocess
import threading
import time
import wave
from io import BytesIO
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from funny_voice_trainer import VoiceLibrary  # noqa: E402
from funny_voice_trainer.web import create_app  # noqa: E402

from test_service import RecordingBackend  # noqa: E402


class CloudDouble(RecordingBackend):
    devices = ("local", "runpod")

    def quote(self, budget, upload_bytes):
        return {"gpu": "Test GPU", "price_per_hour": 0.5, "max_minutes": 60}


class ControlDouble:
    running = False


class SwitchableCloud(CloudDouble):
    """A cloud engine whose GPU controller the website can start and stop."""

    def __init__(self):
        super().__init__()
        self.control = ControlDouble()

    def start_controller(self):
        self.control.running = True

    def stop_controller(self):
        self.control.running = False


@pytest.fixture
def backend():
    return CloudDouble()


@pytest.fixture
def client(library, backend):
    with TestClient(create_app(library, [backend]), base_url="http://localhost:8000") as client:
        yield client


def add(client, path, speaker="Uncle Bob", mood="angry", text="Clean your bedroom!", **extra):
    with path.open("rb") as file:
        return client.post(
            "/api/recordings", data={"speaker": speaker, "mood": mood, "text": text, **extra}, files={"file": file}
        )


def wait(client):
    for _ in range(200):
        job = client.get("/api/state").json()["job"]
        if job["status"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("training did not finish")


def test_web_and_python_share_the_library(client, library, data_root, make_wav):
    source = make_wav("a.wav", 200)
    added = add(client, source)
    assert added.status_code == 201
    (recording,) = VoiceLibrary(data_root).list_recordings("Uncle Bob")
    assert (recording.mood, recording.text) == ("angry", "Clean your bedroom!")
    assert client.get(f"/api/recordings/{recording.id}/audio").content == source.read_bytes()

    library.add_recording("Kevin", "sad", make_wav("b.wav", 300), "From Python")
    speakers = client.get("/api/state").json()["speakers"]
    assert [s["name"] for s in speakers] == ["Kevin", "Uncle Bob"]
    assert (speakers[0]["moods"]["sad"]["count"], speakers[0]["moods"]["happy"]["count"]) == (1, 0)

    assert client.delete(f"/api/recordings/{recording.id}").status_code == 200
    assert library.list_recordings("Uncle Bob") == []


def test_invalid_recordings_are_rejected_with_a_message(client, library, make_wav, tmp_path):
    fake = tmp_path / "x.wav"
    fake.write_bytes(b"nope")
    for response in (add(client, fake), add(client, make_wav(), text="  "), add(client, make_wav(), speaker=" ")):
        assert response.status_code == 422
    assert "error" in add(client, fake).json()
    assert library.list_speakers() == []


def test_no_permission_prompts_or_reminders(client, make_wav):
    assert add(client, make_wav("a.wav", 200)).status_code == 201
    speaker = client.get("/api/state").json()["speakers"][0]
    assert "consent" not in speaker
    assert client.post("/api/speakers/consent", json={"speaker": "Uncle Bob"}).status_code in (404, 405)
    assert client.post("/api/train", json={"speaker": "Uncle Bob"}).status_code == 202
    assert wait(client)["status"] == "done"


def test_train_then_speak(client, backend, make_wav):
    add(client, make_wav())
    client.post("/api/train", json={"speaker": "Uncle Bob"})
    job = wait(client)
    assert (job["status"], job["version"], job["messages"]) == ("done", 1, ["halfway"])
    spoken = client.post("/api/speak", json={"speaker": "Uncle Bob", "mood": "angry", "text": "I pooped my pants!"})
    assert backend.requests[-1].text == "I pooped my pants!"
    with wave.open(BytesIO(client.get(spoken.json()["url"]).content)) as wav:
        assert wav.getnframes() > 0
    assert spoken.json()["notes"] == []
    missing = client.post("/api/speak", json={"speaker": "Uncle Bob", "mood": "sad", "text": "Hi"})
    assert missing.status_code == 200 and '"sad"' in missing.json()["notes"][0]


def test_delete_one_version_of_a_voice(client, library, make_wav):
    """Owner request 2026-12-26: remove a bad voice without losing the speaker."""
    add(client, make_wav())
    for _ in range(2):
        client.post("/api/train", json={"speaker": "Uncle Bob"})
        assert wait(client)["status"] == "done"
    first, second = library.list_models("Uncle Bob")
    assert client.post("/api/models/delete", json={"speaker": "Uncle Bob", "version": 9}).status_code == 404
    assert client.post("/api/models/delete", json={"speaker": "Uncle Bob", "version": 1}).status_code == 200
    assert library.list_models("Uncle Bob") == [second]
    assert second.path.is_dir() and not first.path.exists()
    assert len(library.list_recordings("Uncle Bob")) == 1


def test_a_voice_in_use_is_kept_whole(client, library, make_wav, monkeypatch):
    add(client, make_wav())
    client.post("/api/train", json={"speaker": "Uncle Bob"})
    wait(client)
    (model,) = library.list_models()
    files = sorted(model.path.rglob("*"))

    def locked(*args):
        raise PermissionError("in use")

    with monkeypatch.context() as patch:
        patch.setattr("funny_voice_trainer.library.os.replace", locked)
        response = client.post("/api/models/delete", json={"speaker": "Uncle Bob", "version": 1})
    assert response.status_code == 409 and "Restart" in response.json()["error"]
    assert library.list_models() == [model] and sorted(model.path.rglob("*")) == files


def test_steps_count_up_on_one_line(client, backend, make_wav):
    add(client, make_wav())
    train = backend.train

    def steps(job):
        for message in ["Loading...", "Step 1 of 2", "Step 2 of 2", "Saving..."]:
            job.progress(message)
        return train(job)

    backend.train = steps
    client.post("/api/train", json={"speaker": "Uncle Bob"})
    job = wait(client)
    assert job["messages"] == ["Loading...", "Step 2 of 2", "Saving...", "halfway"] and job["seconds"] < 60


def test_done_never_arrives_without_the_new_voice(client, backend, library, make_wav, monkeypatch):
    """An instant copy can finish while the page's request is being answered."""
    add(client, make_wav())
    release, train, summary = threading.Event(), backend.train, library.summary
    backend.train = lambda job: (release.wait(5), train(job))[1]
    client.post("/api/train", json={"speaker": "Uncle Bob"})

    def finish_after_listing():
        listed = summary()
        models = library.list_models()
        release.set()
        while not library.list_models():
            time.sleep(0.01)
        time.sleep(0.2)
        monkeypatch.setattr(library, "list_models", lambda name: models)
        return listed

    with monkeypatch.context() as patch:
        patch.setattr(library, "summary", finish_after_listing)
        state = client.get("/api/state").json()
    assert state["speakers"][0]["models"] == [] and state["job"]["status"] == "running"


def test_speaking_progress(client, backend, make_wav):
    add(client, make_wav())
    client.post("/api/train", json={"speaker": "Uncle Bob"})
    wait(client)
    synthesize, seen = backend.synthesize, []

    def slow(request):
        request.progress("Talking...")
        seen.append(client.get("/api/speak/progress").json())
        return synthesize(request)

    backend.synthesize = slow
    client.post("/api/speak", json={"speaker": "Uncle Bob", "mood": "angry", "text": "Hi"})
    assert seen == [{"message": "Talking..."}]
    assert client.get("/api/speak/progress").json() == {"message": ""}


def test_failed_training_is_reported(client, backend, make_wav):
    add(client, make_wav())
    backend.fail = True
    client.post("/api/train", json={"speaker": "Uncle Bob"})
    job = wait(client)
    assert job["status"] == "failed" and "out of memory" in job["error"]


def test_only_one_job_and_it_can_be_stopped(client, backend, library, make_wav, monkeypatch):
    add(client, make_wav())
    started, release = threading.Event(), threading.Event()

    def slow(job):
        started.set()
        release.wait(5)
        job.progress("checking")
        raise AssertionError("should have been cancelled")

    monkeypatch.setattr(backend, "train", slow)
    client.post("/api/train", json={"speaker": "Uncle Bob"})
    assert started.wait(5)
    assert client.post("/api/train", json={"speaker": "Uncle Bob"}).status_code == 409
    assert client.post("/api/speak", json={"speaker": "Uncle Bob", "mood": "angry", "text": "Hi"}).status_code == 409
    client.post("/api/train/cancel")
    release.set()
    assert wait(client)["status"] == "cancelled"
    assert library.list_models() == []


def test_stopping_keeps_the_voice_so_far(client, backend, library, make_wav, monkeypatch):
    """Owner request 2026-12-28: stop training without losing its work."""
    add(client, make_wav())
    original = backend.train

    def slow(job):
        while not job.stopping():
            job.progress("Step 3 of 9")
            time.sleep(0.01)
        result = original(job)
        result.details["stopped"] = "Stopped at step 3 of 9."
        return result

    monkeypatch.setattr(backend, "train", slow)
    client.post("/api/train", json={"speaker": "Uncle Bob"})
    assert not client.get("/api/state").json()["job"]["stopping"]
    client.post("/api/train/finish")
    job = wait(client)
    assert (job["status"], job["version"], job["stopped"]) == ("done", 1, "Stopped at step 3 of 9.")
    assert len(library.list_models()) == 1
    monkeypatch.setattr(backend, "train", original)
    client.post("/api/train", json={"speaker": "Uncle Bob"})  # The next run is not stopped too.
    assert wait(client)["stopped"] == ""


def test_closing_the_website_keeps_the_voice_so_far(library, backend, make_wav, monkeypatch):
    original = backend.train

    def slow(job):
        while not job.stopping():
            time.sleep(0.01)
        return original(job)

    monkeypatch.setattr(backend, "train", slow)
    with TestClient(create_app(library, [backend]), base_url="http://localhost:8000") as client:
        add(client, make_wav())
        client.post("/api/train", json={"speaker": "Uncle Bob"})
    assert len(library.list_models()) == 1


def test_cloud_needs_approval_and_budget(client, backend, make_wav):
    add(client, make_wav())
    request = {"speaker": "Uncle Bob", "device": "runpod", "budget": 2}
    plan = client.post("/api/cloud-plan", json=request).json()
    assert (plan["recordings"], plan["budget"], plan["gpu"]) == (1, 2, "Test GPU")
    assert client.post("/api/train", json=request).status_code == 403
    assert client.post("/api/train", json={**request, "budget": 0, "approved": True}).status_code == 422
    assert backend.jobs == []
    assert client.post("/api/train", json={**request, "approved": True}).status_code == 202
    assert wait(client)["status"] == "done"


def test_only_the_chosen_recordings_are_trained(client, make_wav):
    """Owner request 2026-12-26: add many recordings, train on a range or a selection."""
    other = add(client, make_wav("other.wav", 900), speaker="Someone Else").json()["id"]
    for i, mood in enumerate(["angry", "sad", "excited"]):
        add(client, make_wav(f"{i}.wav", 200 + i), mood=mood, text=f"Line {i}")
    bob = lambda: next(s for s in client.get("/api/state").json()["speakers"] if s["name"] == "Uncle Bob")  # noqa: E731
    first, _, third = (r["id"] for r in bob()["recordings"])
    body = {"speaker": "Uncle Bob", "recording_ids": [third, first]}
    assert client.post("/api/cloud-plan", json=body).json()["recordings"] == 2
    for bad in ([], [first, "gone"], [first, other]):
        assert client.post("/api/train", json={**body, "recording_ids": bad}).status_code == 422
    assert client.post("/api/train", json=body).status_code == 202
    assert wait(client)["status"] == "done"
    assert sorted(bob()["models"][0]["moods"]) == ["angry", "excited"]


def test_cloud_can_be_started_and_stopped_from_the_website(library, make_wav):
    """Owner request 2026-12-26: no terminal is needed to run cloud training."""
    agreed = {"prepaid_without_auto_pay": True, "accept_watchdog_on_this_computer": True}
    with TestClient(create_app(library, [SwitchableCloud()]), base_url="http://localhost:8000") as client:
        state = client.get("/api/state").json()
        assert state["cloud"] == {"can_start": True, "running": False} and "Start" in state["problems"]["runpod"]
        for missing in agreed:
            assert client.post("/api/cloud/start", json={**agreed, missing: False}).status_code == 403
        assert client.get("/api/state").json()["cloud"]["running"] is False
        assert client.post("/api/cloud/start", json=agreed).status_code == 200
        state = client.get("/api/state").json()
        assert state["cloud"]["running"] is True and state["problems"]["runpod"] is None
        assert client.post("/api/cloud/stop").status_code == 200
        assert client.get("/api/state").json()["cloud"]["running"] is False


def test_cloud_switch_needs_a_controller(client):
    assert client.get("/api/state").json()["cloud"] == {"can_start": False, "running": False}
    assert client.post("/api/cloud/stop").status_code == 503


def test_other_websites_cannot_use_the_api(client, library, make_wav):
    add(client, make_wav())
    evil = {"Origin": "https://evil.example"}
    assert client.post("/api/speakers/delete", json={"speaker": "Uncle Bob"}, headers=evil).status_code == 403
    assert client.post("/api/train/cancel", headers={"Origin": "http://localhost:9999"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/train/cancel", headers={"Origin": "http://localhost:8000"}).status_code == 200
    assert library.list_speakers()


@pytest.mark.parametrize("path", ["../../voice_library.sqlite3", "%2e%2e/%2e%2e", "..%2f..%2fx"])
def test_speech_urls_cannot_leave_the_library(client, path):
    assert client.get(f"/api/speech/{path}").status_code in (403, 404)


def _playwright_available():
    if not shutil.which("node"):
        return False
    return subprocess.run(["node", "-e", "require('playwright')"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _playwright_available(), reason="node with playwright is not installed")
def test_browser_flow(library, backend, make_wav, tmp_path, monkeypatch):
    """REQ-01/07: record, deny the microphone, upload, train and speak in Chromium."""
    import socket

    import uvicorn

    original = backend.train

    def train(job):  # Fred's training lasts until it is stopped.
        result = original(job)
        if job.speaker.name == "Folder Fred":
            while not job.stopping():
                job.progress("Step 3 of 9")
                time.sleep(0.05)
            result.details["stopped"] = "Stopped at step 3 of 9."
        return result

    monkeypatch.setattr(backend, "train", train)
    (tmp_path / "originals").mkdir()
    library.add_recording("Kevin", "sad", make_wav("originals/cli.wav", 250), "Added from Python")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    folder = tmp_path / "clips"
    folder.mkdir()
    make_wav("clips/one.wav", 810)
    make_wav("clips/two.wav", 820)
    (folder / "details.csv").write_text(
        "file,speaker,mood,text\none.wav,Folder Fred,sad,First\ntwo.wav,Folder Fred,happy,Second\nlost.wav,Folder Fred,sad,Third\n",
        encoding="utf-8",
    )
    server = uvicorn.Server(
        uvicorn.Config(create_app(library, [backend]), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.02)
        script = Path(__file__).parent / "browser" / "flow.cjs"
        result = subprocess.run(
            ["node", str(script), f"http://localhost:{port}", str(make_wav("upload.wav", 700)), str(tmp_path), str(folder), str(tmp_path / "originals")],
            capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        server.should_exit = True
        thread.join()
    recorded, uploaded = library.list_recordings("Zoë the Great")
    assert (recorded.mood, uploaded.mood) == ("sarcastic", "grumpy robot")
    assert recorded.duration > 0.5
    assert [(r.mood, r.text) for r in library.list_recordings("Folder Fred")] == [("sad", "First"), ("happy", "Second")]
    assert backend.requests[0].text == "I pooped my pants!"


def test_a_busy_port_is_skipped_unless_it_was_asked_for():
    import socket

    from funny_voice_trainer.errors import ConflictError
    from funny_voice_trainer.web import choose_port

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        assert taken < choose_port(first=taken) < taken + 100
        with pytest.raises(ConflictError, match="in use"):
            choose_port(taken)
