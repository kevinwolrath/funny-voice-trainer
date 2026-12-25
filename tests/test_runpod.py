"""REQ-05/06/12: cloud control plane, budget, approval and cleanup.

Only RunPod's own API is simulated, following its v2 documentation. The fake
starts the real worker program exactly as the pod request describes, and that
worker performs real training on the miniature model.
"""

import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("torch")

from funny_voice_trainer import ApprovalRequired, BackendError, BackendUnavailable, TrainingCancelled, VoiceService  # noqa: E402
from funny_voice_trainer.cli import main  # noqa: E402
from funny_voice_trainer.engines import SpeechT5Backend  # noqa: E402
from funny_voice_trainer.runpod import RunPodBackend  # noqa: E402

GPUS = [
    {"id": "small", "name": "Small", "manufacturer": "NVIDIA", "memory": 8, "price": {"secure": 0.1}, "availability": "HIGH"},
    {"id": "sold-out", "name": "Sold out", "manufacturer": "NVIDIA", "memory": 24, "price": {"secure": 0.2}, "availability": "NONE"},
    {"id": "good", "name": "Good GPU", "manufacturer": "NVIDIA", "memory": 24, "price": {"secure": 0.5}, "availability": "LOW"},
    {"id": "dear", "name": "Dear GPU", "manufacturer": "NVIDIA", "memory": 80, "price": {"secure": 3.0}, "availability": "HIGH"},
]


class FakeRunPod:
    def __init__(self, worker_port):
        self.pods, self.created, self.deleted, self.auth = {}, [], [], set()
        self.create_status, self.delete_failures, self.start_worker = 201, 0, True
        self.worker_port, self.process = worker_port, None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_request(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.auth.add(self.headers.get("Authorization"))
                status, body = fake.handle(self.command, self.path.partition("?")[0], json.loads(raw) if raw else None)
                payload = b"" if body is None else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = do_DELETE = do_request

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def handle(self, method, path, body):
        if path == "/v2/catalog/gpus":
            return 200, {"gpus": GPUS}
        if (method, path) == ("GET", "/v2/pods"):
            return 200, {"pods": list(self.pods.values()), "pagination": {"hasNextPage": False}}
        if (method, path) == ("POST", "/v2/pods"):
            self.created.append(body)
            pod = {"id": f"pod{len(self.created)}", "name": body["name"], "status": "RUNNING", "cost": 0.5}
            self.pods[pod["id"]] = pod
            if self.create_status != 201:
                return self.create_status, {"detail": "no capacity"}
            if self.start_worker:
                self.process = subprocess.Popen(
                    [sys.executable, *body["cmd"]], env={**os.environ, **body["env"], "WORKER_PORT": str(self.worker_port)}
                )
            return 201, pod
        pod_id = path.rsplit("/", 1)[1]
        if pod_id not in self.pods:
            return 404, {"detail": "not found"}
        if method == "DELETE":
            if self.delete_failures:
                self.delete_failures -= 1
                return 500, {"detail": "try later"}
            self.deleted.append(pod_id)
            del self.pods[pod_id]
            self.stop_worker()
            return 204, None
        return 200, self.pods[pod_id]

    def stop_worker(self):
        if self.process:
            self.process.kill()
            self.process.wait()

    def close(self):
        self.stop_worker()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def cloud(monkeypatch):
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("RUNPOD_API_KEY", "test-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    fake = FakeRunPod(port)
    yield fake
    fake.close()


@pytest.fixture
def service(library, make_wav, cloud, tiny_engine):
    for i, mood in enumerate(["normal", "angry"]):
        library.add_recording("Secret Name", mood, make_wav(f"{i}.wav", 200 + 100 * i, 1.0), f"Line {i}")
    backend = RunPodBackend(cloud.url, f"http://127.0.0.1:{cloud.worker_port}", poll_seconds=0.05)
    return VoiceService(library, [SpeechT5Backend(), backend])


def cloud_train(service, **options):
    return service.train("Secret Name", **{"device": "runpod", "budget": 2, "approved": True, "steps": 20, **options})


def test_cloud_training_returns_a_voice_that_speaks_locally(service, cloud):
    messages = []
    model = cloud_train(service, progress=messages.append)
    assert (model.device, model.backend, model.moods) == ("runpod", "speecht5", ("angry", "normal"))
    assert (model.details["steps"], model.details["gpu"]) == (20, "Good GPU")
    assert any("Step 20 of 20" in m for m in messages)
    assert cloud.deleted == ["pod1"] and cloud.pods == {}
    assert cloud.auth == {"Bearer test-key"}
    assert service.speak("Secret Name", "angry", "A new phrase").stat().st_size > 44


def test_pod_request_limits_spending_and_reveals_no_personal_data(service, cloud):
    before = datetime.now(timezone.utc)
    cloud_train(service)
    (request,) = cloud.created
    assert request["gpu"]["id"] == "good"
    assert request["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    seconds = float(request["env"]["WORKER_SECONDS"])
    assert seconds / 3600 * 0.5 <= 2
    stop_at = datetime.fromisoformat(request["stopAt"])
    assert 0 < (stop_at - before).total_seconds() <= seconds + 60
    body = json.dumps(request)
    assert "Secret Name" not in body and "Line 0" not in body and "test-key" not in body
    assert len(body) < 100_000


def test_upload_leaves_out_names(service, tmp_path):
    from funny_voice_trainer.backends import TrainingJob

    dataset = service.library.export_dataset()
    job = TrainingJob(service.library.get_speaker("Secret Name"), dataset, tmp_path, "runpod", print)
    RunPodBackend._write_bundle(tmp_path / "b.zip", job)
    with zipfile.ZipFile(tmp_path / "b.zip") as bundle:
        assert not any(b"Secret Name" in bundle.read(name) for name in bundle.namelist())


def test_nothing_is_rented_without_approval_budget_or_key(service, cloud, monkeypatch):
    with pytest.raises(ApprovalRequired):
        cloud_train(service, approved=False)
    with pytest.raises(BackendError, match="minutes"):
        cloud_train(service, budget=0.05)
    plan = service.cloud_plan("Secret Name", 2)
    assert (plan["gpu"], plan["price_per_hour"], plan["recordings"]) == ("Good GPU", 0.5, 2)
    assert plan["max_minutes"] == 120
    monkeypatch.delenv("RUNPOD_API_KEY")
    with pytest.raises(BackendUnavailable, match="RUNPOD_API_KEY"):
        cloud_train(service)
    assert cloud.created == []


def test_cancelling_deletes_the_pod(service, cloud):
    def stop(message):
        if "Step" in message:
            raise TrainingCancelled("stopped")

    with pytest.raises(TrainingCancelled):
        cloud_train(service, steps=5000, progress=stop)
    assert cloud.deleted == ["pod1"]
    assert service.library.list_models() == []


def test_failed_training_deletes_the_pod(service, cloud, monkeypatch, tmp_path):
    monkeypatch.setenv("FUNNY_VOICE_BASE_MODEL", str(tmp_path / "nowhere"))
    with pytest.raises(BackendError, match="base speech model"):
        cloud_train(service)
    assert cloud.pods == {}


def test_pod_that_never_starts_is_deleted(service, cloud):
    cloud.start_worker = False

    def crash(message):
        if "Waiting" in message:
            cloud.pods["pod1"]["status"] = "EXITED"

    with pytest.raises(BackendError, match="failed to start"):
        cloud_train(service, progress=crash)
    assert cloud.deleted == ["pod1"]


def test_pod_created_by_a_failed_request_is_found_and_deleted(service, cloud):
    cloud.create_status = 400
    with pytest.raises(BackendError, match="no capacity"):
        cloud_train(service)
    assert len(cloud.created) == 1
    assert cloud.pods == {}


def test_delete_is_retried_and_failure_is_loud(service, cloud):
    cloud.delete_failures = 2
    cloud_train(service)
    assert cloud.pods == {}
    cloud.delete_failures = 99
    with pytest.raises(BackendError, match="cloud-cleanup"):
        cloud_train(service)


def test_worker_exits_at_its_deadline_and_requires_its_token(cloud, service, monkeypatch):
    import urllib.error
    import urllib.request

    body = {"name": "x", "cmd": None, "env": {"WORKER_TOKEN": "right", "WORKER_SECONDS": "2"}}
    from pathlib import Path

    import funny_voice_trainer.runpod as runpod

    body["cmd"] = ["-u", "-c", Path(runpod.__file__).with_name("cloud_worker.py").read_text(encoding="utf-8")]
    cloud.handle("POST", "/v2/pods", body)
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{cloud.worker_port}/status")
        except urllib.error.HTTPError as error:
            assert error.code == 403
            break
        except OSError:
            time.sleep(0.04)
    else:
        raise AssertionError("worker did not start")
    assert cloud.process.wait(timeout=10) == 0


def test_cleanup_command(cloud, data_root, monkeypatch, capsys):
    import funny_voice_trainer.runpod as runpod

    monkeypatch.setattr(runpod.RunPodBackend.__init__, "__defaults__", (cloud.url, runpod.PROXY, 0.01))
    cloud.pods = {
        "mine": {"id": "mine", "name": "funny-voice-1", "status": "RUNNING", "cost": 0.5},
        "other": {"id": "other", "name": "important-work", "status": "RUNNING", "cost": 0.5},
    }
    assert main(["--data-dir", str(data_root), "cloud-cleanup"]) == 0
    assert "mine" in capsys.readouterr().out and cloud.deleted == []
    assert main(["--data-dir", str(data_root), "cloud-cleanup", "--yes"]) == 0
    assert cloud.deleted == ["mine"]
