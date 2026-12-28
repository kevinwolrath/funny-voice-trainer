"""REQ-05/06/12 with the owner's revision: cloud runs go through cloud-gpu-controller.

These tests run the real controller (HTTP API, budget ledger, scheduler) on its own
offline simulator, and the simulated computer runs the real worker, which trains the
miniature model. Nothing contacts RunPod. They need a checkout of the controller beside
this one, or its path in CLOUD_GPU_CONTROLLER, and are skipped without it.
"""

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("torch")
CONTROLLER = Path(os.environ.get("CLOUD_GPU_CONTROLLER") or Path(__file__).resolve().parents[2] / "cloud-gpu-controller")
sys.path.append(str(CONTROLLER / "src"))
pytest.importorskip("cloud_gpu_controller", reason="cloud-gpu-controller is not beside this checkout")

from funny_voice_trainer import (  # noqa: E402
    ApprovalRequired,
    BackendError,
    BackendUnavailable,
    InvalidInput,
    TrainingCancelled,
    VoiceService,
)
from funny_voice_trainer import cloud, config  # noqa: E402
from funny_voice_trainer.engines import SpeechT5Backend  # noqa: E402
from funny_voice_trainer.external import Engine, ExternalBackend, Worker  # noqa: E402

SECRETS = ("Secret Name", "Private line")


def start_workload(workspace, spec):
    """What the controller's pod agent does, on this computer."""
    work = workspace / "work"
    work.mkdir(exist_ok=True)
    (workspace / "outputs").mkdir(exist_ok=True)
    env = {**os.environ, **dict(spec.env), "CGC_INPUTS": str(workspace / "inputs"), "CGC_OUTPUTS": str(workspace / "outputs")}
    command = [sys.executable, *spec.command[1:]]
    return subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")


def run_workload(workspace, spec, image):
    process = start_workload(workspace, spec)
    log, _ = process.communicate()
    return process.returncode, log


@pytest.fixture
def start_controller(tmp_path, monkeypatch):
    from cloud_gpu_controller.app import ControllerApp
    from cloud_gpu_controller.providers.base import WorkloadStatus
    from cloud_gpu_controller.providers.simulator import SimulatorProvider

    running = []

    class LiveProvider(SimulatorProvider):
        """Runs the work alongside the controller, so that saves can be collected while it trains."""

        process = None

        def start_workload(self, provider_id, spec):
            super().start_workload(provider_id, spec)
            self.process = self.process or start_workload(self._workspace(provider_id), spec)

        def workload_status(self, provider_id):
            self._running_row(provider_id)
            return WorkloadStatus("running" if self.process.poll() is None else "exited", self.process.poll())

    def start(live=False, **extra):
        base = tmp_path / "controller"
        base.mkdir()
        (base / "policy.json").write_text(json.dumps({
            "schema_version": 1,
            "limits": {"max_hourly_rate_usd": "0.75", "max_runtime_minutes": 60, "max_gpus_per_job": 1, "max_concurrent_gpus": 1},
            "budgets": {"global_usd": "2.00", "projects": {"funny-voice": "2.00"}},
            "overhead": {"provisioning_minutes": 8, "teardown_minutes": 5, "container_start_minutes": 7,
                         "model_download_mbps": 100, "transfer_mbps": 10, "default_output_mb": 1, "safety_margin_percent": 20},
            "pricing": {"max_price_age_seconds": 900, "max_storage_rate_age_seconds": 7776000},
            "storage": {"allow_persistent_storage": False, "allow_persistent_model_cache": False},
            "live_mode_enabled": False,
        }))
        (base / "config.json").write_text(json.dumps({
            "schema_version": 1, "install_id": "voicetest", "database": "controller.db", "policy": "policy.json", **extra,
        }))
        app = ControllerApp.from_config_file(base / "config.json")
        app.use_provider((LiveProvider if live else SimulatorProvider)(
            base / "sim.db", start_time=int(time.time()), time_scale=20, boot_seconds=1, billing_delay_seconds=1,
            consistency_seconds=1, default_workload_seconds=1, runtime=run_workload,
        ))
        server, scheduler = app.serve(port=0), app.start_scheduler(0.05)
        running.append((app, server, scheduler))
        monkeypatch.setenv("CGC_SERVER", server.url)
        monkeypatch.setenv("CGC_TOKEN", app.tokens.create("funny-voice", role="agent", projects=["funny-voice"]))
        return app

    yield start
    for app, server, scheduler in running:
        scheduler.stop()
        server.shutdown()
        if process := getattr(app.provider, "process", None):
            process.kill()
            process.communicate()
        app.db.close()


@pytest.fixture
def service(library, make_wav, tiny_engine):
    for i, mood in enumerate(["normal", "angry"]):
        library.add_recording("Secret Name", mood, make_wav(f"{i}.wav", 200 + 100 * i, 1.0), f"Private line {i}")
    return VoiceService(library, [SpeechT5Backend(), cloud.CloudBackend(poll_seconds=0.05)])


def cloud_train(service, **options):
    return service.train("Secret Name", **{"device": "runpod", "budget": 2, "approved": True, "steps": 20, **options})


def alive(app):
    return [r for r in app.provider.list_resources() if r.status != "terminated"]


def test_cloud_training_returns_a_voice_that_speaks_locally(service, start_controller, library, make_wav):
    app = start_controller()
    library.add_recording("Secret Name", "angry", make_wav("short.wav", 900, 0.2), "Private line too short")
    messages = []
    model = cloud_train(service, progress=messages.append)
    assert (model.device, model.backend, model.moods) == ("runpod", "speecht5", ("angry", "normal"))
    assert (model.details["steps"], model.details["clips"], model.details["gpu"]) == (20, 2, "NVIDIA RTX A4000")
    assert service.speak("Secret Name", "angry", "A new phrase").stat().st_size > 44
    (job,) = app.jobs.list()
    assert (job.name, job.project, job.outcome) == ("funny-voice-train", "funny-voice", "succeeded")
    assert alive(app) == []
    # Names and dialogue stay out of everything the controller records in its database.
    record = app.jobs.spec(job.job_id).canonical_json() + json.dumps(app.jobs.events(job.job_id)) + " ".join(messages)
    assert "Step 20 of 20" in record
    assert not any(secret in record for secret in SECRETS)


ENGINE = '''
import json, pathlib, sys, time
r = json.loads(sys.stdin.readline())
print("Private line printed by a library")
print("Private line logged by a library", file=sys.stderr)
say = lambda **m: print("@@" + json.dumps(m), flush=True)
if r["steps"] == 13: say(error="it broke"); sys.exit()
assert all(pathlib.Path(c["audio"]).is_file() and c["text"] for c in r["clips"]) and pathlib.Path(r["work"]).is_dir()
assert pathlib.Path(r["reference_audio"]).is_file()
(pathlib.Path(r["model"]) / "weights").mkdir()
def save(step):
    (pathlib.Path(r["model"]) / "weights" / "model.safetensors").write_bytes(b"step %d" % step)
    say(saved={"steps": step, "stopped": f"Stopped at step {step} of {r['steps']}."})
if r["steps"] == 17:
    save(6); time.sleep(1); save(12); time.sleep(1); sys.exit(3)
if r["steps"] == 1000:
    for step in range(1, 1000):
        save(step); time.sleep(2)
say(progress="Step 5 of 5")
(pathlib.Path(r["model"]) / "weights" / "model.safetensors").write_bytes(b"trained" * 1000)
(pathlib.Path(r["model"]) / "weights" / "README.md").write_text("not part of the voice")
say(done={"steps": r["steps"], "clip_count": len(r["clips"])})
'''


@pytest.fixture
def engine_service(tmp_path, library, make_wav):
    def build(name, backend):
        folder = tmp_path / "engines" / name
        (folder / ".venv").mkdir(parents=True)
        (folder / "worker.py").write_text(ENGINE, encoding="utf-8")
        (folder / "requirements.txt").write_text("--extra-index-url https://example.com\npytest\n", encoding="utf-8")

        class FakeWorker(Worker):
            python = Path(sys.executable)

        for i in range(6):
            library.add_recording("Secret Name", "normal" if i % 2 else "angry", make_wav(f"{i}.wav", 200 + i, 11), f"Private line {i}")
        local = ExternalBackend(Engine(name, name, "none"), FakeWorker(name, tmp_path / "engines"), True)
        return VoiceService(library, [SpeechT5Backend(), cloud.CloudBackend(0.05), local, backend(local, poll_seconds=0.05)])

    return build


@pytest.fixture
def f5(engine_service):
    return engine_service("f5", cloud.CloudF5Backend)


def test_f5_can_be_tuned_in_the_cloud(f5, start_controller):
    """Owner request 2026-12-27: the choice to fine-tune F5-TTS on RunPod."""
    app = start_controller()
    plan = f5.cloud_plan("Secret Name", 1, engine="f5-tuned")
    assert 0 < plan["max_cost"] <= 1
    model = cloud_train(f5, engine="f5-tuned", budget=1, steps=5)
    assert (model.device, model.backend, model.moods) == ("runpod", "f5-tuned", ("angry", "normal"))
    assert (model.path / "weights" / "model.safetensors").read_bytes() == b"trained" * 1000
    assert (model.path / "references.json").is_file() and not (model.path / "done.json").exists()
    assert model.details["clip_count"] == 6 and model.details["gpu"] == "NVIDIA RTX A4000"
    (job,) = app.jobs.list()
    spec = app.jobs.spec(job.job_id)
    assert spec.image == cloud.CloudF5Backend.image and alive(app) == []
    record = spec.canonical_json() + json.dumps(app.jobs.events(job.job_id))
    assert "Step 5 of 5" in record and not any(secret in record for secret in SECRETS)


def test_qwen_comes_back_in_parts(engine_service, start_controller, tmp_path):
    """Owner request 2026-12-27. Its voice is larger than the controller lets one file be."""
    qwen = engine_service("qwen3", cloud.CloudQwenBackend)
    scripts = tmp_path / "engines" / "qwen3" / "vendor" / "Qwen3-TTS" / "finetuning"
    scripts.mkdir(parents=True)
    (scripts / "official.py").write_text("")
    with (tmp_path / "engines" / "qwen3" / "worker.py").open("a") as worker:
        worker.write('assert (pathlib.Path(__file__).parent / "vendor/Qwen3-TTS/finetuning/official.py").is_file()\n')
    app = start_controller(transfer={"max_output_bytes": 3000})
    model = cloud_train(qwen, engine="qwen3-tuned", budget=1, steps=6)
    assert (model.device, model.backend) == ("runpod", "qwen3-tuned")
    assert (model.path / "weights" / "model.safetensors").read_bytes() == b"trained" * 1000
    assert not (model.path / "weights" / "README.md").exists()
    assert len(app.jobs.spec(app.jobs.list()[0].job_id).outputs) == 3 and alive(app) == []


def kept_step(model):
    assert (model.path / "weights" / "model.safetensors").read_bytes() == b"step %d" % model.details["steps"]
    assert not (model.path / "done.json").exists() and (model.path / "references.json").is_file()
    return model.details["steps"]


def test_stopping_a_cloud_run_keeps_the_voice_so_far(f5, start_controller):
    """Owner request 2026-12-28: training can be stopped, here or on RunPod, without losing its work."""
    app = start_controller(live=True)
    pressed, messages = [], []

    def progress(message):
        messages.append(message)
        jobs = app.jobs.list()
        if not pressed and jobs and app.jobs.manifest(jobs[0].job_id)["checkpoints"]:
            pressed.append(cloud.CloudBackend(0.05)._latest_save(jobs[0].job_id))

    model = cloud_train(f5, engine="f5-tuned", budget=1, steps=1000, progress=progress, stopping=lambda: bool(pressed))
    before = pressed[0]["number"] if pressed[0] else 0
    assert before < kept_step(model) < 1000  # Waited for a save made after the button was pressed.
    assert model.details["stopped"] == f"Stopped at step {model.details['steps']} of 1000."
    assert any("Stopping after the next save" in message for message in messages)
    assert finished(app).outcome == "cancelled" and alive(app) == []


def test_losing_the_rented_computer_keeps_the_latest_save(f5, start_controller):
    app = start_controller(live=True)

    def progress(message):
        jobs = app.jobs.list()
        if jobs and cloud.CloudBackend(0.05)._latest_save(jobs[0].job_id):
            for resource in alive(app):
                app.provider.terminate_instance(resource.provider_id)

    model = cloud_train(f5, engine="f5-tuned", budget=1, steps=1000, progress=progress)
    assert kept_step(model) >= 1 and "Cloud training ended without a voice" not in model.details["stopped"]
    assert "Stopped at step" in model.details["stopped"] and "lost" in model.details["stopped"]


def test_a_crash_on_the_rented_computer_keeps_the_latest_save(f5, start_controller):
    start_controller()
    model = cloud_train(f5, engine="f5-tuned", budget=1, steps=17)
    assert kept_step(model) == 12 and "stopped unexpectedly" in model.details["stopped"]


def test_a_crash_or_time_limit_in_cloud_speecht5_keeps_its_progress(service, start_controller, monkeypatch):
    monkeypatch.setattr(cloud, "_SENDING_MINUTES", cloud.MAX_RUNTIME_MINUTES)  # Leaves no time to train.
    start_controller()
    model = cloud_train(service)
    assert model.details["steps"] == 1 and model.details["stopped"] == "Stopped at step 1 of 20."
    assert service.speak("Secret Name", "angry", "Hi").is_file()


def test_a_failed_f5_run_says_why_and_saves_nothing(f5, start_controller):
    app = start_controller()
    with pytest.raises(BackendError, match="it broke"):
        cloud_train(f5, engine="f5-tuned", budget=1, steps=13)
    assert f5.library.list_models() == [] and alive(app) == []


def test_f5_is_only_offered_for_runpod_when_installed_here(f5, tmp_path, monkeypatch):
    monkeypatch.setenv("CGC_TOKEN", "x")
    assert f5.device_problem("runpod", "f5-tuned") is None
    missing = ExternalBackend(Engine("gone", "Gone", "none"), Worker("gone", tmp_path), True)
    assert "setup.bat" in VoiceService(f5.library, [cloud.CloudF5Backend(missing)]).device_problem("runpod", missing.name)


def test_job_reserves_no_more_than_the_budget_and_keeps_nothing_in_the_cloud(service, start_controller):
    app = start_controller()
    plan = service.cloud_plan("Secret Name", 2)
    assert (plan["gpu"], plan["price_per_hour"], plan["recordings"]) == ("NVIDIA RTX A4000", 0.25, 2)
    assert 0 < plan["max_cost"] <= 2 and plan["max_minutes"] > 0
    assert app.jobs.list() == []
    cloud_train(service)
    spec = app.jobs.spec(app.jobs.list()[0].job_id)
    assert float(spec.limits.max_total_usd) <= 2 and float(spec.limits.max_hourly_rate_usd) <= 0.75
    assert not spec.storage.persistent and not spec.model_cache.persistent and spec.resources.temp_volume_gb == 0


def test_upload_leaves_out_names(service, tmp_path):
    from funny_voice_trainer.backends import TrainingJob

    dataset = service.library.export_dataset()
    job = TrainingJob(service.library.get_speaker("Secret Name"), dataset, tmp_path, "runpod", print)
    cloud._write_bundle(tmp_path / "b.zip", job, cloud.CloudBackend().worker_limits)
    with zipfile.ZipFile(tmp_path / "b.zip") as bundle:
        assert not any(b"Secret Name" in bundle.read(name) for name in bundle.namelist())


def test_nothing_is_submitted_without_approval_or_budget(service, start_controller):
    app = start_controller()
    with pytest.raises(ApprovalRequired):
        cloud_train(service, approved=False)
    with pytest.raises(BackendError, match="budget"):
        cloud_train(service, budget=0.05)
    assert app.jobs.list() == []


def test_controller_budget_is_the_final_word(service, start_controller):
    from cloud_gpu_controller.policy import Policy

    app = start_controller()
    policy = app.policy_store.load().model_dump(mode="json")
    policy["budgets"] = {"global_usd": "0.10", "projects": {"funny-voice": "0.10"}}
    app.policy_store.save(Policy.model_validate(policy))
    with pytest.raises(BackendError, match="budget exceeded"):
        cloud_train(service)
    assert app.jobs.list() == [] and alive(app) == []


def test_setup_problems_are_explained(service, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("CGC_TOKEN", raising=False)
    with pytest.raises(BackendUnavailable, match="CGC_TOKEN"):
        cloud_train(service)
    monkeypatch.setenv("CGC_TOKEN", "wrong")
    monkeypatch.setenv("CGC_SERVER", "http://127.0.0.1:9")
    with pytest.raises(BackendUnavailable, match="not running"):
        cloud_train(service)
    monkeypatch.setenv("CGC_SERVER", "http://example.com")
    with pytest.raises(BackendUnavailable, match="https"):
        cloud_train(service)


def test_wrong_token_is_refused(service, start_controller, monkeypatch):
    start_controller()
    monkeypatch.setenv("CGC_TOKEN", "wrong")
    with pytest.raises(BackendUnavailable, match="CGC_TOKEN"):
        cloud_train(service)


def finished(app):
    for _ in range(200):
        (job,) = app.jobs.list()
        if job.state in ("TERMINATED", "RECONCILED"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job stuck in {job.state}")


def test_cancelling_ends_the_job(service, start_controller):
    app = start_controller()

    def stop(message):
        if "Renting" in message or "Training" in message:
            raise TrainingCancelled("stopped")

    with pytest.raises(TrainingCancelled):
        cloud_train(service, progress=stop)
    assert finished(app).cancel_requested
    assert alive(app) == [] and service.library.list_models() == []


def test_failed_training_is_reported_and_cleaned_up(service, start_controller, monkeypatch, tmp_path):
    app = start_controller()
    monkeypatch.setenv("FUNNY_VOICE_BASE_MODEL", str(tmp_path / "nowhere"))
    with pytest.raises(BackendError, match="base speech model"):
        cloud_train(service)
    assert finished(app).outcome == "failed"
    assert alive(app) == [] and service.library.list_models() == []


def test_nothing_is_rented_while_a_required_watchdog_is_unreachable(service, start_controller, tmp_path):
    (tmp_path / "watchdog.token").write_text("x" * 64)
    app = start_controller(watchdog={"url": "http://127.0.0.1:9", "token_file": str(tmp_path / "watchdog.token"),
                                     "required": True, "timeout_seconds": 0.2})
    seen = []

    def stop(message):
        seen.append(message)
        if len(seen) > 6:
            raise TrainingCancelled("stopped")

    with pytest.raises(TrainingCancelled):
        cloud_train(service, progress=stop)
    assert finished(app).create_attempts == 0
