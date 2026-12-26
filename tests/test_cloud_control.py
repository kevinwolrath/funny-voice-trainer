"""Owner request 2026-12-26: start and stop the GPU controller from the website.

Runs the controller's real programs on its own offline simulator. Nothing contacts RunPod.
"""

import json
import os
import socket
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("psutil")
CHECKOUT = Path(os.environ.get("CLOUD_GPU_CONTROLLER") or Path(__file__).resolve().parents[2] / "cloud-gpu-controller")
CGC = CHECKOUT / ".venv" / ("Scripts/cgc.exe" if os.name == "nt" else "bin/cgc")
if not CGC.is_file():
    pytest.skip("cloud-gpu-controller is not installed beside this checkout", allow_module_level=True)

from funny_voice_trainer import BackendError, BackendUnavailable, ConflictError, cloud  # noqa: E402
from funny_voice_trainer.cloud_control import CloudControl  # noqa: E402


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def listening(port):
    with socket.socket() as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", port)) == 0


@pytest.fixture
def backend(tmp_path, monkeypatch):
    port, watchdog_port = free_port(), free_port()
    (tmp_path / "watchdog.token").write_text("a" * 64)
    policy = {
        "schema_version": 1,
        "limits": {"max_hourly_rate_usd": "0.75", "max_runtime_minutes": 60, "max_gpus_per_job": 1, "max_concurrent_gpus": 1},
        "budgets": {"global_usd": "2.00", "projects": {"funny-voice": "2.00"}},
        "pricing": {"max_price_age_seconds": 900, "max_storage_rate_age_seconds": 7776000},
        "overhead": {"provisioning_minutes": 8, "teardown_minutes": 5, "container_start_minutes": 7, "model_download_mbps": 100,
                     "transfer_mbps": 10, "default_output_mb": 1, "safety_margin_percent": 20},
        "storage": {"allow_persistent_storage": False, "allow_persistent_model_cache": False},
        "live_mode_enabled": False,
    }
    folders = [tmp_path / "main", tmp_path / "watchdog"]
    for folder in folders:
        (folder / "state").mkdir(parents=True)
        (folder / "policy.json").write_text(json.dumps(policy))
        (folder / "admin-config.json").write_text(json.dumps({
            "schema_version": 1, "install_id": "switchtest", "database": "state/controller.db", "policy": "policy.json",
            "provider": {"kind": "simulator", "simulator": {"state": "../sim.db"}},
            "watchdog": {"url": f"http://127.0.0.1:{watchdog_port}", "token_file": "../watchdog.token", "required": True,
                         "listen_host": "127.0.0.1", "listen_port": watchdog_port},
            "transfer": {"max_output_bytes": 805306368},
            "service": {"host": "127.0.0.1", "port": port},
        }))
    control = CloudControl(*folders, CGC)
    created = subprocess.run(
        [CGC, "admin", "token-create", "--config", folders[0] / "admin-config.json", "--name", "app", "--project", "funny-voice"],
        capture_output=True, text=True, check=True,
    )
    monkeypatch.setenv("CGC_TOKEN", next(word for word in created.stdout.split() if len(word) > 30))
    monkeypatch.setenv("CGC_SERVER", f"http://127.0.0.1:{port}")
    backend = cloud.CloudBackend(control=control)
    backend.ports = port, watchdog_port
    # The live safety check only accepts a RunPod deployment, so it is replaced here.
    backend.checked = []
    monkeypatch.setattr(control, "preflight", backend.checked.append)
    yield backend
    control.stop()


def test_start_and_stop(backend, tmp_path):
    assert not backend.control.running
    backend.start_controller()
    assert backend.control.running and all(listening(port) for port in backend.ports)
    assert [spec["name"] for spec in backend.checked] == [cloud.JOB_NAME]
    approval = json.loads((tmp_path / "main" / "live-approval.json").read_text())
    exception = approval["supervised_batch_watchdog_exception"]
    assert (approval["approved_total_usd"], exception["max_job_usd"]) == ("2.00", "1.00")
    # Another copy of the website, or this one after a restart, sees and can stop the same programs.
    again = CloudControl(tmp_path / "main", tmp_path / "watchdog", CGC)
    assert again.running
    backend.stop_controller()
    assert not again.running and not any(listening(port) for port in backend.ports)


def test_failed_safety_check_leaves_nothing_running(backend, monkeypatch):
    def refuse(spec):
        raise BackendError("The controller's safety check said no")

    monkeypatch.setattr(backend.control, "preflight", refuse)
    with pytest.raises(BackendError, match="said no"):
        backend.start_controller()
    assert not backend.control.running and not any(listening(port) for port in backend.ports)


def test_no_stop_while_a_rented_computer_may_exist(backend, monkeypatch):
    backend.start_controller()
    real = backend._json
    monkeypatch.setattr(backend, "_json", lambda *a, **k: {"jobs": [{"state": "TERMINATED"}, {"state": "TERMINATING"}]})
    with pytest.raises(ConflictError):
        backend.stop_controller()
    monkeypatch.setattr(backend, "_json", real)
    monkeypatch.setenv("CGC_SERVER", "http://127.0.0.1:9")
    with pytest.raises(BackendUnavailable, match="not certain"):
        backend.stop_controller()
    assert backend.control.running
