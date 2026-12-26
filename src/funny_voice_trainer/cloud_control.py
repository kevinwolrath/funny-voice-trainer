"""Starts and stops this project's cloud-gpu-controller deployment for the website.

Nothing here rents a computer or changes the controller's limits. Starting records what
the owner confirmed on the website, runs the controller, its supervisor and its watchdog,
and leaves them running only if the controller's own live safety check passes.
"""

import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config
from .errors import BackendError, BackendUnavailable

TOTAL_USD, MAX_JOB_USD, MAX_EXPOSURE_USD = "2.00", "1.00", "15.00"
_APPROVAL_HOURS = 12
# The watchdog first: nothing may be rented without it.
_PROGRAMS = {"watchdog": ["watchdog", "run"], "supervisor": ["supervisor", "run"], "controller": ["serve"]}


class CloudControl:
    def __init__(self, deployment: Path, watchdog: Path, cgc: Path):
        self._deployment, self._watchdog, self._cgc = deployment, watchdog, cgc
        self._state = deployment / "state"
        self._record = self._state / "website-processes.json"
        self._lock = threading.Lock()

    @classmethod
    def find(cls) -> "CloudControl | None":
        """The deployment in the controller checkout beside this one, if it has been set up."""
        root = Path(config.setting("CLOUD_GPU_CONTROLLER") or config.PROJECT_ROOT.parent / "cloud-gpu-controller")
        cgc = root / ".venv" / ("Scripts/cgc.exe" if os.name == "nt" else "bin/cgc")
        control = cls(root / "local" / "funny-voice", root / "local" / "funny-voice-watchdog", cgc)
        parts = [cgc, *(folder / "admin-config.json" for folder in (control._deployment, control._watchdog))]
        return control if all(part.is_file() for part in parts) else None

    @property
    def running(self) -> bool:
        return len(self._processes()) == len(_PROGRAMS)

    def approve(self, job_name: str) -> None:
        """Record the owner's confirmations. Call only after they ticked every statement."""
        now = datetime.now(timezone.utc).replace(microsecond=0)
        approval = {
            "schema_version": 1,
            "approved_by": "owner",
            "approved_at": now.isoformat(),
            "prepaid_balance_confirmed": True,
            "auto_pay_disabled_confirmed": True,
            "accept_postpaid": False,
            "approved_total_usd": TOTAL_USD,
            "independent_watchdog_confirmed": False,
            "no_persistent_storage_confirmed": True,
            "supervised_batch_watchdog_exception": {
                "scope": "supervised_zero_storage_batch",
                "accepted_by": "owner",
                "expires_at": (now + timedelta(hours=_APPROVAL_HOURS)).isoformat(),
                "reason": "Confirmed by the owner on the Funny Voice Trainer website.",
                "approved_aggregate_usd": TOTAL_USD,
                "max_job_usd": MAX_JOB_USD,
                "max_prepaid_exposure_usd": MAX_EXPOSURE_USD,
                "provider_backstops_confirmed": True,
                "allowed_job_names": [job_name],
            },
        }
        (self._deployment / "live-approval.json").write_text(json.dumps(approval, indent=2) + "\n", encoding="utf-8")

    def start(self, safety_check) -> None:
        """Start whatever is not running, then keep it only if ``safety_check`` does not raise."""
        import psutil

        with self._lock:
            kept = self._processes()
            started = {}
            try:
                for name, command in _PROGRAMS.items():
                    if name not in kept:
                        started[name] = psutil.Process(self._launch(name, command).pid)
                        self._save({**kept, **started})
                self._wait_until_ready(started)
                safety_check()
            except BaseException:
                self._end(started)
                self._save(kept)
                raise

    def stop(self) -> None:
        """Call only when no job can still own a rented computer."""
        with self._lock:
            self._end(self._processes())
            self._save({})

    def preflight(self, spec: dict) -> None:
        """Run the controller's read-only live safety check on this job."""
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder) / "job.json"
            job.write_text(json.dumps(spec), encoding="utf-8")
            result = subprocess.run(
                [str(self._cgc), "admin", "live-preflight", "--config", str(self._deployment / "admin-config.json"),
                 "--job", str(job), "--approval", str(self._deployment / "live-approval.json")],
                capture_output=True, text=True, encoding="utf-8", errors="replace", env=_environment(), timeout=180,
            )
        try:
            report = json.loads(result.stdout)
        except ValueError:
            raise BackendError(f"The controller's safety check could not run: {result.stderr.strip()[-500:]}") from None
        if result.returncode or not report["ok"]:
            raise BackendError("The controller's safety check said no: " + "; ".join(report["problems"]))

    def _processes(self) -> dict:
        """The programs started here that are still running."""
        try:
            import psutil

            record = json.loads(self._record.read_text(encoding="utf-8"))
        except (ImportError, OSError, ValueError):
            return {}
        found = {}
        for name, (pid, created) in record.items():
            try:
                process = psutil.Process(pid)
                # The start time tells it apart from a later program given the same number.
                if process.create_time() == created and process.status() != psutil.STATUS_ZOMBIE:
                    found[name] = process
            except psutil.Error:
                pass
        return found

    def _save(self, processes: dict) -> None:
        record = {name: (process.pid, process.create_time()) for name, process in processes.items()}
        self._record.write_text(json.dumps(record), encoding="utf-8")

    def _launch(self, name: str, command: list[str]) -> subprocess.Popen:
        # Apart from this app, so closing the website cannot stop the safeguards during a run.
        if os.name == "nt":
            apart = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        else:
            apart = {"start_new_session": True}
        folder = self._watchdog if name == "watchdog" else self._deployment
        self._state.mkdir(exist_ok=True)
        with (self._state / f"{name}.log").open("ab") as log:
            return subprocess.Popen(
                [str(self._cgc), *command, "--config", str(folder / "admin-config.json")],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=_environment(), cwd=folder, **apart,
            )

    def _wait_until_ready(self, started: dict) -> None:
        settings = json.loads((self._deployment / "admin-config.json").read_text(encoding="utf-8"))
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            ended = started.keys() - self._processes().keys()
            if ended:
                name = min(ended)
                raise BackendUnavailable(f"The {name} stopped straight away. Details: {self._state / name}.log")
            try:
                with opener.open(f"http://127.0.0.1:{settings['service']['port']}/v1/health", timeout=3):
                    return
            except OSError:
                time.sleep(0.3)
        raise BackendUnavailable("The GPU controller did not start within a minute.")

    @staticmethod
    def _end(processes: dict) -> None:
        import psutil

        for name in reversed(_PROGRAMS):
            if name in processes:
                try:
                    family = [*processes[name].children(recursive=True), processes[name]]
                except psutil.Error:
                    continue
                for process in family:
                    try:
                        process.terminate()
                    except psutil.Error:
                        pass
                psutil.wait_procs(family, timeout=10)


def _environment() -> dict[str, str]:
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("CGC_", "RUNPOD", "PYTHON"))}
    return {**kept, "CGC_ALLOW_LIVE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
