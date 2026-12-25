"""Fine-tuning on a rented RunPod GPU through REST API v2.

A pod is created only from ``RunPodBackend.train``, which the service calls only
after explicit approval. Billing is bounded four ways: the pod is deleted when
training ends for any reason; the worker exits at a deadline derived from the
budget; the pod deletes itself when the worker exits; and RunPod stops the pod at
``stopAt`` even if none of that happened.
"""

import hashlib
import http.client
import json
import secrets
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path, PurePosixPath

from .backends import SynthesisRequest, TrainingJob, TrainingResult, VoiceBackend
from .config import setting
from .engines import SpeechT5Backend, read_result
from .errors import BackendError, BackendUnavailable

API = "https://api.runpod.io"
PROXY = "https://{pod}-8000.proxy.runpod.net"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
CLOUD_STEPS = 3000
NAME_PREFIX = "funny-voice-"
MAX_MINUTES = 120
MIN_MINUTES = 15
_MIN_GPU_MEMORY_GB = 16
_CHUNK = 16 << 20
_PACKAGES = ("transformers", "safetensors", "sentencepiece", "soundfile", "soxr")
_RESULT_SUFFIXES = {".json", ".safetensors", ".model", ".txt"}  # No formats that can run code when loaded.
_HEADERS = {"User-Agent": "voice-trainer/1.0"}  # The proxy's firewall rejects Python's default.


class _HttpError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


def _request(method: str, url: str, *, headers: dict, body: bytes | None = None, timeout: float = 60) -> bytes:
    request = urllib.request.Request(url, body, {**_HEADERS, **headers}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            detail = str(json.loads(raw).get("detail") or json.loads(raw).get("error") or error.reason)
        except (ValueError, AttributeError):
            detail = str(error.reason)
        raise _HttpError(error.code, detail) from error
    except (OSError, http.client.HTTPException) as error:
        raise _HttpError(0, f"connection failed: {error}") from error


class RunPodBackend(VoiceBackend):
    name = SpeechT5Backend.name  # Models trained here are ordinary SpeechT5 voices, spoken locally.
    devices = ("runpod",)

    def __init__(self, api: str = API, proxy: str = PROXY, poll_seconds: float = 3.0):
        self._api_url, self._proxy, self._poll = api, proxy, poll_seconds

    def check_ready(self) -> None:
        if not setting("RUNPOD_API_KEY"):
            raise BackendUnavailable(
                "RunPod needs an API key. Add a line RUNPOD_API_KEY=your-key to the .env file in the app's folder."
            )

    def synthesize(self, request: SynthesisRequest) -> None:
        raise BackendUnavailable("Speech is generated on this computer, not on RunPod.")

    def quote(self, budget: float) -> dict:
        gpu = self._cheapest_gpu()
        price = gpu["price"]["secure"]
        # A tenth is held back for disk charges and shutdown time.
        minutes = min(MAX_MINUTES, int(budget * 0.9 / price * 60))
        if minutes < MIN_MINUTES:
            raise BackendError(
                f"US${budget:.2f} buys only {minutes} minutes on the cheapest suitable computer"
                f" (US${price:.2f} an hour). At least {MIN_MINUTES} minutes are needed."
            )
        return {"gpu": gpu["name"], "gpu_id": gpu["id"], "price_per_hour": price, "max_minutes": minutes}

    def train(self, job: TrainingJob) -> TrainingResult:
        if job.budget is None:
            raise BackendError("A cloud run needs a budget.")
        plan = self.quote(job.budget)
        # Outside the output folder, which becomes the saved model.
        with tempfile.TemporaryDirectory(dir=job.output_dir.parent) as folder:
            bundle = Path(folder) / "bundle.zip"
            self._write_bundle(bundle, job)
            job.progress(f"Renting {plan['gpu']} for up to {plan['max_minutes']} minutes...")
            name = NAME_PREFIX + secrets.token_hex(6)
            token = secrets.token_urlsafe(32)
            pod = None
            try:
                pod = self._create_pod(name, token, plan)
                if pod.get("cost") and pod["cost"] > plan["price_per_hour"] * 1.01:
                    raise BackendError("RunPod charged more than the quoted price, so the run was stopped.")
                worker = _Worker(self._proxy.format(pod=pod["id"]), token, job.progress, self._poll)
                worker.wait_until_ready(lambda: self._pod_status(pod["id"]))
                worker.upload(bundle)
                job.progress("Training on the rented computer...")
                status = worker.wait_until_trained()
                archive = Path(folder) / "result.zip"
                worker.download(archive, status["size"], status["sha256"])
            finally:
                self._clean_up(name, pod, job.progress, plan["max_minutes"])
            _extract(archive, job.output_dir)
        result = read_result(job.output_dir)
        return TrainingResult(result.moods, {**result.details, "gpu": plan["gpu"]})

    def leftovers(self) -> list[dict]:
        """Pods created by this app that still exist."""
        self.check_ready()
        pods, cursor = [], ""
        while True:
            page = self._api("GET", f"/v2/pods?limit=100{cursor}")
            pods += [p for p in page["pods"] if p["name"].startswith(NAME_PREFIX) and p["status"] != "TERMINATED"]
            pagination = page.get("pagination") or {}
            if not pagination.get("hasNextPage"):
                return pods
            cursor = f"&cursor={pagination['nextCursor']}"

    def terminate(self, pod_id: str) -> None:
        for attempt in range(5):
            try:
                self._call("DELETE", f"/v2/pods/{pod_id}")
                return
            except _HttpError as error:
                if error.status == 404:
                    return
                if attempt == 4:
                    raise BackendError(f"Computer {pod_id} could not be deleted: {error}") from error
                time.sleep(min(self._poll * 2**attempt, 20))

    def _cheapest_gpu(self) -> dict:
        query = "include=AVAILABILITY&product=POD&cloud=SECURE&minCudaVersion=12.8"
        usable = [
            gpu
            for gpu in self._api("GET", f"/v2/catalog/gpus?{query}")["gpus"]
            if gpu.get("manufacturer", "").upper() == "NVIDIA"
            and gpu["memory"] >= _MIN_GPU_MEMORY_GB
            and gpu.get("availability", "NONE") != "NONE"
            and (gpu["price"].get("secure") or 0) > 0
        ]
        if not usable:
            raise BackendError("RunPod has no suitable computers free right now. Try again later or train here.")
        return min(usable, key=lambda gpu: gpu["price"]["secure"])

    def _create_pod(self, name: str, token: str, plan: dict) -> dict:
        seconds = plan["max_minutes"] * 60
        body = {
            "name": name,
            "image": IMAGE,
            "cloud": "SECURE",
            "gpu": {"id": plan["gpu_id"], "count": 1, "minCudaVersion": "12.8"},
            "disk": 30,
            "ports": ["8000/http"],
            "env": {"WORKER_TOKEN": token, "WORKER_SECONDS": str(seconds)},
            "entrypoint": ["python3"],
            "cmd": ["-u", "-c", Path(__file__).with_name("cloud_worker.py").read_text(encoding="utf-8")],
            "restarts": {"policy": "NEVER", "terminateOnExit": True},
            "stopAt": (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="seconds"),
        }
        for attempt in range(3):
            try:
                # The key makes a repeat return the first pod rather than rent a second one.
                return self._call("POST", "/v2/pods", body, {"Idempotency-Key": name})
            except _HttpError as error:
                if (error.status and error.status < 500) or attempt == 2:
                    raise BackendError(f"RunPod could not start a computer: {error}") from error
                time.sleep(self._poll)
        raise AssertionError("unreachable")

    def _pod_status(self, pod_id: str) -> str:
        try:
            return self._call("GET", f"/v2/pods/{pod_id}")["status"]
        except _HttpError as error:
            return "TERMINATED" if error.status == 404 else "UNKNOWN"

    def _clean_up(self, name: str, pod: dict | None, progress: Callable[[str], None], minutes: int) -> None:
        try:
            # Without an ID, creation failed, but RunPod may still have made the pod.
            ids = [pod["id"]] if pod else [p["id"] for p in self.leftovers() if p["name"] == name]
            for pod_id in ids:
                self.terminate(pod_id)
        except BackendError as error:
            raise BackendError(
                f"{error} It is set to delete itself within {minutes} minutes, but check now with:"
                " python voice.py cloud-cleanup, or at console.runpod.io."
            ) from error

    def _call(self, method: str, path: str, body: dict | None = None, headers: dict | None = None) -> dict:
        raw = _request(
            method,
            self._api_url + path,
            headers={
                "Authorization": f"Bearer {setting('RUNPOD_API_KEY')}",
                "Content-Type": "application/json",
                **(headers or {}),
            },
            body=json.dumps(body).encode() if body is not None else None,
        )
        return json.loads(raw) if raw else {}

    def _api(self, method: str, path: str) -> dict:
        try:
            return self._call(method, path)
        except _HttpError as error:
            if error.status in (401, 403):
                raise BackendError("RunPod rejected the API key. Check RUNPOD_API_KEY in the .env file.") from error
            raise BackendError(f"RunPod request failed: {error}") from error

    @staticmethod
    def _write_bundle(path: Path, job: TrainingJob) -> None:
        """Pack the code, audio and dialogue. Names and other metadata stay on this computer."""
        source = Path(__file__).parent
        options = {
            "steps": job.steps or CLOUD_STEPS,
            "requirements": [f"{package}=={version(package)}" for package in _PACKAGES],
        }
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("job.json", json.dumps(options))
            for module in source.glob("*.py"):
                bundle.write(module, f"src/{source.name}/{module.name}")
            rows = []
            for line in (job.dataset.path / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                rows.append(json.dumps({key: row[key] for key in ("audio", "text", "mood")}))
                bundle.write(job.dataset.path / row["audio"], f"dataset/{row['audio']}")
            bundle.writestr("dataset/metadata.jsonl", "\n".join(rows))


class _Worker:
    """Client for cloud_worker.py. The proxy limits each request to 100 seconds, so files go in chunks."""

    def __init__(self, url: str, token: str, progress: Callable[[str], None], poll: float):
        self._url, self._headers, self._progress, self._poll = url, {"X-Worker-Token": token}, progress, poll

    def _send(self, method: str, path: str, body: bytes | None = None) -> bytes:
        return _request(method, self._url + path, headers=self._headers, body=body, timeout=95)

    def _persist(self, action: Callable[[], bytes]) -> bytes:
        """Ride out short network interruptions."""
        for attempt in range(8):
            try:
                return action()
            except _HttpError as error:
                if error.status in (403, 409) or attempt == 7:
                    raise BackendError(f"Lost contact with the rented computer: {error}") from error
                self._progress("Connection hiccup, trying again...")
                time.sleep(min(self._poll * (attempt + 1), 15))
        raise AssertionError("unreachable")

    def wait_until_ready(self, pod_status: Callable[[], str], limit: float = 720) -> None:
        started = time.monotonic()
        while time.monotonic() - started < limit:
            try:
                self._send("GET", "/status")
                return
            except _HttpError:
                pass
            status = pod_status()
            if status in ("EXITED", "ERROR", "TERMINATED"):
                raise BackendError(f"The rented computer failed to start ({status}).")
            self._progress(f"Waiting for the rented computer to start ({time.monotonic() - started:.0f}s)...")
            time.sleep(self._poll * 3)
        raise BackendError("The rented computer took too long to start.")

    def upload(self, bundle: Path) -> None:
        total, offset = bundle.stat().st_size, 0
        with bundle.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            while offset < total:
                self._progress(f"Uploading recordings ({100 * offset // total}%)...")
                stream.seek(offset)
                chunk = stream.read(_CHUNK)
                offset = json.loads(self._persist(lambda: self._send("PUT", f"/upload?offset={offset}", chunk)))["size"]
        self._persist(lambda: self._send("POST", f"/start?sha256={digest}"))

    def wait_until_trained(self) -> dict:
        seen, last = 0, time.monotonic()
        while True:
            status = json.loads(self._persist(lambda: self._send("GET", f"/status?from={seen}")))
            for line in status["lines"]:
                self._progress(line)
                last = time.monotonic()
            seen += len(status["lines"])
            if status["state"] == "done":
                return status
            if status["state"] == "failed":
                raise BackendError(f"Training failed on the rented computer: {status['error']}")
            if time.monotonic() - last > 10:  # Also gives the user a chance to cancel.
                self._progress("Still working...")
                last = time.monotonic()
            time.sleep(self._poll)

    def download(self, target: Path, size: int, digest: str) -> None:
        with target.open("wb") as stream:
            while stream.tell() < size:
                offset = stream.tell()
                self._progress(f"Downloading the voice ({100 * offset // size}%)...")
                chunk = self._persist(lambda: self._send("GET", f"/result?offset={offset}&length={_CHUNK}"))
                if not chunk:
                    raise BackendError("The trained voice could not be downloaded completely.")
                stream.write(chunk)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise BackendError("The downloaded voice was damaged. Nothing was saved.")


def _extract(archive: Path, folder: Path) -> None:
    with zipfile.ZipFile(archive) as result:
        for entry in result.infolist():
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename or path.suffix not in _RESULT_SUFFIXES:
                raise BackendError(f"The rented computer returned an unexpected file: {entry.filename}")
            target = folder.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with result.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
