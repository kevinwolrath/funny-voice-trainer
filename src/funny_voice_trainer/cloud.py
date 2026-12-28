"""Fine-tuning on a rented GPU through cloud-gpu-controller.

The controller, a separate program on this computer, holds the RunPod credentials and
owns pricing, budgets, deadlines, its watchdog and deleting the rented computer. This
module only builds a job, submits it with a project-scoped token and collects the voice.
It is called only after explicit approval.
"""

import hashlib
import http.client
import json
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections.abc import Callable
from decimal import ROUND_UP, Decimal
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

from .backends import SynthesisRequest, TrainingJob, TrainingResult, VoiceBackend
from .cloud_control import MAX_JOB_USD, CloudControl
from .cloud_worker import RESULT_SUFFIXES, SAVE_FOLDERS, part_names
from .config import setting
from .engines import SpeechT5Backend, read_result
from .errors import BackendError, BackendUnavailable, ConflictError, TrainingCancelled
from .external import ExternalBackend, Worker

DEFAULT_SERVER = "http://127.0.0.1:8785"
PROJECT, JOB_NAME = "funny-voice", "funny-voice-train"
IMAGE = "pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be"
# At least 16 GB each. The cheapest one available within the rate limit is used.
GPUS = ("NVIDIA RTX A4000", "NVIDIA RTX A5000", "NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L4")
CLOUD_STEPS = 3000
MAX_RUNTIME_MINUTES = 30
MAX_HOURLY_RATE = "0.75"
_MODEL_DOWNLOAD_GB = "1.5"  # Base model, vocoder and Python packages.
_MAX_OUTPUT_MB = 2100  # The voice, and the two latest saves of it.
_SENDING_MINUTES = 12  # Kept free of training, to send the voice home before the deadline.
_PACKAGES = ("transformers", "safetensors", "sentencepiece", "soundfile", "soxr")
_STAGES = {
    "RESERVED": "Waiting for the GPU controller...",
    "PROVISIONING": "Renting the computer...",
    "RUNNING": "Training on the rented computer...",
    "COLLECTING": "Training has finished. Downloading the voice, which can take several minutes...",
    "TERMINATING": "Deleting the rented computer...",
}
_ENDED = {"TERMINATED", "RECONCILED", "REJECTED"}


class _Refused(BackendError):
    def __init__(self, status: int, detail: str):
        super().__init__(f"The GPU controller refused: {detail}")
        self.status = status


def job_spec(
    gpu: str, max_total_usd: str, inputs: list[dict],
    image: str = IMAGE, minutes: int = MAX_RUNTIME_MINUTES, download_gb: str = _MODEL_DOWNLOAD_GB,
    output_mb: int = _MAX_OUTPUT_MB, parts: int = 1,
) -> dict:
    """The complete request to the controller. Contains no names or dialogue."""
    return {
        "schema_version": 1,
        "name": JOB_NAME,
        "project": PROJECT,
        "image": image,
        "command": ["python3", "../inputs/cloud_worker.py"],
        "resources": {"gpu_type": gpu, "gpu_count": 1, "container_disk_gb": 30, "temp_volume_gb": 0},
        "limits": {
            "max_runtime_minutes": minutes,
            "max_total_usd": max_total_usd,
            "max_hourly_rate_usd": MAX_HOURLY_RATE,
            "max_output_mb": output_mb,
        },
        "inputs": inputs,
        "outputs": [{"path": name, "required": True} for name in part_names(parts)],
        "checkpoints": {"path": SAVE_FOLDERS[0].split("/")[0], "interval_minutes": 1},
        "model_cache": {"download_gb": download_gb, "persistent": False},
        "storage": {"persistent": False},
        "env": {},
    }


class CloudBackend(VoiceBackend):
    name = SpeechT5Backend.name  # Voices trained here are ordinary SpeechT5 voices, spoken locally.
    devices = ("runpod",)
    image, minutes, download_gb = IMAGE, MAX_RUNTIME_MINUTES, _MODEL_DOWNLOAD_GB
    output_mb, parts = _MAX_OUTPUT_MB, 1  # The controller limits the size of each file it collects.

    def __init__(self, poll_seconds: float = 3.0, control: CloudControl | None = None):
        self._poll, self.control = poll_seconds, control

    @property
    def worker_limits(self) -> dict:
        """After ``train_seconds``, the rented computer stops training and returns the voice so far."""
        return {
            "parts": self.parts, "train_seconds": (self.minutes - _SENDING_MINUTES) * 60, "max_save_mb": self.output_mb // 3,
        }

    def _spec(self, gpu: str, max_total_usd: str, inputs: list[dict]) -> dict:
        return job_spec(gpu, max_total_usd, inputs, self.image, self.minutes, self.download_gb, self.output_mb, self.parts)

    def start_controller(self) -> None:
        """Start the GPU controller and run its safety check. Rents nothing."""
        self.control.approve(JOB_NAME)

        def safety_check():
            plan = self.quote(float(MAX_JOB_USD), 60_000_000)
            inputs = [{"path": "bundle.zip", "sha256": "0" * 64, "size_bytes": 60_000_000}]
            self.control.preflight(self._spec(plan["gpu"], MAX_JOB_USD, inputs))

        self.control.start(safety_check)

    def stop_controller(self) -> None:
        try:
            jobs = self._json("GET", "/v1/jobs")["jobs"]
        except BackendUnavailable as error:
            raise BackendUnavailable(
                "The GPU controller is not answering, so it is not certain that every rented computer is gone."
                " Press Start, then Stop again."
            ) from error
        if any(job["state"] not in _ENDED for job in jobs):
            raise ConflictError("A rented computer is still in use or being deleted. Try again in a few minutes.")
        self.control.stop()

    def check_ready(self) -> None:
        """Check settings only: the website asks this every second."""
        if not setting("CGC_TOKEN"):
            raise BackendUnavailable(
                "Cloud training needs the GPU controller. Add its CGC_TOKEN to the .env file; the README explains how."
            )
        server = urlsplit(self._server())
        if server.scheme != "https" and server.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise BackendUnavailable("CGC_SERVER must use https unless the GPU controller is on this computer.")

    def synthesize(self, request: SynthesisRequest) -> None:
        raise BackendUnavailable("Speech is generated on this computer, not on RunPod.")

    def quote(self, budget: float, upload_bytes: int) -> dict:
        """The cheapest suitable computer and the controller's worst-case cost for it."""
        self.check_ready()
        if self.control:  # The owner's approval on the website allows no more than this for one run.
            budget = min(budget, float(MAX_JOB_USD))
        inputs = [{"path": "bundle.zip", "sha256": "0" * 64, "size_bytes": upload_bytes}]
        offers, problem = [], None
        for gpu in GPUS:
            try:
                estimate = self._json("POST", "/v1/estimate", {"spec": self._spec(gpu, str(budget), inputs)})
            except _Refused as error:
                if error.status not in (422, 503):  # Over a limit, or no price for this one right now.
                    raise
                problem = problem or error
            else:
                offers.append((Decimal(estimate["total_usd"]), gpu, estimate))
        if not offers:
            raise BackendError(f"No suitable computer is available within the US${budget:.2f} budget. {problem}")
        cost, gpu, estimate = min(offers, key=lambda offer: offer[0])
        return {
            "gpu": gpu,
            "price_per_hour": float(estimate["hourly_rate_usd"]),
            "max_minutes": -(-estimate["billable_seconds"] // 60),
            "max_cost": float(min(cost.quantize(Decimal("0.01"), ROUND_UP), Decimal(str(budget)))),
        }

    def train(self, job: TrainingJob) -> TrainingResult:
        rented = self._run(job, lambda path: _write_bundle(path, job, self.worker_limits))
        result = read_result(job.output_dir)
        return TrainingResult(result.moods, _details(result.details, rented))

    def _run(self, job: TrainingJob, write_bundle: Callable[[Path], None]) -> dict:
        """Train on a rented computer and unpack the voice into the job's output folder."""
        if job.budget is None:
            raise BackendError("A cloud run needs a budget.")
        # Outside the output folder, which becomes the saved model.
        with tempfile.TemporaryDirectory(dir=job.output_dir.parent) as folder:
            bundle = Path(folder) / "bundle.zip"
            write_bundle(bundle)
            files = [bundle, Path(__file__).with_name("cloud_worker.py")]
            plan = self.quote(job.budget, sum(path.stat().st_size for path in files))
            inputs = [{"path": p.name, "sha256": _sha256(p), "size_bytes": p.stat().st_size} for p in files]
            job.progress(f"Asking the GPU controller for {plan['gpu']}, at most US${plan['max_cost']:.2f}...")
            request = {
                "spec": self._spec(plan["gpu"], f"{plan['max_cost']:.2f}", inputs),
                "idempotency_key": uuid.uuid4().hex,  # A repeated request returns the same job.
            }
            job_id = self._persist(lambda: self._json("POST", "/v1/jobs", request))["job_id"]
            try:
                for path in files:
                    job.progress("Handing the recordings to the GPU controller...")
                    target = f"/v1/jobs/{job_id}/inputs?path={quote(path.name)}"
                    self._persist(lambda: self._send("PUT", target, path.read_bytes()))
                record = self._follow(job_id, job)
            except BaseException:
                self._cancel(job_id)
                raise
            save, problem = None, ""
            if record["outcome"] != "succeeded":
                save = self._latest_save(job_id)
                if not job.stopping():
                    problem = self._explain(job_id, record)
                if not save:
                    if job.stopping():
                        raise TrainingCancelled("Training was stopped before the rented computer had saved anything.")
                    raise BackendError(problem)
            archive = Path(folder) / "voice.zip"
            self._download(job_id, archive, save)
            _extract(archive, job.output_dir)
        return {"gpu": plan["gpu"], "cloud_job": job_id, **({"problem": problem} if problem else {})}

    def _latest_save(self, job_id: str) -> dict | None:
        """The newest save that has completely arrived from the rented computer."""
        arrived = {f["path"]: f["sha256"] for f in self._persist(lambda: self._json("GET", f"/v1/jobs/{job_id}/manifest"))["checkpoints"]}
        saves = []
        for folder in SAVE_FOLDERS:
            if f"{folder}/about.json" in arrived:
                try:
                    about = self._persist(lambda: self._json("GET", f"/v1/jobs/{job_id}/outputs?path={folder}/about.json"))
                except _Refused:  # Being replaced by a newer one.
                    continue
                if all(arrived.get(f"{folder}/{name}") == sha256 for name, sha256 in about["files"].items()):
                    saves.append({"folder": folder, **about})
        return max(saves, key=lambda save: save["number"], default=None)

    def _follow(self, job_id: str, job: TrainingJob) -> dict:
        """Wait until the controller confirms that the rented computer is gone."""
        progress = job.progress
        stage, last, known, ending = None, 0.0, None, False
        while True:
            record = self._persist(lambda: self._json("GET", f"/v1/jobs/{job_id}"))
            if record["state"] in _ENDED:
                return record
            if job.stopping() and not ending and record["state"] in ("RESERVED", "PROVISIONING", "RUNNING"):
                # The rented computer cannot be asked to save, but does so every few minutes. Wait for one more.
                save = (self._latest_save(job_id) or {"number": 0})["number"] if record["state"] == "RUNNING" else None
                if known is None and save is not None:
                    known = save
                    progress("Stopping after the next save, so that nothing is lost. This can take a few minutes...")
                elif save is None or save > known:
                    self._cancel(job_id)
                    ending = True
            if record["state"] != stage:
                stage, last = record["state"], time.monotonic()
                progress(_STAGES.get(stage, stage))
            elif time.monotonic() - last > self._poll * 4:  # Also gives the user a chance to cancel.
                last = time.monotonic()
                progress(_STAGES["COLLECTING"] if stage == "COLLECTING" else "Still working...")
            time.sleep(self._poll)

    def _cancel(self, job_id: str) -> None:
        try:
            self._persist(lambda: self._json("POST", f"/v1/jobs/{job_id}/cancel", {}))
        except BackendError as error:
            raise BackendError(
                f"The GPU controller could not be told to stop job {job_id}. Its supervisor and watchdog still end the job"
                f" at its deadline, but check it now with: cgc status {job_id}, or at console.runpod.io. ({error})"
            ) from error

    def _explain(self, job_id: str, record: dict) -> str:
        events = self._persist(lambda: self._json("GET", f"/v1/jobs/{job_id}/logs"))["events"]
        logs = [event["message"] for event in events if event["message"].startswith("workload log tail:")]
        ending = [event["message"] for event in events if event["state"] == "TERMINATING"]
        detail = logs[-1][-1500:].strip() if logs else record["error"] or (ending or ["no reason was given"])[0]
        return f"Cloud training did not finish ({record['outcome']}): {detail}"

    def _download(self, job_id: str, target: Path, save: dict | None = None) -> None:
        """Fetch the finished voice, or an earlier save of it."""
        if save:
            checksums = {f"{save['folder']}/{name}": sha256 for name, sha256 in save["files"].items()}
        else:
            outputs = self._persist(lambda: self._json("GET", f"/v1/jobs/{job_id}/manifest"))["outputs"]
            checksums = {output["path"]: output["sha256"] for output in outputs}
        part = target.with_name("part")
        with target.open("wb") as whole:
            for name in checksums if save else part_names(self.parts):
                self._persist(lambda: self._send("GET", f"/v1/jobs/{job_id}/outputs?path={name}", save_to=part))
                if _sha256(part) != checksums[name]:
                    raise BackendError("The downloaded voice was damaged. Nothing was saved.")
                with part.open("rb") as source:
                    shutil.copyfileobj(source, whole)
                part.unlink()

    @staticmethod
    def _server() -> str:
        return (setting("CGC_SERVER") or DEFAULT_SERVER).rstrip("/")

    def _persist(self, action: Callable):
        """Ride out a restart of the controller."""
        for attempt in range(8):
            try:
                return action()
            except BackendUnavailable:
                if attempt == 7:
                    raise
                time.sleep(min(self._poll * (attempt + 1), 15))
        raise AssertionError("unreachable")

    def _json(self, method: str, path: str, body: dict | None = None) -> dict:
        return json.loads(self._send(method, path, None if body is None else json.dumps(body).encode()))

    def _send(self, method: str, path: str, body: bytes | None = None, save_to: Path | None = None) -> bytes:
        request = urllib.request.Request(
            self._server() + path, body, {"Authorization": f"Bearer {setting('CGC_TOKEN')}"}, method=method
        )
        # Straight to the controller: a system proxy must not see recordings.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=300) as response:
                if save_to is None:
                    return response.read()
                with save_to.open("wb") as output:
                    shutil.copyfileobj(response, output)
                return b""
        except urllib.error.HTTPError as error:
            try:
                detail = str(json.loads(error.read())["error"])
            except (ValueError, KeyError, TypeError):
                detail = str(error.reason)
            if error.code in (401, 403):
                detail += ". Check CGC_TOKEN in the .env file"
                raise BackendUnavailable(f"The GPU controller refused: {detail}.") from error
            raise _Refused(error.code, detail) from error
        except (OSError, http.client.HTTPException) as error:
            raise BackendUnavailable(
                f"The GPU controller is not running at {self._server()}. Start it, or train on this computer. ({error})"
            ) from error


class CloudEngineBackend(CloudBackend):
    """Fine-tunes an experimental engine with the same worker as on this computer. Speech is still generated here."""

    # The same PyTorch as in the engines' requirements.txt.
    image = "pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime@sha256:dab81780fd94483b67b4b5679cc0024939b08e48540d39476d284cb29002ed69"

    def __init__(self, local: ExternalBackend, **options):
        super().__init__(**options)
        self._local = local
        self.name, self.title, self.description = local.name, local.title, local.description
        self.experimental, self.supports_speed = local.experimental, local.supports_speed

    def check_ready(self) -> None:
        self._local.check_ready()  # Without it, the finished voice could not speak.
        super().check_ready()

    def train(self, job: TrainingJob) -> TrainingResult:
        return self._local.train(job, self._tune)

    def _tune(self, job: TrainingJob, clips: list[dict], reference: Path) -> dict:
        rented = self._run(job, lambda path: _write_engine_bundle(path, job, clips, reference, self._local.worker, self.worker_limits))
        done = job.output_dir / "done.json"
        details = json.loads(done.read_text(encoding="utf-8"))
        done.unlink()
        if (job.output_dir / "weights" / "changes.safetensors").is_file():
            job.progress("Putting the voice together...")
            request = {"action": "unpack", "model": str(job.output_dir), "base_revision": details["base_revision"]}
            self._local.worker.request(request, job.progress)
        return _details(details, rented)


class CloudF5Backend(CloudEngineBackend):
    minutes, download_gb = 45, "3"


class CloudQwenBackend(CloudEngineBackend):
    minutes, download_gb = 60, "4"
    output_mb, parts = 2600, 3


def _details(voice: dict, rented: dict) -> dict:
    """What is kept about a voice, including why training ended early if it did."""
    if problem := rented.pop("problem", ""):
        voice = {**voice, "stopped": f"{voice.get('stopped', '')} {problem}".strip()}
    return {**voice, **rented}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_bundle(path: Path, job: TrainingJob, limits: dict) -> None:
    """Pack the code, audio and dialogue. Names and other metadata stay on this computer."""
    source = Path(__file__).parent
    options = {
        **limits,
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


def _write_engine_bundle(
    path: Path, job: TrainingJob, clips: list[dict], reference: Path, worker: Worker, limits: dict
) -> None:
    """Pack an experimental engine's own code with the audio and dialogue. Names stay on this computer."""
    listing = "import importlib.metadata as m; print(*(f'{d.name}=={d.version}' for d in m.distributions()), sep='\\n')"
    installed = subprocess.run([str(worker.python), "-c", listing], capture_output=True, text=True, check=True).stdout
    versions = {line.split("==")[0].lower(): line for line in installed.split()}
    lines = (worker.folder / "requirements.txt").read_text(encoding="utf-8").splitlines()
    wanted = [line.split("==")[0].strip().lower() for line in lines if line.strip() and not line.startswith("-")]
    options = {
        "engine": worker.folder.name,
        **limits,
        "requirements": [versions[name] for name in wanted],
        "request": {"action": "train", "steps": job.steps, "reference_audio": "dataset/reference.wav", "clips": [
            {"audio": f"dataset/{number}.wav", "text": clip["text"], "duration": clip["duration"]}
            for number, clip in enumerate(clips)
        ]},
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("job.json", json.dumps(options))
        bundle.writestr("constraints.txt", installed)  # So that the rented computer gets the versions tested here.
        code = (*worker.folder.parent.glob("*.py"), *worker.folder.glob("*.py"), *worker.folder.glob("vendor/*/finetuning/*.py"))
        for file in code:
            bundle.write(file, f"engines/{file.relative_to(worker.folder.parent).as_posix()}")
        bundle.write(reference, "dataset/reference.wav")
        for number, clip in enumerate(clips):
            bundle.write(clip["audio"], f"dataset/{number}.wav")


def _extract(archive: Path, folder: Path) -> None:
    with zipfile.ZipFile(archive) as result:
        for entry in result.infolist():
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename or path.suffix not in RESULT_SUFFIXES:
                raise BackendError(f"The rented computer returned an unexpected file: {entry.filename}")
            target = folder.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with result.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
