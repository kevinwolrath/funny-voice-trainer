"""Local website over the shared library and service. Listens on this computer only."""

import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Iterable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import api_schema
from .audio import normalise_to_wav
from .backends import VoiceBackend
from .config import DEFAULT_BUDGET_USD, max_budget_usd
from .errors import (
    ApprovalRequired,
    BackendUnavailable,
    ConflictError,
    InvalidInput,
    NotFound,
    TrainingCancelled,
    VoiceError,
)
from .importer import import_folder
from .library import VoiceLibrary
from .service import VoiceService
from .tags import SOUNDS, TagError, mood_tag

_STATIC = Path(__file__).parent / "static"
_CHOOSE_FOLDER = """
import tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)  # Or it could open behind the browser.
print(filedialog.askdirectory(parent=root, title="Choose a folder", mustexist=True))
"""
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_STATUS = {InvalidInput: 422, TagError: 422, NotFound: 404, ConflictError: 409, ApprovalRequired: 403, BackendUnavailable: 503}


class TrainingRunner:
    """Runs one training job at a time in the background."""

    def __init__(self, service: VoiceService):
        self._service = service
        self._lock = threading.Lock()
        self._cancel, self._finish = threading.Event(), threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict = {"status": "idle", "messages": []}
        self._started = self._ended = time.monotonic()

    def state(self) -> dict:
        with self._lock:
            seconds = round((self._ended or time.monotonic()) - self._started)
            return {**self._state, "messages": self._state["messages"][-30:], "seconds": seconds, "stopping": self._finish.is_set()}

    def running(self, device: str | None = None) -> bool:
        state = self.state()
        return state["status"] == "running" and device in (None, state["device"])

    def start(self, speaker: str, device: str, **options) -> None:
        with self._lock:
            if self._state["status"] == "running":
                raise ConflictError("Training is already running. Wait for it to finish or stop it first.")
            self._state = {"status": "running", "speaker": speaker, "device": device, "messages": []}
            self._started, self._ended = time.monotonic(), None
            self._cancel.clear()
            self._finish.clear()
            self._thread = threading.Thread(target=self._run, args=(speaker, device, options))
            self._thread.start()

    def finish(self) -> None:
        """Stop training early and keep the voice so far."""
        self._finish.set()

    def cancel(self) -> None:
        """Stop training and throw its work away."""
        self._cancel.set()

    def stop(self) -> None:
        """Finish and wait, so that no work is lost and a cloud computer is always shut down before exit."""
        self.finish()
        if self._thread and self._thread.is_alive():
            print("Saving the training so far. This can take a few minutes on RunPod...", flush=True)
            self._thread.join()

    def _progress(self, message: str) -> None:
        with self._lock:
            messages = self._state["messages"]
            if messages and message.startswith("Step ") and messages[-1].startswith("Step "):
                messages[-1] = message  # One line that counts up.
            elif messages[-1:] != [message]:  # Engines repeat the last one while they work.
                messages.append(message)
        if self._cancel.is_set():
            raise TrainingCancelled("Training was stopped. Nothing was saved.")

    def _run(self, speaker: str, device: str, options: dict) -> None:
        try:
            model = self._service.train(speaker, device=device, progress=self._progress, stopping=self._finish.is_set, **options)
            outcome = {"status": "done", "version": model.version, "stopped": model.details.get("stopped", "")}
        except TrainingCancelled as error:
            outcome = {"status": "cancelled", "error": str(error)}
        except VoiceError as error:
            outcome = {"status": "failed", "error": str(error)}
        except Exception as error:
            outcome = {"status": "failed", "error": f"Unexpected problem: {error}"}
        with self._lock:
            self._state |= outcome
            self._ended = time.monotonic()


class SpeakerRequest(BaseModel):
    speaker: str


class RenameRequest(SpeakerRequest):
    to: str


class TrainRequest(SpeakerRequest):
    device: str = "local"
    budget: float | None = None
    approved: bool = False
    recording_ids: list[str] | None = None
    engine: str | None = None


class ModelRequest(SpeakerRequest):
    version: int


class FolderRequest(BaseModel):
    folder: str

    def path(self) -> Path:
        path = Path(self.folder.strip().strip('"'))  # Windows' "Copy as path" adds quotes.
        if not path.is_absolute():
            raise InvalidInput("Choose a folder, or type its full location, such as C:\\clips.")
        return path


class CloudStartRequest(BaseModel):
    prepaid_without_auto_pay: bool = False
    accept_watchdog_on_this_computer: bool = False


class SpeakRequest(SpeakerRequest):
    mood: str
    text: str
    version: int | None = None
    strict: bool = False
    transition_gap: float | None = None
    take: int = 1


def create_app(library: VoiceLibrary | None = None, backends: Iterable[VoiceBackend] | None = None) -> FastAPI:
    service = VoiceService(library, backends)
    library = service.library
    runner = TrainingRunner(service)
    speaking = {"message": ""}
    # The backend whose GPU controller this website can start and stop, if one is set up here.
    cloud = next((b for b in service.backends if getattr(b, "control", None)), None)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        runner.stop()

    app = FastAPI(title="Funny Voice Trainer", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def only_this_computer(request: Request, call_next):
        """Stop other websites from reading recordings or starting paid training through the browser."""
        origin = request.headers.get("origin")
        hosts = [urlsplit(f"//{request.headers.get('host', '')}").hostname]
        if origin:
            hosts.append(urlsplit(origin).hostname)
        same_origin = not origin or urlsplit(origin).netloc == request.headers.get("host")
        if not same_origin or any(host not in _LOCAL_HOSTS for host in hosts):
            return JSONResponse({"error": "Only pages on this computer may use this."}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'"
        )
        return response

    @app.exception_handler(VoiceError)
    async def voice_error(request: Request, error: VoiceError):
        problems = {"problems": [asdict(problem) for problem in error.problems]} if isinstance(error, TagError) else {}
        return JSONResponse({"error": str(error), **problems}, _STATUS.get(type(error), 500))

    def engines() -> list[dict]:
        """Each speech engine once: SpeechT5 has one backend for this computer and one for RunPod."""
        found = {}
        for backend in service.backends:
            entry = found.setdefault(backend.name, {
                "name": backend.name, "title": backend.title or backend.name, "description": backend.description,
                "experimental": backend.experimental, "supports_speed": backend.supports_speed, "devices": [], "problem": None,
            })
            entry["devices"] += [device for device in backend.devices if device not in entry["devices"]]
            if "local" in backend.devices:
                entry["problem"] = service.device_problem("local", backend.name)
        return list(found.values())

    @app.get("/api/state")
    def state():
        job = runner.state()  # Before the voices, so that "done" never arrives without the new voice.
        speakers = [
            {
                "id": s.speaker.id,
                "name": s.speaker.name,
                "count": s.count,
                "duration": s.duration,
                "moods": {mood: asdict(stats) for mood, stats in s.moods.items()},
                "recordings": [
                    {"id": r.id, "mood": r.mood, "text": r.text, "duration": r.duration, "linked": bool(r.source)}
                    for r in library.list_recordings(s.speaker.name)
                ],
                "models": [
                    {
                        "version": m.version, "engine": m.backend, "moods": m.moods, "device": m.device, "created_at": m.created_at,
                        "mood_tags": [mood_tag(mood, m.moods) for mood in m.moods],
                    }
                    for m in library.list_models(s.speaker.name)
                ],
            }
            for s in library.summary()
        ]
        problems = {device: service.device_problem(device) for device in ("local", "runpod")}
        cloud_running = bool(cloud and cloud.control.running)
        if cloud and not cloud_running:
            problems["runpod"] = problems["runpod"] or "Cloud training is off. Press Start cloud training first."
        return {
            "speakers": speakers,
            "moods": library.list_moods(),
            "job": job,
            "engines": engines(),
            "sounds": list(SOUNDS),
            "default_budget": DEFAULT_BUDGET_USD,
            "max_budget": max_budget_usd(),
            "problems": problems,
            "cloud": {"can_start": bool(cloud), "running": cloud_running},
        }

    @app.post("/api/recordings", status_code=201)
    def add_recording(
        speaker: str = Form(), mood: str = Form(), text: str = Form(), file: UploadFile = File(),
    ):
        # Only the suffix of the browser's file name is used on disk.
        name = Path((file.filename or "recording.wav").replace("\\", "/")).name
        suffix = Path(name).suffix if re.fullmatch(r"\.\w{1,8}", Path(name).suffix) else ".wav"
        with library.workspace() as work:
            upload = work / f"upload{suffix}"
            with upload.open("wb") as target:
                while chunk := file.file.read(1 << 20):
                    target.write(chunk)
            recording = library.add_recording(speaker, mood, upload, text)
        return {"id": recording.id, "speaker": recording.speaker, "mood": recording.mood}

    @app.post("/api/choose-folder")
    def choose_folder():
        """Open a folder window on this computer: browsers do not tell a page where a chosen folder is."""
        chosen = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", _CHOOSE_FOLDER], capture_output=True, text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if chosen.returncode:
            raise BackendUnavailable("The folder window could not be opened. Type or paste the folder's location instead.")
        return {"folder": str(Path(chosen.stdout.strip())) if chosen.stdout.strip() else ""}

    @app.post("/api/import")
    def import_files(body: FolderRequest):
        report = import_folder(library, body.path())
        return {
            "added": len(report.added),
            "already_present": report.already_present,
            "problems": [asdict(problem) for problem in report.problems],
        }

    @app.post("/api/link")
    def link(body: FolderRequest):
        return asdict(library.link_recordings(body.path()))

    @app.get("/api/recordings/{recording_id}/audio")
    def recording_audio(recording_id: str):
        path = library.audio_path(library.get_recording(recording_id))
        if not path.is_file():
            raise NotFound("The audio for this recording is missing.")
        if path.suffix.lower() != ".wav":  # A linked original that the browser may not be able to play.
            with library.workspace() as work:
                normalise_to_wav(path, work / "audio.wav")
                return Response((work / "audio.wav").read_bytes(), media_type="audio/wav")
        return FileResponse(path, media_type="audio/wav")

    @app.delete("/api/recordings/{recording_id}")
    def delete_recording(recording_id: str):
        library.delete_recording(recording_id)
        return {}

    @app.post("/api/speakers/rename")
    def rename(body: RenameRequest):
        return {"name": library.rename_speaker(body.speaker, body.to).name}

    @app.post("/api/speakers/delete")
    def delete(body: SpeakerRequest):
        library.delete_speaker(body.speaker)
        return {}

    @app.post("/api/models/delete")
    def delete_model(body: ModelRequest):
        library.delete_model(body.speaker, body.version)
        return {}

    @app.post("/api/speakers/export")
    def export(body: SpeakerRequest):
        dataset = library.export_dataset([body.speaker])
        return {"path": str(dataset.path), "count": dataset.count}

    @app.post("/api/cloud/start")
    def start_cloud(body: CloudStartRequest):
        if not cloud:
            raise BackendUnavailable("The GPU controller is not set up on this computer.")
        if not (body.prepaid_without_auto_pay and body.accept_watchdog_on_this_computer):
            raise ApprovalRequired("Confirm both statements before starting cloud training.")
        cloud.start_controller()
        return {}

    @app.post("/api/cloud/stop")
    def stop_cloud():
        if not cloud:
            raise BackendUnavailable("The GPU controller is not set up on this computer.")
        if runner.running("runpod"):
            raise ConflictError("Cloud training is still running. Stop the training first.")
        cloud.stop_controller()
        return {}

    @app.post("/api/cloud-plan")
    def cloud_plan(body: TrainRequest):
        return service.cloud_plan(body.speaker, body.budget, body.recording_ids, body.engine)

    @app.post("/api/train", status_code=202)
    def train(body: TrainRequest):
        options = body.model_dump()
        service.check_training(**options)
        runner.start(**options)
        return runner.state()

    @app.post("/api/train/finish")
    def finish():
        runner.finish()
        return {}

    @app.post("/api/train/cancel")
    def cancel():
        runner.cancel()
        return {}

    def say(speak_with, voice: str, body: SpeakRequest | api_schema.SpeechRequest, log=lambda message: None) -> dict:
        if runner.running("local"):
            raise ConflictError("The computer is busy training. Try again when it finishes.")
        started = time.monotonic()
        try:
            path = speak_with(
                voice, body.mood, body.text, version=body.version, strict=body.strict, transition_gap=body.transition_gap, take=body.take,
                progress=lambda message: speaking.update(message=message), log=log,
            )
        finally:
            speaking["message"] = ""
        return {"url": f"/api/speech/{path.parent.name}/{path.stem}", "seconds": round(time.monotonic() - started, 1)}

    @app.post("/api/speak")
    def speak(body: SpeakRequest):
        notes = []
        return {**say(service.speak, body.speaker, body, notes.append), "notes": notes}

    # For other programs on this computer: see docs/voice-api.md.
    @app.get("/api/voices", response_model=api_schema.Voices)
    def voices():
        return service.voices()

    @app.get("/api/voices/schema")
    def voice_schema():
        return api_schema.json_schema()

    @app.get("/api/voices/{voice_id}/capabilities", response_model=api_schema.Capabilities)
    def capabilities(voice_id: str, version: int | None = None):
        return service.capabilities(voice_id, version)

    @app.post("/api/voices/{voice_id}/validate", response_model=api_schema.Validation)
    def validate(voice_id: str, body: api_schema.ValidationRequest):
        return service.validate(voice_id, **body.model_dump())

    @app.post("/api/voices/{voice_id}/speech", response_model=api_schema.Speech)
    def speech_by_id(voice_id: str, body: api_schema.SpeechRequest):
        return say(service.speak_as, voice_id, body)

    @app.get("/api/speak/progress")
    def speak_progress():
        return speaking

    @app.get("/api/speech/{speaker_id}/{clip_id}")
    def speech(speaker_id: str, clip_id: str):
        path = library.root / "generated" / speaker_id / f"{clip_id}.wav"
        if not all(re.fullmatch(r"[0-9a-f]{32}", part) for part in (speaker_id, clip_id)) or not path.is_file():
            raise NotFound("That clip no longer exists.")
        return FileResponse(path, media_type="audio/wav")

    app.mount("/", StaticFiles(directory=_STATIC, html=True))
    app.state.runner = runner
    return app


def _is_free(port: int) -> bool:
    with socket.socket() as probe:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows could otherwise share a port that is in use.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def choose_port(port: int | None = None, first: int = 8000) -> int:
    """The port asked for, or else the first free one from 8000 up."""
    if port is not None:
        if not _is_free(port):
            raise ConflictError(f"Port {port} is in use. Leave out --port to use a free one.")
        return port
    for candidate in range(first, first + 100):
        if _is_free(candidate):
            return candidate
    raise ConflictError(f"Ports {first} to {first + 99} are all in use.")


def serve(library: VoiceLibrary, port: int | None = None, open_browser: bool = True, backends=None) -> None:
    port = choose_port(port)
    url = f"http://localhost:{port}"
    if open_browser:
        timer = threading.Timer(1.5, webbrowser.open, (url,))
        timer.daemon = True
        timer.start()
    print(f"Funny Voice Trainer is running at {url}\nPress Ctrl+C to stop.")
    uvicorn.run(create_app(library, backends), host="127.0.0.1", port=port, log_level="warning")
