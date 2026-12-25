"""Local website over the shared library and service. Listens on this computer only."""

import json
import re
import shutil
import threading
import webbrowser
from collections.abc import Iterable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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

_STATIC = Path(__file__).parent / "static"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_STATUS = {InvalidInput: 422, NotFound: 404, ConflictError: 409, ApprovalRequired: 403, BackendUnavailable: 503}


class TrainingRunner:
    """Runs one training job at a time in the background."""

    def __init__(self, service: VoiceService):
        self._service = service
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict = {"status": "idle", "messages": []}

    def state(self) -> dict:
        with self._lock:
            return {**self._state, "messages": self._state["messages"][-30:]}

    def running(self, device: str | None = None) -> bool:
        state = self.state()
        return state["status"] == "running" and device in (None, state["device"])

    def start(self, speaker: str, device: str, budget: float | None, approved: bool) -> None:
        with self._lock:
            if self._state["status"] == "running":
                raise ConflictError("Training is already running. Wait for it to finish or stop it first.")
            self._state = {"status": "running", "speaker": speaker, "device": device, "messages": []}
            self._cancel.clear()
            self._thread = threading.Thread(target=self._run, args=(speaker, device, budget, approved))
            self._thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def stop(self) -> None:
        """Cancel and wait, so that a cloud computer is always shut down before exit."""
        self.cancel()
        if self._thread:
            self._thread.join()

    def _progress(self, message: str) -> None:
        with self._lock:
            self._state["messages"].append(message)
        if self._cancel.is_set():
            raise TrainingCancelled("Training was stopped. Nothing was saved.")

    def _run(self, speaker: str, device: str, budget: float | None, approved: bool) -> None:
        try:
            model = self._service.train(
                speaker, device=device, budget=budget, approved=approved, progress=self._progress
            )
            outcome = {"status": "done", "version": model.version}
        except TrainingCancelled as error:
            outcome = {"status": "cancelled", "error": str(error)}
        except VoiceError as error:
            outcome = {"status": "failed", "error": str(error)}
        except Exception as error:
            outcome = {"status": "failed", "error": f"Unexpected problem: {error}"}
        with self._lock:
            self._state |= outcome


class SpeakerRequest(BaseModel):
    speaker: str


class RenameRequest(SpeakerRequest):
    to: str


class TrainRequest(SpeakerRequest):
    device: str = "local"
    budget: float | None = None
    approved: bool = False


class SpeakRequest(SpeakerRequest):
    mood: str
    text: str
    version: int | None = None


def create_app(library: VoiceLibrary | None = None, backends: Iterable[VoiceBackend] | None = None) -> FastAPI:
    service = VoiceService(library, backends)
    library = service.library
    runner = TrainingRunner(service)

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
        return JSONResponse({"error": str(error)}, _STATUS.get(type(error), 500))

    @app.get("/api/state")
    def state():
        speakers = [
            {
                "id": s.speaker.id,
                "name": s.speaker.name,
                "consent": bool(s.speaker.consent_at),
                "count": s.count,
                "duration": s.duration,
                "moods": {mood: asdict(stats) for mood, stats in s.moods.items()},
                "recordings": [
                    {"id": r.id, "mood": r.mood, "text": r.text, "duration": r.duration}
                    for r in library.list_recordings(s.speaker.name)
                ],
                "models": [
                    {"version": m.version, "moods": m.moods, "device": m.device, "created_at": m.created_at}
                    for m in library.list_models(s.speaker.name)
                ],
            }
            for s in library.summary()
        ]
        return {
            "speakers": speakers,
            "moods": library.list_moods(),
            "job": runner.state(),
            "default_budget": DEFAULT_BUDGET_USD,
            "max_budget": max_budget_usd(),
            "problems": {device: service.device_problem(device) for device in ("local", "runpod")},
        }

    @app.post("/api/recordings", status_code=201)
    def add_recording(
        speaker: str = Form(), mood: str = Form(), text: str = Form(),
        consent: bool = Form(False), file: UploadFile = File(),
    ):
        # Only the suffix of the browser's file name is used on disk.
        name = Path((file.filename or "recording.wav").replace("\\", "/")).name
        suffix = Path(name).suffix if re.fullmatch(r"\.\w{1,8}", Path(name).suffix) else ".wav"
        with library.workspace() as work:
            upload = work / f"upload{suffix}"
            with upload.open("wb") as target:
                while chunk := file.file.read(1 << 20):
                    target.write(chunk)
            recording = library.add_recording(speaker, mood, upload, text, consent=consent)
        return {"id": recording.id, "speaker": recording.speaker, "mood": recording.mood}

    @app.post("/api/import")
    async def import_files(request: Request):
        """A folder picked in the browser: audio files plus one CSV, with their paths in ``paths``."""
        async with request.form(max_files=20_000, max_fields=10, max_part_size=8 << 20) as form:
            files = form.getlist("files")
            paths = json.loads(form.get("paths") or "[]")
            if not files or len(files) != len(paths):
                raise InvalidInput("Choose a folder containing audio files and a CSV.")
            return await run_in_threadpool(
                import_uploads, files, paths, form.get("speaker") or None, form.get("mood") or None,
                form.get("consent") == "true",
            )

    def import_uploads(files, paths, speaker, mood, consent) -> dict:
        with library.workspace() as work:
            for file, name in zip(files, paths):
                relative = PurePosixPath(name)
                target = work.joinpath(*relative.parts)
                if relative.is_absolute() or ".." in relative.parts or not target.resolve().is_relative_to(work.resolve()):
                    raise InvalidInput(f"Unusable file name: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as output:
                    shutil.copyfileobj(file.file, output)
            report = import_folder(library, work, speaker=speaker, mood=mood, consent=consent)
        return {
            "added": len(report.added),
            "already_present": report.already_present,
            "problems": [asdict(problem) for problem in report.problems],
        }

    @app.get("/api/recordings/{recording_id}/audio")
    def recording_audio(recording_id: str):
        path = library.audio_path(library.get_recording(recording_id))
        if not path.is_file():
            raise NotFound("The audio for this recording is missing.")
        return FileResponse(path, media_type="audio/wav")

    @app.delete("/api/recordings/{recording_id}")
    def delete_recording(recording_id: str):
        library.delete_recording(recording_id)
        return {}

    @app.post("/api/speakers/consent")
    def consent(body: SpeakerRequest):
        library.confirm_consent(body.speaker)
        return {}

    @app.post("/api/speakers/rename")
    def rename(body: RenameRequest):
        return {"name": library.rename_speaker(body.speaker, body.to).name}

    @app.post("/api/speakers/delete")
    def delete(body: SpeakerRequest):
        library.delete_speaker(body.speaker)
        return {}

    @app.post("/api/speakers/export")
    def export(body: SpeakerRequest):
        dataset = library.export_dataset([body.speaker])
        return {"path": str(dataset.path), "count": dataset.count}

    @app.post("/api/cloud-plan")
    def cloud_plan(body: TrainRequest):
        return service.cloud_plan(body.speaker, body.budget)

    @app.post("/api/train", status_code=202)
    def train(body: TrainRequest):
        service.check_training(body.speaker, device=body.device, budget=body.budget, approved=body.approved)
        runner.start(body.speaker, body.device, body.budget, body.approved)
        return runner.state()

    @app.post("/api/train/cancel")
    def cancel():
        runner.cancel()
        return {}

    @app.post("/api/speak")
    def speak(body: SpeakRequest):
        if runner.running("local"):
            raise ConflictError("The computer is busy training. Try again when it finishes.")
        path = service.speak(body.speaker, body.mood, body.text, version=body.version)
        return {"url": f"/api/speech/{path.parent.name}/{path.stem}"}

    @app.get("/api/speech/{speaker_id}/{clip_id}")
    def speech(speaker_id: str, clip_id: str):
        path = library.root / "generated" / speaker_id / f"{clip_id}.wav"
        if not all(re.fullmatch(r"[0-9a-f]{32}", part) for part in (speaker_id, clip_id)) or not path.is_file():
            raise NotFound("That clip no longer exists.")
        return FileResponse(path, media_type="audio/wav")

    app.mount("/", StaticFiles(directory=_STATIC, html=True))
    app.state.runner = runner
    return app


def serve(library: VoiceLibrary, port: int = 8000, open_browser: bool = True, backends=None) -> None:
    url = f"http://localhost:{port}"
    if open_browser:
        timer = threading.Timer(1.5, webbrowser.open, (url,))
        timer.daemon = True
        timer.start()
    print(f"Funny Voice Trainer is running at {url}\nPress Ctrl+C to stop.")
    uvicorn.run(create_app(library, backends), host="127.0.0.1", port=port, log_level="warning")
