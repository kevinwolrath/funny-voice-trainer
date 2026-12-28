"""Experimental speech engines, each running in its own Python environment under ``engines/``.

Every engine copies a voice from a short reference clip. These engines have no mood
setting that was fitted to a speaker, so a voice keeps one reference per mood, made from
that mood's recordings, and the engine continues in the manner of the reference. Tuned
voices are also fine-tuned on all the recordings with the engine's official scripts.
"""

import json
import queue
import random
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import config
from .backends import SynthesisRequest, TrainingJob, TrainingResult, VoiceBackend
from .errors import BackendError, BackendUnavailable, InvalidInput

_SAMPLE_RATE = 24000
_REFERENCE_SECONDS = (6.0, 12.0)
"""Clips of a mood are joined until the first length is reached, without passing the second."""
_MIN_TUNING_SECONDS = 60


@dataclass(frozen=True)
class Engine:
    folder: str
    title: str
    licence: str
    can_tune: bool = True
    supports_speed: bool = False


ENGINES = (
    Engine("qwen3", "Qwen3-TTS 0.6B", "Apache 2.0"),
    Engine("f5", "F5-TTS", "non-commercial use only", supports_speed=True),
    Engine("chatterbox", "Chatterbox", "MIT", can_tune=False),
    Engine("fish", "Fish Speech 1.5", "non-commercial use only"),
)


class GraphicsCard:
    """Lets one engine at a time keep a model loaded: 8 GB does not hold two."""

    def __init__(self):
        self._lock = threading.Lock()
        self._owner, self._release = None, lambda: None

    @contextmanager
    def use(self, owner: object, release: Callable[[], None], progress: Callable[[str], None]) -> Iterator[None]:
        """Wait for the card, then unload the previous owner's model with its ``release``."""
        while not self._lock.acquire(timeout=1):
            progress("Waiting for another voice to finish with the graphics card...")  # Raises if the user cancelled.
        try:
            if self._owner is not owner:
                self._release()
                self._owner, self._release = owner, release
            yield
        finally:
            self._lock.release()


graphics_card = GraphicsCard()


class Worker:
    """One engine's process, kept running so that its model stays loaded."""

    def __init__(self, folder: str, root: Path | None = None):
        self.folder = (root or config.PROJECT_ROOT / "engines") / folder
        self._process: subprocess.Popen | None = None
        self._replies: queue.Queue = queue.Queue()

    @property
    def python(self) -> Path:
        windows = self.folder / ".venv" / "Scripts" / "python.exe"
        return windows if windows.is_file() else self.folder / ".venv" / "bin" / "python"

    def request(self, message: dict, progress: Callable[[str], None] = lambda message: None) -> dict:
        with graphics_card.use(self, self.stop, progress):
            try:
                last = "Working..."
                if not self._process or self._process.poll() is not None:
                    last = "Starting the engine..."
                    progress(last)
                    self._start()
                self._process.stdin.write(json.dumps(message) + "\n")
                self._process.stdin.flush()
                while True:
                    try:
                        reply = self._replies.get(timeout=5)
                    except queue.Empty:
                        progress(last)  # Raises if the user cancelled.
                        continue
                    if reply is None:
                        raise BackendError(f"The engine stopped unexpectedly. Details: {self._log}")
                    if "progress" in reply:
                        last = reply["progress"]
                        progress(last)
                    elif "error" in reply:
                        raise BackendError(f"The engine reported: {reply['error']}")
                    elif "done" in reply:
                        return reply["done"]
            except BaseException:
                self.stop()
                raise

    def _start(self) -> None:
        self._log = self.folder / ".venv" / "worker.log"  # Never committed: engines may log words.
        self._replies = queue.Queue()
        with self._log.open("w", encoding="utf-8") as log:
            self._process = subprocess.Popen(
                [str(self.python), str(self.folder / "worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", errors="replace", cwd=self.folder, env=_environment(),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        threading.Thread(target=_listen, args=(self._process, self._replies), daemon=True).start()

    def stop(self) -> None:
        process, self._process = self._process, None
        if not process:
            return
        import psutil

        try:
            family = [*psutil.Process(process.pid).children(recursive=True), psutil.Process(process.pid)]
        except psutil.Error:
            return
        for member in family:
            try:
                member.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(family, timeout=10)


class ExternalBackend(VoiceBackend):
    devices = ("local",)
    experimental = True

    def __init__(self, engine: Engine, worker: Worker, tuned: bool):
        self.engine, self.worker, self._tuned = engine, worker, tuned
        self.supports_speed = engine.supports_speed
        self.name = f"{engine.folder}-{'tuned' if tuned else 'clone'}"
        self.title = f"{engine.title}, {'fine-tuned' if tuned else 'instant copy'}"
        self.description = (
            "Trains on every chosen clip. Needs at least a minute of speech." if tuned
            else "Ready in seconds. Copies the voice from a few seconds of each mood, without training."
        ) + f" Licence: {engine.licence}."

    @property
    def installed(self) -> bool:
        return self.worker.python.is_file()

    def check_ready(self) -> None:
        if not self.installed:
            raise BackendUnavailable(f"{self.engine.title} is not installed. Run: engines\\setup.bat {self.engine.folder}")

    def train(self, job: TrainingJob, tune: Callable[[TrainingJob, list[dict], Path], dict] | None = None) -> TrainingResult:
        """``tune`` fine-tunes somewhere other than this computer."""
        clips = [json.loads(line) for line in (job.dataset.path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
        for clip in clips:
            clip["audio"] = str(job.dataset.path / clip["audio"])
        job.progress("Choosing a reference for each mood...")
        references = make_references(clips, job.output_dir / "references")
        if missing := {clip["mood"] for clip in clips} - set(references):
            job.progress(f"Left out, because every clip is over {_REFERENCE_SECONDS[1]:.0f} seconds: {', '.join(sorted(missing))}")
        details = {"clips": len(clips), "reference_seconds": {m: r["seconds"] for m, r in references.items()}}
        if self._tuned:
            if sum(clip["duration"] for clip in clips) < _MIN_TUNING_SECONDS:
                raise InvalidInput(f"Fine-tuning needs at least {_MIN_TUNING_SECONDS} seconds of recordings. Try an instant copy instead.")
            main = references.get("normal") or max(references.values(), key=lambda r: r["seconds"])
            started = time.monotonic()
            details |= (tune or self._tune)(job, clips, job.output_dir / "references" / main["audio"])
            details["seconds"] = round(time.monotonic() - started)
        (job.output_dir / "references.json").write_text(json.dumps(references, ensure_ascii=False), encoding="utf-8")
        return TrainingResult(list(references), details)

    def _tune(self, job: TrainingJob, clips: list[dict], reference: Path) -> dict:
        with tempfile.TemporaryDirectory(dir=job.output_dir.parent, ignore_cleanup_errors=True) as work:
            def progress(message: str) -> None:
                if job.stopping():
                    (Path(work) / "stop").touch()  # Seen after the current step by engines/saving.py.
                job.progress(message)

            return self.worker.request({
                "action": "train", "clips": clips, "work": work, "model": str(job.output_dir), "steps": job.steps,
                "reference_audio": str(reference),
            }, progress)

    def synthesize(self, request: SynthesisRequest) -> dict:
        reference = json.loads((request.model_dir / "references.json").read_text(encoding="utf-8"))[request.mood]
        return self.worker.request({
            "action": "speak", "text": request.text, "mood": request.mood, "model": str(request.model_dir),
            "output": str(request.output_path), "speed": request.speed, "reference_text": reference["text"],
            "seed": random.randrange(2**31),  # So that asking again gives another take.
            "reference_audio": str(request.model_dir / "references" / reference["audio"]),
        }, request.progress)


def external_backends() -> list[ExternalBackend]:
    result = []
    for engine in ENGINES:
        worker = Worker(engine.folder)
        result += [ExternalBackend(engine, worker, tuned) for tuned in ((False, True) if engine.can_tune else (False,))]
    return result


def make_references(clips: list[dict], folder: Path) -> dict[str, dict]:
    """Write one reference WAV per mood, from its longest suitable clips."""
    import numpy as np
    import soundfile

    folder.mkdir()
    shortest, longest = _REFERENCE_SECONDS
    references = {}
    for mood in sorted({clip["mood"] for clip in clips}):
        # A longer clip cannot be used: cutting it would leave words in the text that are not in the audio.
        usable = [c for c in clips if c["mood"] == mood and c["duration"] <= longest]
        if not usable:
            continue
        ranked = sorted(_typical_pace(usable), key=lambda c: -c["duration"])
        chosen, seconds = [], 0.0
        for clip in ranked:
            if chosen and seconds + clip["duration"] > longest:
                continue
            chosen.append(clip)
            seconds += clip["duration"]
            if seconds >= shortest:
                break
        pause = np.zeros(int(_SAMPLE_RATE * 0.25), dtype=np.float32)
        parts = [part for clip in chosen for part in (_load(Path(clip["audio"])), pause)]
        audio = np.concatenate(parts[:-1])
        name = f"{len(references)}.wav"
        soundfile.write(folder / name, audio, _SAMPLE_RATE, subtype="PCM_16")
        references[mood] = {
            "audio": name, "text": " ".join(_sentence(clip["text"]) for clip in chosen), "seconds": round(len(audio) / _SAMPLE_RATE, 1),
        }
    if not references:
        raise InvalidInput(f"This engine needs clips of {longest:.0f} seconds or less, and every chosen clip is longer.")
    return references


def _typical_pace(clips: list[dict]) -> list[dict]:
    """Leave out clips with long pauses, laughter or rushing, which engines would imitate, if there are plenty."""
    if len(clips) < 8:
        return clips
    ranked = sorted(clips, key=lambda clip: len(clip["text"]) / clip["duration"])
    return ranked[len(ranked) // 4 : -(len(ranked) // 4)]


def _load(path: Path):
    import soundfile
    import soxr

    audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
    audio = soxr.resample(audio.mean(axis=1), rate, _SAMPLE_RATE)
    peak = abs(audio).max(initial=0)
    return audio * (0.9 / peak) if peak > 1e-3 else audio


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text[-1:] in ".!?" else f"{text}."


def _listen(process: subprocess.Popen, replies: queue.Queue) -> None:
    for line in process.stdout:
        if line.startswith("@@"):
            replies.put(json.loads(line[2:]))
    replies.put(None)


def _environment() -> dict[str, str]:
    import os

    kept = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CGC_", "RUNPOD", "VIRTUAL_ENV"))}
    return {**kept, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "GRADIO_ANALYTICS_ENABLED": "False", "WANDB_MODE": "disabled"}
