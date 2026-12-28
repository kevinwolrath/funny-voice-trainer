"""Backends registered by default. PyTorch is only imported when one is used."""

import json
from importlib.util import find_spec
from pathlib import Path

from .backends import SynthesisRequest, TrainingJob, TrainingResult, VoiceBackend
from .external import graphics_card

LOCAL_STEPS = 1000


def speech_installed() -> bool:
    return all(find_spec(name) for name in ("torch", "transformers", "sentencepiece", "soundfile", "soxr"))


def read_result(folder: Path) -> TrainingResult:
    voice = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
    return TrainingResult(voice["moods"], voice["details"])


class SpeechT5Backend(VoiceBackend):
    name = "speecht5"
    title = "SpeechT5"
    description = "The original engine. Trains on every chosen clip. Licence: MIT."
    devices = ("local",)

    def __init__(self):
        self._loaded = None

    def _release(self) -> None:
        self._loaded = None
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def train(self, job: TrainingJob) -> TrainingResult:
        from . import speecht5

        with graphics_card.use(self, self._release, job.progress):
            self._loaded = None  # Free GPU memory held by a loaded voice.
            speecht5.train(
                job.dataset.path,
                job.output_dir,
                steps=job.steps or LOCAL_STEPS,
                progress=job.progress,
                stopping=job.stopping,
            )
        return read_result(job.output_dir)

    def synthesize(self, request: SynthesisRequest) -> None:
        from . import speecht5

        with graphics_card.use(self, self._release, request.progress):
            if not self._loaded or self._loaded[0] != request.model_dir:
                request.progress("Loading the voice...")
                self._loaded = None
                self._loaded = (request.model_dir, speecht5.Voice(request.model_dir))
            request.progress("Talking...")
            self._loaded[1].say(request.text, request.mood, request.output_path)

