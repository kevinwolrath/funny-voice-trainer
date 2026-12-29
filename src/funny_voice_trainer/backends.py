"""The contract a TTS engine implements to plug into the shared service."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .library import Dataset, Speaker


@dataclass(frozen=True)
class TrainingJob:
    speaker: Speaker
    dataset: Dataset
    output_dir: Path
    """Empty directory; everything written here becomes the saved model."""
    device: str
    progress: Callable[[str], None]
    """Call often: it raises to stop the job when the user cancels."""
    stopping: Callable[[], bool] = lambda: False
    """True once the user wants to stop and keep what was learned so far. Check it while training."""
    steps: int | None = None
    """Training steps, or None for the engine's default."""
    budget: float | None = None
    """Spending limit in US dollars; set only for approved cloud jobs."""


@dataclass(frozen=True)
class TrainingResult:
    moods: Sequence[str]
    """Only moods the trained model can genuinely be conditioned on."""
    details: dict = field(default_factory=dict)
    """JSON-serialisable facts such as base model, steps and loss. ``stopped`` says why training ended early, if it did."""


@dataclass(frozen=True)
class SynthesisRequest:
    speaker: Speaker
    mood: str
    text: str
    model_dir: Path
    output_path: Path
    """Where to write a PCM WAV."""
    speed: float = 1.0
    """Pace, where 1 is natural. Only set for backends with ``supports_speed``."""
    progress: Callable[[str], None] = lambda message: None
    """Say what is happening. Never include the words being spoken."""
    take: int = 1
    """Which variation to make. The same request with the same take must give the same speech."""


class VoiceBackend(ABC):
    name: str
    """Stable identifier saved with each model."""
    title: str = ""
    """Name shown to people. Defaults to ``name``."""
    description: str = ""
    experimental: bool = False
    supports_speed: bool = False
    devices: Sequence[str] = ("local",)
    installed: bool = True
    """Whether the engine's own files are on this computer."""

    def check_ready(self) -> None:
        """Raise BackendUnavailable if dependencies or hardware are missing."""

    def quote(self, budget: float, upload_bytes: int) -> dict:
        """Cloud engines only: hardware, hourly price, time limit and worst-case cost within ``budget``."""
        return {}

    @abstractmethod
    def train(self, job: TrainingJob) -> TrainingResult: ...

    @abstractmethod
    def synthesize(self, request: SynthesisRequest) -> dict | None:
        """Write the speech. May return measurements, such as seconds taken."""


def default_backends() -> list[VoiceBackend]:
    """Installed engines in order of preference; empty without the ``speech`` extra."""
    from .cloud import CloudBackend, CloudF5Backend, CloudQwenBackend
    from .cloud_control import CloudControl
    from .engines import SpeechT5Backend, speech_installed
    from .external import external_backends

    if not speech_installed():
        return []
    control, external = CloudControl.find(), external_backends()
    local = {backend.name: backend for backend in external}
    # The first backend with a voice's name speaks it, so the local ones go before their cloud twins.
    return [
        SpeechT5Backend(), CloudBackend(control=control), *external,
        CloudF5Backend(local["f5-tuned"], control=control), CloudQwenBackend(local["qwen3-tuned"], control=control),
    ]
