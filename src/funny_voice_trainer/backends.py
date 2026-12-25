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


@dataclass(frozen=True)
class TrainingResult:
    moods: Sequence[str]
    """Only moods the trained model can genuinely be conditioned on."""
    details: dict = field(default_factory=dict)
    """JSON-serialisable facts such as base model, steps and loss."""


@dataclass(frozen=True)
class SynthesisRequest:
    speaker: Speaker
    mood: str
    text: str
    model_dir: Path
    output_path: Path
    """Where to write a PCM WAV."""


class VoiceBackend(ABC):
    name: str
    """Stable identifier saved with each model."""
    devices: Sequence[str] = ("local",)

    def check_ready(self) -> None:
        """Raise BackendUnavailable if dependencies or hardware are missing."""

    @abstractmethod
    def train(self, job: TrainingJob) -> TrainingResult: ...

    @abstractmethod
    def synthesize(self, request: SynthesisRequest) -> None: ...


def default_backends() -> list[VoiceBackend]:
    """Installed engines in order of preference. Ticket #3 adds the first one."""
    return []
