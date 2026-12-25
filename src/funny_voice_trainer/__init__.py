"""Shared voice training and synthesis package."""

from .backends import SynthesisRequest, TrainingJob, TrainingResult, VoiceBackend, default_backends
from .config import resolve_data_root
from .errors import (
    ApprovalRequired,
    BackendError,
    BackendUnavailable,
    ConflictError,
    InvalidInput,
    NotFound,
    VoiceError,
)
from .library import (
    DEFAULT_MOODS,
    Dataset,
    Model,
    MoodStats,
    Recording,
    Speaker,
    SpeakerSummary,
    VoiceLibrary,
)
from .service import DEVICES, VoiceService

__all__ = [
    "DEFAULT_MOODS",
    "DEVICES",
    "ApprovalRequired",
    "BackendError",
    "BackendUnavailable",
    "ConflictError",
    "Dataset",
    "InvalidInput",
    "Model",
    "MoodStats",
    "NotFound",
    "Recording",
    "Speaker",
    "SpeakerSummary",
    "SynthesisRequest",
    "TrainingJob",
    "TrainingResult",
    "VoiceBackend",
    "VoiceError",
    "VoiceLibrary",
    "VoiceService",
    "default_backends",
    "resolve_data_root",
]
