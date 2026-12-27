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
    TrainingCancelled,
    VoiceError,
)
from .importer import ImportReport, RowProblem, import_folder
from .library import (
    DEFAULT_MOODS,
    Dataset,
    LinkReport,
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
    "ImportReport",
    "InvalidInput",
    "LinkReport",
    "Model",
    "MoodStats",
    "NotFound",
    "Recording",
    "RowProblem",
    "Speaker",
    "SpeakerSummary",
    "SynthesisRequest",
    "TrainingCancelled",
    "TrainingJob",
    "TrainingResult",
    "VoiceBackend",
    "VoiceError",
    "VoiceLibrary",
    "VoiceService",
    "default_backends",
    "import_folder",
    "resolve_data_root",
]
