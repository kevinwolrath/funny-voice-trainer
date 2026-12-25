"""Errors with messages suitable for showing directly to a user."""


class VoiceError(Exception):
    """Base class for every expected failure."""


class InvalidInput(VoiceError):
    """The request or the supplied data is not usable."""


class NotFound(VoiceError):
    """A speaker, recording or model does not exist."""


class ConflictError(VoiceError):
    """The change would overwrite or duplicate existing data."""


class ApprovalRequired(VoiceError):
    """The action could cost money or upload data and has not been approved."""


class BackendUnavailable(VoiceError):
    """No installed TTS backend can do this."""


class BackendError(VoiceError):
    """The TTS backend ran and failed."""


class TrainingCancelled(VoiceError):
    """The user stopped training."""
