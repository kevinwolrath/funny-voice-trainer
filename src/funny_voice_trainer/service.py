"""Training and speech workflows shared by the CLI, website and other code."""

import math
import os
import shutil
import uuid
import wave
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

from . import tags
from .audio import inspect_wav, join_wavs
from .backends import SynthesisRequest, TrainingJob, VoiceBackend, default_backends
from .config import DEFAULT_BUDGET_USD, max_budget_usd
from .errors import ApprovalRequired, BackendError, BackendUnavailable, InvalidInput, NotFound, VoiceError
from .library import Model, Speaker, VoiceLibrary, clean_mood, clean_text
from .tags import TagError

MAX_TAKE = 9999
DEVICES = ("local", "runpod")
API_VERSION = "1.1"
"""Version of what voices(), capabilities() and validate() return; see docs/voice-api.md."""


class VoiceService:
    def __init__(self, library: VoiceLibrary | None = None, backends: Iterable[VoiceBackend] | None = None):
        self.library = library if library is not None else VoiceLibrary()
        self.backends = list(default_backends() if backends is None else backends)

    def train(
        self,
        speaker: str,
        *,
        device: str = "local",
        budget: float | None = None,
        approved: bool = False,
        steps: int | None = None,
        recording_ids: Sequence[str] | None = None,
        engine: str | None = None,
        progress: Callable[[str], None] = lambda message: None,
        stopping: Callable[[], bool] = lambda: False,
    ) -> Model:
        """Train on a speaker's recordings, or only those in ``recording_ids``, and save a new model version.

        ``engine`` is a backend's name; the default is the first one for the device.
        ``approved`` must only be true when a person has agreed to this particular
        cloud run: it uploads the speaker's recordings and spends up to ``budget``.
        Once ``stopping`` returns true, training ends early and the voice so far is saved.
        """
        profile, backend, budget = self.check_training(
            speaker, device=device, budget=budget, approved=approved, steps=steps, recording_ids=recording_ids,
            engine=engine,
        )
        dataset = self.library.export_dataset([speaker], recording_ids)
        try:
            with self.library.workspace() as work:
                output = work / "model"
                output.mkdir()
                try:
                    result = backend.train(TrainingJob(
                        profile, dataset, output, device, progress, stopping, steps, budget,
                    ))
                except VoiceError:
                    raise
                except Exception as error:
                    raise BackendError(f"Training failed: {error}") from error
                if not any(output.iterdir()):
                    raise BackendError("Training finished without producing a model.")
                return self.library.add_model(
                    profile,
                    output,
                    backend=backend.name,
                    device=device,
                    moods=[clean_mood(mood) for mood in result.moods],
                    details=result.details,
                )
        finally:
            with suppress(OSError):  # A locked file must not lose a finished voice.
                self.library.delete_dataset(dataset.id)

    def check_training(
        self,
        speaker: str,
        *,
        device: str = "local",
        budget: float | None = None,
        approved: bool = False,
        steps: int | None = None,
        recording_ids: Sequence[str] | None = None,
        engine: str | None = None,
    ) -> tuple[Speaker, VoiceBackend, float | None]:
        """Raise if training could not start. Has no side effects."""
        profile = self.library.get_speaker(speaker)
        budget = self._check_device(device, budget)
        if steps is not None and not 1 <= steps <= 100_000:
            raise InvalidInput("Steps must be between 1 and 100000.")
        if device == "runpod" and not approved:
            raise ApprovalRequired(
                f"This would upload {profile.name}'s recordings and dialogue to a rented RunPod computer and spend up"
                f" to US${budget:.2f}. Nothing was uploaded or spent. Approve this run explicitly to continue."
            )
        self.library.training_recordings([speaker], recording_ids)
        return profile, self._backend_for(device, engine), budget

    def device_problem(self, device: str, engine: str | None = None) -> str | None:
        """Why training on this device is unavailable, or None if it is ready."""
        try:
            self._backend_for(device, engine)
        except BackendUnavailable as error:
            return str(error)
        return None

    def cloud_plan(
        self, speaker: str, budget: float | None = None, recording_ids: Sequence[str] | None = None, engine: str | None = None
    ) -> dict:
        """What an approved cloud run would upload and spend, for the user to review."""
        profile = self.library.get_speaker(speaker)
        budget = self._check_device("runpod", budget)
        recordings = self.library.training_recordings([speaker], recording_ids)
        backend = self._backend_for("runpod", engine)
        size = sum(self.library.audio_path(recording).stat().st_size for recording in recordings)
        return {
            "speaker": profile.name,
            "recordings": len(recordings),
            "upload_mb": round(size / 1e6, 1),
            "budget": budget,
            **backend.quote(budget, size),
        }

    def _backend_for(self, device: str, engine: str | None = None) -> VoiceBackend:
        """The chosen engine, or the first one that supports the device."""
        if engine is not None and all(b.name != engine for b in self.backends):
            raise InvalidInput(f'Unknown engine "{engine}". Choose from: {", ".join(dict.fromkeys(b.name for b in self.backends))}.')
        backend = next((b for b in self.backends if device in b.devices and engine in (None, b.name)), None)
        if not backend and engine is not None:
            raise BackendUnavailable("This engine only trains on this computer.")
        if not backend:
            raise BackendUnavailable(
                f'No speech engine for "{device}" is installed. Install it with: pip install -e ".[speech]"'
            )
        backend.check_ready()
        return backend

    def speak(
        self,
        speaker: str,
        mood: str,
        text: str,
        output: str | Path | None = None,
        *,
        version: int | None = None,
        overwrite: bool = False,
        strict: bool = False,
        transition_gap: float | None = None,
        take: int = 1,
        progress: Callable[[str], None] = lambda message: None,
        log: Callable[[str], None] = lambda message: None,
    ) -> Path:
        """Generate a WAV with the speaker's latest, or a chosen, model version.

        ``mood`` applies to words outside tags such as ``<angry>...</angry>``; see ``tags``.
        ``strict`` refuses tags that would otherwise be guessed at. Without it, a mood the voice
        lacks becomes ``normal``, and ``log`` is told. ``transition_gap`` is the
        silence in seconds where mood or pace changes without a pause tag. The same line and
        ``take`` always sound the same; another number gives another variation of the whole line.
        """
        if not 1 <= take <= MAX_TAKE:
            raise InvalidInput(f"The take must be from 1 to {MAX_TAKE}.")
        profile = self.library.get_speaker(speaker)
        mood = clean_mood(mood)
        clean_text(text, "Text")
        if output is not None:
            output = Path(output).resolve()
            if output.suffix.lower() != ".wav":
                raise InvalidInput("The output file name must end in .wav.")
            if output.is_dir() or (output.exists() and not overwrite):
                raise InvalidInput(f"The output already exists: {output}")

        model = self._model(profile, version)
        backend = self._engine_of(model)
        line = self._parse(model, backend, mood, text, strict, transition_gap, f"{profile.name}'s model v{model.version}")
        if line.problems:
            raise TagError(line.problems)
        if not backend:
            raise BackendUnavailable(f'The "{model.backend}" engine needed by this model is not installed.')
        parts = line.parts
        backend.check_ready()
        for note in line.notes:
            log(note)

        with self.library.workspace() as work:
            generated = work / "speech.wav"
            try:
                pieces = [work / f"part-{i}.wav" for i in range(len(parts))]
                for number, (part, piece) in enumerate(zip(parts, pieces), 1):
                    where = f"Part {number} of {len(parts)}: " if len(parts) > 1 else ""
                    backend.synthesize(SynthesisRequest(
                        profile, part.mood, part.text, model.path, piece, part.speed,
                        lambda message, where=where: progress(where + message), take,
                    ))
                    inspect_wav(piece)
                join_wavs(pieces, [part.silence for part in parts], generated, parts[-1].silence_after)
            except (wave.Error, EOFError, FileNotFoundError, InvalidInput) as error:
                raise BackendError("Speech generation did not produce valid audio.") from error
            except VoiceError:
                raise
            except Exception as error:
                raise BackendError(f"Speech generation failed: {error}") from error
            if output is None:
                output = self.library.generated_path(profile)
            output.parent.mkdir(parents=True, exist_ok=True)
            # The output may be on another drive: copy beside it, then swap in atomically.
            partial = output.with_name(f".{uuid.uuid4().hex}.wav")
            try:
                shutil.copyfile(generated, partial)
                os.replace(partial, output)
            finally:
                partial.unlink(missing_ok=True)
        return output

    def speak_as(self, voice_id: str, mood: str, text: str, output: str | Path | None = None, *, strict: bool = True, **options) -> Path:
        """``speak`` for other programs: takes a voice's ID, and is strict about tags unless told otherwise."""
        return self.speak(self._voice(voice_id).name, mood, text, output, strict=strict, **options)

    def voices(self) -> dict:
        """The voices that can speak, for other programs. Holds nothing about their recordings."""
        found: dict[str, dict] = {}
        for model in self.library.list_models():
            voice = found.setdefault(model.speaker_id, {"id": model.speaker_id, "name": model.speaker, "versions": []})
            voice["versions"].append(model.version)
        return {"schema_version": API_VERSION, "voices": list(found.values())}

    def capabilities(self, voice_id: str, version: int | None = None) -> dict:
        """What one version of a voice, by default the newest, can be asked to do. Loads no model."""
        model = self._model(self._voice(voice_id), version)
        backend = self._engine_of(model)
        paced = bool(backend and backend.supports_speed)
        return {
            "schema_version": API_VERSION,
            "grammar_version": tags.GRAMMAR_VERSION,
            "voice_id": model.speaker_id,
            "version": model.version,
            "engine": {
                "id": model.backend,
                "title": (backend and backend.title) or model.backend,
                "installed": bool(backend and backend.installed),
            },
            "moods": [{"label": mood, "tag": tags.mood_tag(mood, model.moods)} for mood in model.moods],
            "pace": {"supported": paced, "tags": dict(tags.PACES) if paced else {}},
            "sounds": list(tags.SOUNDS),
            "elongation": ["long"],
            "pause": {
                "tag": "pause",
                "default_seconds": tags.PAUSE,
                "max_seconds": tags.MAX_PAUSE,
                "transition_gap_seconds": tags.TRANSITION_GAP,
            },
        }

    def validate(
        self, voice_id: str, mood: str, text: str, version: int | None = None, *, strict: bool = True, transition_gap: float | None = None
    ) -> dict:
        """Check tagged text exactly as ``speak`` would, without speaking, loading a model or keeping the text."""
        model = self._model(self._voice(voice_id), version)
        parts, problems = (), ()
        try:
            clean_mood(mood)
            clean_text(text, "Text")
        except InvalidInput as error:
            problems = (tags.Problem("invalid_text", str(error)),)
        else:
            line = self._parse(model, self._engine_of(model), mood, text, strict, transition_gap)
            parts, problems = line.parts, line.problems
        return {
            "schema_version": API_VERSION,
            "grammar_version": tags.GRAMMAR_VERSION,
            "voice_id": model.speaker_id,
            "version": model.version,
            "strict": strict,
            "valid": not problems,
            "problems": [asdict(problem) for problem in problems],
            "segments": [] if problems else [
                {
                    "text": part.text, "mood": part.mood, "speed": part.speed, "silence_before": part.silence,
                    "silence_after": part.silence_after, "explicit_pause": part.explicit_pause,
                }
                for part in parts
            ],
        }

    def _voice(self, voice_id: str) -> Speaker:
        for speaker in self.library.list_speakers():
            if speaker.id == voice_id:
                return speaker
        raise NotFound("There is no voice with this ID.")

    def _model(self, speaker: Speaker, version: int | None) -> Model:
        models = self.library.list_models(speaker.name)
        if version is not None:
            models = [model for model in models if model.version == version]
        if not models:
            wanted = "trained model" if version is None else f"model version {version}"
            raise NotFound(f"{speaker.name} has no {wanted}. Run train first.")
        return models[-1]

    def _engine_of(self, model: Model) -> VoiceBackend | None:
        return next((b for b in self.backends if b.name == model.backend), None)

    @staticmethod
    def _parse(
        model: Model, backend: VoiceBackend | None, mood: str, text: str, strict: bool, gap: float | None, voice: str = "This voice"
    ) -> tags.Line:
        return tags.parse(
            text, mood, model.moods, strict=strict, supports_speed=bool(backend and backend.supports_speed),
            transition_gap=tags.TRANSITION_GAP if gap is None else tags.check_gap(gap),
            voice=voice, engine=(backend and backend.title) or model.backend,
        )

    @staticmethod
    def _check_device(device: str, budget: float | None) -> float | None:
        """Validate the request and return the spending limit for cloud runs."""
        if device not in DEVICES:
            raise InvalidInput(f'Unknown device "{device}". Choose from: {", ".join(DEVICES)}.')
        if device == "local":
            if budget is not None:
                raise InvalidInput("Budget only applies to the runpod device.")
            return None
        cap = max_budget_usd()
        amount = budget if budget is not None else DEFAULT_BUDGET_USD if cap is None else min(cap, DEFAULT_BUDGET_USD)
        if not (math.isfinite(amount) and amount > 0):
            raise InvalidInput("Budget must be more than US$0.")
        if cap is not None and amount > cap:
            raise InvalidInput(f"Budget must be at most US${cap:.2f}, the limit in the .env file.")
        return amount
