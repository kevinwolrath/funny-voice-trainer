"""Training and speech workflows shared by the CLI, website and other code."""

import math
import os
import shutil
import uuid
import wave
from collections.abc import Callable, Iterable
from pathlib import Path

from .audio import inspect_wav
from .backends import SynthesisRequest, TrainingJob, VoiceBackend, default_backends
from .config import max_budget_usd
from .errors import ApprovalRequired, BackendError, BackendUnavailable, InvalidInput, NotFound, VoiceError
from .library import Model, VoiceLibrary, clean_mood, clean_text

DEVICES = ("local", "runpod")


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
        progress: Callable[[str], None] = lambda message: None,
    ) -> Model:
        """Train on all of a speaker's recordings and save a new model version."""
        profile = self.library.get_speaker(speaker)
        self._check_device(device, budget)
        self.library.training_recordings([speaker])
        backend = next((b for b in self.backends if device in b.devices), None)
        if not backend:
            raise BackendUnavailable(
                "No TTS training engine is installed yet, so nothing was trained. Your recordings are saved."
            )
        backend.check_ready()

        dataset = self.library.export_dataset([speaker])
        try:
            with self.library.workspace() as work:
                output = work / "model"
                output.mkdir()
                try:
                    result = backend.train(TrainingJob(profile, dataset, output, device, progress))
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
                    dataset_id=dataset.id,
                    details=result.details,
                )
        except BaseException:
            self.library.delete_dataset(dataset.id)
            raise

    def speak(
        self,
        speaker: str,
        mood: str,
        text: str,
        output: str | Path | None = None,
        *,
        version: int | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Generate a WAV with the speaker's latest, or a chosen, model version."""
        profile = self.library.get_speaker(speaker)
        mood, text = clean_mood(mood), clean_text(text, "Text")
        if output is not None:
            output = Path(output).resolve()
            if output.suffix.lower() != ".wav":
                raise InvalidInput("The output file name must end in .wav.")
            if output.is_dir() or (output.exists() and not overwrite):
                raise InvalidInput(f"The output already exists: {output}")

        models = self.library.list_models(speaker)
        if version is not None:
            models = [model for model in models if model.version == version]
        if not models:
            wanted = "trained model" if version is None else f"model version {version}"
            raise NotFound(f"{profile.name} has no {wanted}. Run train first.")
        model = models[-1]
        if mood not in model.moods:
            raise InvalidInput(
                f'{profile.name}\'s model v{model.version} was not trained for mood "{mood}".'
                f" Available: {', '.join(model.moods) or 'none'}."
            )
        backend = next((b for b in self.backends if b.name == model.backend), None)
        if not backend:
            raise BackendUnavailable(f'The "{model.backend}" engine needed by this model is not installed.')
        backend.check_ready()

        with self.library.workspace() as work:
            generated = work / "speech.wav"
            try:
                backend.synthesize(SynthesisRequest(profile, mood, text, model.path, generated))
                inspect_wav(generated)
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

    @staticmethod
    def _check_device(device: str, budget: float | None) -> None:
        if device not in DEVICES:
            raise InvalidInput(f'Unknown device "{device}". Choose from: {", ".join(DEVICES)}.')
        if device == "local":
            if budget is not None:
                raise InvalidInput("Budget only applies to the runpod device.")
            return
        cap = max_budget_usd()
        amount = cap if budget is None else budget
        if not (math.isfinite(amount) and 0 < amount <= cap):
            raise InvalidInput(f"Budget must be more than US$0 and at most US${cap:.2f}.")
        # Deliberately unconditional: there is no way to approve a cloud run until ticket #5.
        raise ApprovalRequired(
            "RunPod training is not enabled: it needs explicit approval, which this version cannot collect."
            " Nothing was uploaded and no cost was incurred."
        )
