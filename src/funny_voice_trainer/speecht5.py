"""Fine-tuning and inference for SpeechT5, conditioned on speaker and mood.

SpeechT5's decoder takes a 512-value voice vector. Here that vector is trained:
one shared vector for the speaker plus one offset per mood, learned together with
the network weights. Choosing a mood therefore changes a real model input that
was fitted to that mood's recordings.

Imports PyTorch, so import this module only when it is needed. It also runs as
``python -m funny_voice_trainer.speecht5 DATASET OUTPUT`` on a remote GPU.
"""

import argparse
import json
import math
import random
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile
import soxr
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    SpeechT5FeatureExtractor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
    SpeechT5Tokenizer,
)
from transformers.utils import logging as transformers_logging

from .config import setting
from .errors import BackendError, InvalidInput, TrainingCancelled

# Loading messages about unused weights would alarm users without helping them.
transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()

SAMPLE_RATE = 16000
BASE_MODEL = "microsoft/speecht5_tts"
VOCODER = "microsoft/speecht5_hifigan"
MIN_SECONDS, MAX_SECONDS = 0.4, 20.0
_BATCH = 4


def _load_audio(path: Path) -> np.ndarray:
    audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = soxr.resample(audio, rate, SAMPLE_RATE)
    peak = float(np.abs(audio).max(initial=0))
    if peak < 1e-3:
        return audio[:0]
    loud = np.flatnonzero(np.abs(audio) > peak * 0.02)
    margin = SAMPLE_RATE // 10
    return audio[max(0, loud[0] - margin) : loud[-1] + margin] * (0.9 / peak)


def _examples(dataset: Path, tokenizer, extractor, reduction: int, progress) -> list[dict]:
    examples = []
    for line in (dataset / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        audio = _load_audio(dataset / row["audio"])
        seconds = len(audio) / SAMPLE_RATE
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            reason = "is silent" if not seconds else f"has {seconds:.1f}s of speech"
            # By ID, not words: cloud runs pass these messages through other programs' logs.
            progress(f"Skipping recording {Path(row['audio']).stem}: it {reason}; clips need {MIN_SECONDS} to {MAX_SECONDS:.0f}s.")
            continue
        mel = extractor(audio_target=audio, sampling_rate=SAMPLE_RATE).input_values[0]
        examples.append(
            {
                "ids": torch.tensor(tokenizer(row["text"], normalize=True).input_ids),
                "mel": torch.as_tensor(np.asarray(mel[: len(mel) - len(mel) % reduction]), dtype=torch.float32),
                "mood": row["mood"],
            }
        )
    if not examples:
        raise InvalidInput("None of the recordings can be used for training. Record some clear clips of 1 to 20 seconds.")
    return examples


def _collate(batch: list[dict], moods: list[str], pad: int, device: str) -> dict:
    pad_sequence = torch.nn.utils.rnn.pad_sequence
    ids = pad_sequence([e["ids"] for e in batch], batch_first=True, padding_value=pad)
    lengths = torch.tensor([len(e["ids"]) for e in batch])
    return {
        "input_ids": ids.to(device),
        "attention_mask": (torch.arange(ids.shape[1])[None] < lengths[:, None]).long().to(device),
        "labels": pad_sequence([e["mel"] for e in batch], batch_first=True, padding_value=-100.0).to(device),
        "mood": torch.tensor([moods.index(e["mood"]) for e in batch], device=device),
    }


def train(
    dataset: Path,
    output: Path,
    *,
    steps: int,
    progress: Callable[[str], None],
    stopping: Callable[[], bool] = lambda: False,
    save_seconds: float = 300,
    on_save: Callable[[], None] = lambda: None,
) -> dict:
    """Fine-tune on a dataset snapshot and save a self-contained model directory.

    The voice so far is saved every ``save_seconds``, and kept if training then fails.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    base_model = setting("FUNNY_VOICE_BASE_MODEL") or BASE_MODEL
    vocoder = setting("FUNNY_VOICE_VOCODER") or VOCODER
    torch.manual_seed(0)
    order = random.Random(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    progress(f"Loading the speech model on {torch.cuda.get_device_name() if device == 'cuda' else 'the CPU (slow)'}...")
    try:
        tokenizer = SpeechT5Tokenizer.from_pretrained(base_model)
        extractor = SpeechT5FeatureExtractor.from_pretrained(base_model)
        # Randomly skipping layers can skip them all, which leaves the attention loss undefined.
        model = SpeechT5ForTextToSpeech.from_pretrained(base_model, encoder_layerdrop=0.0, decoder_layerdrop=0.0)
        model.to(device)
        voice_decoder = SpeechT5HifiGan.from_pretrained(vocoder)
    except OSError as error:
        raise BackendError(
            f"The base speech model could not be loaded. The first run downloads it from huggingface.co. ({error})"
        ) from error

    examples = _examples(Path(dataset), tokenizer, extractor, model.config.reduction_factor, progress)
    moods = sorted({e["mood"] for e in examples})
    size = model.config.speaker_embedding_dim
    speaker = torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(size, device=device), dim=0))
    offsets = torch.nn.Parameter(torch.zeros(len(moods), size, device=device))

    # The encoder's convolutional front end is unused for text, so some parameters never get gradients.
    base_lr, vector_lr = 5e-5, 5e-3
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": base_lr, "peak": base_lr},
            {"params": [speaker, offsets], "lr": vector_lr, "peak": vector_lr, "weight_decay": 0.0},
        ]
    )
    # Find the voice vector first, so the network is not pulled towards a random one.
    vector_only = steps // 10
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    queue: list[dict] = []
    losses: list[float] = []

    def save() -> dict:
        folder = output.with_name(f"{output.name}-new")
        model.save_pretrained(folder / "model")
        tokenizer.save_pretrained(folder / "model")
        voice_decoder.save_pretrained(folder / "vocoder")
        save_file(
            {"speaker": speaker.detach().cpu().contiguous(), "moods": offsets.detach().cpu().contiguous()},
            folder / "voice.safetensors",
        )
        window = max(1, min(20, len(losses) // 4))
        voice = {
            "moods": moods,
            "details": {
                "base_model": base_model,
                "steps": len(losses),
                "clips": len(examples),
                "first_loss": round(sum(losses[:window]) / window, 4),
                "last_loss": round(sum(losses[-window:]) / window, 4),
                "trained_on": device,
            },
        }
        if len(losses) < steps:
            voice["details"]["stopped"] = f"Stopped at step {len(losses)} of {steps}."
        (folder / "voice.json").write_text(json.dumps(voice, indent=2), encoding="utf-8")
        previous = output.with_name(f"{output.name}-old")
        shutil.rmtree(previous, ignore_errors=True)
        output.replace(previous)
        try:
            folder.replace(output)
        except OSError:
            previous.replace(output)
            raise
        shutil.rmtree(previous, ignore_errors=True)
        return voice

    voice, last_save = None, time.monotonic()
    try:
        for step in range(steps):
            while len(queue) < _BATCH:
                queue += order.sample(examples, len(examples))
            batch = _collate(queue[:_BATCH], moods, tokenizer.pad_token_id, device)
            queue = queue[_BATCH:]
            remaining = 1 - step / steps
            optimizer.param_groups[0]["lr"] = 0.0 if step < vector_only else base_lr * remaining
            optimizer.param_groups[1]["lr"] = vector_lr * remaining

            vectors = speaker + offsets[batch.pop("mood")]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**batch, speaker_embeddings=vectors).loss
            value = loss.item()
            if not math.isfinite(value):
                raise BackendError(f"Training became unstable at step {step + 1}. Check the recordings for noise or clipping.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(), speaker, offsets], 1.0)
            optimizer.step()
            losses.append(value)
            if (step + 1) % 10 == 0 or step + 1 == steps:
                recent = losses[-10:]
                progress(f"Step {step + 1} of {steps}, loss {sum(recent) / len(recent):.3f}")
            if stopping():
                break
            if time.monotonic() - last_save >= save_seconds and step + 1 < steps:
                try:
                    voice = save()
                    on_save()
                except OSError:  # Such as a full disk: a missed save must not end the training.
                    progress("Could not save the training so far. Carrying on...")
                last_save = time.monotonic()
        progress("Saving the model...")
        return save()
    except TrainingCancelled:
        raise
    except Exception as error:
        if not voice:
            raise
        voice["details"]["stopped"] += f" Training failed after that: {error}"
        (output / "voice.json").write_text(json.dumps(voice, indent=2), encoding="utf-8")
        return voice


def _split(text: str, limit: int = 180) -> list[str]:
    """Split into sentences, then words, because long inputs make the model lose its place."""
    parts: list[str] = []
    for sentence in re.split(r"(?<=[.!?;:])\s+", text):
        current = ""
        for word in sentence.split():
            if current and len(current) + len(word) >= limit:
                parts.append(current)
                current = ""
            current = f"{current} {word}".strip()
        parts.append(current)
    return [p for p in parts if p]


class Voice:
    """A trained model loaded for speech generation."""

    def __init__(self, folder: Path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.moods = json.loads((folder / "voice.json").read_text(encoding="utf-8"))["moods"]
        self.tokenizer = SpeechT5Tokenizer.from_pretrained(folder / "model")
        self.model = SpeechT5ForTextToSpeech.from_pretrained(folder / "model").to(self.device).eval()
        self.vocoder = SpeechT5HifiGan.from_pretrained(folder / "vocoder").to(self.device).eval()
        self.vectors = load_file(folder / "voice.safetensors", device=self.device)

    @torch.inference_mode()
    def say(self, text: str, mood: str, path: Path) -> None:
        vector = (self.vectors["speaker"] + self.vectors["moods"][self.moods.index(mood)])[None]
        pause = np.zeros(SAMPLE_RATE // 6, dtype=np.float32)
        pieces = []
        for part in _split(text):
            ids = self.tokenizer(part, normalize=True, return_tensors="pt").input_ids.to(self.device)
            speech = self.model.generate_speech(ids, vector, vocoder=self.vocoder)
            pieces += [speech.float().cpu().numpy(), pause]
        audio = np.concatenate(pieces)
        if not np.isfinite(audio).all():
            raise BackendError("The model produced unusable audio. Train a new version with more recordings.")
        soundfile.write(path, np.clip(audio, -1, 1), SAMPLE_RATE, subtype="PCM_16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--save-seconds", type=float, default=300)
    parser.add_argument("--stop-at", type=float, default=math.inf, help="when to stop early, in seconds since 1970")
    options = parser.parse_args()
    train(
        options.dataset, options.output, steps=options.steps, progress=lambda m: print(m, flush=True),
        stopping=lambda: time.time() > options.stop_at, save_seconds=options.save_seconds,
        on_save=lambda: print("Saved the training so far", flush=True),
    )
