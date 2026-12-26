"""Chatterbox: instant cloning. Resemble AI published no fine-tuning method, and retired it in August 2026."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker_common import progress, serve  # noqa: E402

model = None


def speak(request):
    global model
    from chatterbox.tts import ChatterboxTTS

    if not model:
        progress("Loading the voice...")
        model = ChatterboxTTS.from_pretrained(device="cuda")
        progress("Talking...")
    # The README's settings for general and for expressive speech.
    lively = request["mood"] != "normal"
    audio = model.generate(
        request["text"], audio_prompt_path=request["reference_audio"],
        exaggeration=0.7 if lively else 0.5, cfg_weight=0.3 if lively else 0.5,
    )
    return audio.squeeze(0).numpy(), model.sr


serve(speak)
