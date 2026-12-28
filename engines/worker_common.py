"""Runs inside an engine's own environment and serves requests from the app.

Requests are JSON lines on standard input. Replies are lines starting with ``@@`` on
standard output; everything else an engine prints is ignored by the app.
"""

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ENGINES = Path(__file__).resolve().parent


def reply(**message) -> None:
    sys.stdout.write("\n@@" + json.dumps(message) + "\n")
    sys.stdout.flush()


def progress(message: str) -> None:
    reply(progress=message)


def run(command: list, on_line=lambda line: None, **options) -> None:
    """Run one of the engine's official scripts, showing its output to ``on_line``."""
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", **options.pop("env", {})}
    process = subprocess.Popen(
        [str(part) for part in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=environment, **options,
    )
    tail = []
    for line in process.stdout:
        tail = [*tail[-60:], line]
        on_line(line)
    if process.wait():
        # Only error lines: engines may print the words they are training on.
        errors = [line.strip() for line in tail if "Error" in line]
        raise RuntimeError(f"{Path(str(command[1])).name} stopped with code {process.returncode}. {' '.join(errors[-2:])[-500:]}")


def used_gb() -> float:
    """The most graphics memory this process has reserved since the last request."""
    import torch

    return round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else 0.0


def serve(speak, train=None, unpack=None) -> None:
    """``speak(request)`` returns (audio, sample rate); ``train`` and ``unpack`` return details to save."""
    import soundfile
    import torch

    reply(ready=True)
    message = "Loading the voice..."  # Importing an engine for the first line takes several seconds.
    for line in sys.stdin:
        request = json.loads(line)
        started = time.monotonic()
        try:
            torch.cuda.reset_peak_memory_stats()
            if request["action"] != "speak":
                details = {"train": train, "unpack": unpack}[request["action"]](request)
            else:
                progress(message)
                message = "Talking..."
                torch.manual_seed(request.get("seed", 0))
                audio, rate = speak(request)
                soundfile.write(request["output"], audio, rate, subtype="PCM_16")
                details = {"audio_seconds": round(len(audio) / rate, 2), "peak_gb": used_gb()}
            reply(done={"seconds": round(time.monotonic() - started, 2), **details})
        except Exception as error:
            traceback.print_exc()
            memory = isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()
            reply(error="The graphics card ran out of memory." if memory else f"{type(error).__name__}: {error}"[:600])
            torch.cuda.empty_cache()
