"""Saves a voice while it trains, so that stopping, a crash or a time limit does not lose the work.

``Saver`` runs inside the process that trains. The engine's worker, which started that
process, reads the result with ``run_training``.
"""

import json
import math
import os
import time
from pathlib import Path

from worker_common import run

SAVED = "Saved the training so far"


class Stopped(Exception):
    """Training was asked to stop, and what it learned has been saved."""


class Saver:
    """Settings come from the environment, because the engines' official scripts own the command line."""

    def __init__(self, weights):
        """``weights(model)`` returns the tensors that make up the voice."""
        self._weights, self._folder = weights, Path(os.environ["SAVE_FOLDER"])
        self._every = float(os.environ.get("SAVE_SECONDS") or 300)
        self._stop_at = float(os.environ.get("STOP_AT") or math.inf)
        self._last = time.monotonic()
        self._latest = None

    def step(self, number: int, model) -> None:
        """Call after every training step."""
        self._latest = (number, model)
        stop = (self._folder / "stop").exists() or time.time() > self._stop_at
        if stop:
            self._save(complete=False)
            raise Stopped
        if time.monotonic() - self._last >= self._every:
            try:
                self._save(complete=False)
            except Exception as error:  # Such as a full disk: a missed save must not end the training.
                self._last = time.monotonic()
                print(f"Could not save the training so far: {type(error).__name__}", flush=True)

    def finish(self) -> None:
        self._save(complete=True)

    def _save(self, complete: bool) -> None:
        from safetensors.torch import save_file

        number, model = self._latest
        new = self._folder / "new.safetensors"
        save_file(self._weights(model), new, metadata={"format": "pt", "step": str(number), "complete": str(int(complete))})
        for attempt in range(20):
            try:
                os.replace(new, self._folder / "trained.safetensors")  # A crash while writing leaves the previous one.
                break
            except PermissionError:  # Windows: another program, such as a virus scanner, has it open.
                if attempt == 19:
                    raise
                time.sleep(0.5)
        self._last = time.monotonic()
        print(f"\n{SAVED}", flush=True)  # On its own line, even after a progress bar.


def run_training(command: list, request: dict, total: int, on_line, on_save, env: dict | None = None) -> dict:
    """Train in another process and return the facts about the weights it left in ``trained.safetensors``.

    ``on_save(facts)`` is called for each save on the way if the request asks to publish them.
    """
    folder = Path(request["work"])
    trained = folder / "trained.safetensors"

    def facts(reason: str = "") -> dict:
        from safetensors import safe_open

        with safe_open(trained, "pt") as file:
            saved = file.metadata()
        if saved["complete"] == "1":
            return {"steps": int(saved["step"])}
        stopped = f"Stopped at step {saved['step']} of {total}."
        return {"steps": int(saved["step"]), "stopped": f"{stopped} {reason}".strip()}

    def line_seen(line: str) -> None:
        if line.strip() == SAVED:
            if request.get("publish"):
                on_save(facts())
        else:
            on_line(line)

    settings = {"SAVE_FOLDER": folder, "SAVE_SECONDS": request.get("save_seconds"), "STOP_AT": request.get("stop_at")}
    reason = ""
    try:
        run(command, line_seen, env={**(env or {}), **{k: str(v) for k, v in settings.items() if v}})
    except RuntimeError as error:
        if not trained.is_file():
            raise
        reason = f"Training failed after that: {error}"
    return facts(reason)


def pack_changes(base: Path, trained: Path, target: Path) -> None:
    """Write only what training changed, which is far smaller to send than the whole model."""
    import zlib

    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    changes, plain = {}, {}
    with safe_open(base, "pt") as before, safe_open(trained, "pt") as after:
        known = set(before.keys())
        for name in after.keys():
            new = after.get_tensor(name).contiguous()
            old = before.get_tensor(name) if name in known else None
            if old is None or (old.dtype, old.shape) != (new.dtype, new.shape):
                plain[name] = new
                continue
            difference = _bytes(new) ^ _bytes(old)
            if difference.any():
                # Grouping each number's high bytes and low bytes: the high ones rarely change, so they shrink to nothing.
                grouped = difference.reshape(-1, new.element_size()).T.tobytes()
                changes[name] = torch.from_numpy(np.frombuffer(bytearray(zlib.compress(grouped, 1)), np.uint8))
        names = json.dumps(sorted(after.keys()))
    save_file(
        {**{f"changed:{k}": v for k, v in changes.items()}, **{f"new:{k}": v for k, v in plain.items()}},
        target, metadata={"names": names},
    )


def unpack_changes(base: Path, changes: Path) -> dict:
    """The trained tensors, exactly as they were before ``pack_changes``."""
    import zlib

    import numpy as np
    import torch
    from safetensors import safe_open

    result = {}
    with safe_open(base, "pt") as before, safe_open(changes, "pt") as packed:
        present = set(packed.keys())
        for name in json.loads(packed.metadata()["names"]):
            if f"new:{name}" in present:
                result[name] = packed.get_tensor(f"new:{name}")
                continue
            old = before.get_tensor(name)
            if f"changed:{name}" in present:
                grouped = np.frombuffer(zlib.decompress(packed.get_tensor(f"changed:{name}").numpy().tobytes()), np.uint8)
                difference = grouped.reshape(old.element_size(), -1).T.reshape(-1)
                old = torch.frombuffer(bytearray((_bytes(old) ^ difference).tobytes()), dtype=old.dtype).reshape(old.shape)
            result[name] = old
    return result


def _bytes(tensor):
    import torch

    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
