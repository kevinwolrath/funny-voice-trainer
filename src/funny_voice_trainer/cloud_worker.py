"""The training job as it runs on the rented computer.

cloud-gpu-controller uploads this file with bundle.zip, runs it, and collects
voice.zip. It uses only the standard library until the speech tools are installed.
"""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SAVE_SECONDS = 180
SAVE_FOLDERS = ("saves/1", "saves/2")
"""Used in turn: while a new save is written or sent, the one before it stays whole."""
RESULT_SUFFIXES = {".json", ".safetensors", ".model", ".txt"}  # No formats that can run code when loaded.
_INSTALLED = "import importlib.metadata, sys; sys.exit(importlib.metadata.version(sys.argv[1]) != sys.argv[2])"


def part_names(parts: int) -> list[str]:
    return ["voice.zip"] if parts == 1 else [f"voice.zip.{number}" for number in range(1, parts + 1)]


def split(whole: Path, targets: list[Path]) -> None:
    """Cut a file into equal parts, so that each is small enough to collect."""
    size = -(-whole.stat().st_size // len(targets))
    with whole.open("rb") as source:
        for target in targets:
            left = size
            with target.open("wb") as part:
                while data := source.read(min(left, 1 << 20)):
                    part.write(data)
                    left -= len(data)


def pack(voice: Path, folder: Path, parts: int) -> list[Path]:
    """Write the voice as one archive, or the parts of one."""
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / name for name in part_names(parts)]
    archive = files[0] if parts == 1 else folder / "whole.zip"
    with zipfile.ZipFile(archive, "w") as result:
        for path in voice.rglob("*"):
            if path.is_file() and path.suffix in RESULT_SUFFIXES:
                result.write(path, path.relative_to(voice).as_posix())
    if parts > 1:
        split(archive, files)
        archive.unlink()
    return files


class Saves:
    """Offers the voice so far to the controller, which copies it home during training."""

    def __init__(self, voice: Path, parts: int, max_mb: int):
        self._voice, self._parts, self._max_mb, self._count = voice, parts, max_mb, 0

    def publish(self) -> None:
        if sum(path.stat().st_size for path in self._voice.rglob("*") if path.is_file()) > self._max_mb * 1e6:
            return  # The controller limits each job's total, and the finished voice must fit.
        self._count += 1
        target = Path(os.environ["CGC_OUTPUTS"], SAVE_FOLDERS[self._count % 2])
        target.mkdir(parents=True, exist_ok=True)
        files = pack(self._voice, Path("packing"), self._parts)
        # The controller sends files one by one, so the app needs this to tell a whole save from a mixture of two.
        about = Path("packing", "about.json")
        about.write_text(json.dumps({"number": self._count, "files": {file.name: _sha256(file) for file in files}}))
        for file in (*files, about):
            os.replace(file, target / file.name)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1 << 20):
            digest.update(data)
    return digest.hexdigest()


def use_python_with_torch() -> None:
    """The image may have several Pythons, and only one has PyTorch."""
    if importlib.util.find_spec("torch"):
        return
    for name in ("python3", "python", "/usr/local/bin/python3", "/usr/local/bin/python", "/opt/conda/bin/python"):
        python = shutil.which(name)
        if python and subprocess.run([python, "-c", "import torch"], capture_output=True).returncode == 0:
            os.execv(python, [python, *sys.argv])
    raise SystemExit("PyTorch was not found in the container image.")


def tune_engine(folder: Path, options: dict, output: Path, environment: dict, stop_at: float, saves: Saves) -> None:
    """Run an experimental engine's worker, as external.py does on the user's computer."""
    request = {
        **options["request"], "work": str(Path("work").resolve()), "model": str(output.resolve()),
        "publish": True, "save_seconds": SAVE_SECONDS, "stop_at": stop_at,
    }
    Path("work").mkdir()
    request["reference_audio"] = str((folder / request["reference_audio"]).resolve())
    for clip in request["clips"]:
        clip["audio"] = str((folder / clip["audio"]).resolve())
    done = None
    with open("engine.log", "w", encoding="utf-8") as log:  # May contain spoken words, so it is never printed.
        process = subprocess.Popen(
            [sys.executable, str(folder / "engines" / options["engine"] / "worker.py")], env=environment,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", errors="replace",
        )
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.close()  # The worker ends after this request.
        for line in process.stdout:
            if not line.startswith("@@"):
                continue
            reply = json.loads(line[2:])
            if "progress" in reply:
                print(reply["progress"], flush=True)
            elif "saved" in reply:
                (output / "done.json").write_text(json.dumps(reply["saved"]), encoding="utf-8")
                saves.publish()
            elif "error" in reply:
                raise SystemExit(f"The engine reported: {reply['error']}")
            elif "done" in reply:
                done = reply["done"]
    if process.wait() or done is None:
        raise SystemExit("The engine stopped unexpectedly.")
    (output / "done.json").write_text(json.dumps(done), encoding="utf-8")


def main() -> None:
    started = time.time()
    use_python_with_torch()
    folder, output = Path("bundle"), Path("voice")
    with zipfile.ZipFile(Path(os.environ["CGC_INPUTS"], "bundle.zip")) as bundle:
        bundle.extractall(folder)
    options = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    environment = {
        **os.environ,
        "PYTHONPATH": str((folder / "src").resolve()),
        "PYTHONIOENCODING": "utf-8",
        "PIP_BREAK_SYSTEM_PACKAGES": "1",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",  # Some images turn on a downloader they do not include.
    }
    missing = [
        requirement
        for requirement in options["requirements"]
        if subprocess.run([sys.executable, "-c", _INSTALLED, *requirement.split("==")], capture_output=True).returncode
    ]
    if missing:
        print("Installing the speech tools...", flush=True)
        versions = ["-c", str(folder / "constraints.txt")] if "engine" in options else []
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *versions, *missing], env=environment, check=True)
    output.mkdir()
    parts, stop_at = options.get("parts", 1), started + options["train_seconds"]
    saves = Saves(output, parts, options["max_save_mb"])
    if "engine" in options:
        tune_engine(folder, options, output, environment, stop_at, saves)
    else:
        command = [sys.executable, "-m", "funny_voice_trainer.speecht5", str(folder / "dataset"), str(output),
                   "--steps", str(options["steps"]), "--save-seconds", str(SAVE_SECONDS), "--stop-at", str(stop_at)]
        with subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, text=True, encoding="utf-8") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.strip() == "Saved the training so far":
                    saves.publish()
        if process.returncode:
            raise SystemExit(process.returncode)
    print("Packing the voice...", flush=True)
    files = pack(output, Path("finished"), parts)
    shutil.rmtree(Path(os.environ["CGC_OUTPUTS"], "saves"), ignore_errors=True)  # Not worth sending any more.
    for file in files:
        os.replace(file, Path(os.environ["CGC_OUTPUTS"], file.name))


if __name__ == "__main__":
    main()
