"""The training job as it runs on the rented computer.

cloud-gpu-controller uploads this file with bundle.zip, runs it, and collects
voice.zip. It uses only the standard library until the speech tools are installed.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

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


def use_python_with_torch() -> None:
    """The image may have several Pythons, and only one has PyTorch."""
    if importlib.util.find_spec("torch"):
        return
    for name in ("python3", "python", "/usr/local/bin/python3", "/usr/local/bin/python", "/opt/conda/bin/python"):
        python = shutil.which(name)
        if python and subprocess.run([python, "-c", "import torch"], capture_output=True).returncode == 0:
            os.execv(python, [python, *sys.argv])
    raise SystemExit("PyTorch was not found in the container image.")


def tune_engine(folder: Path, options: dict, output: Path, environment: dict) -> None:
    """Run an experimental engine's worker, as external.py does on the user's computer."""
    request = {**options["request"], "work": str(Path("work").resolve()), "model": str(output.resolve())}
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
            elif "error" in reply:
                raise SystemExit(f"The engine reported: {reply['error']}")
            elif "done" in reply:
                done = reply["done"]
    if process.wait() or done is None:
        raise SystemExit("The engine stopped unexpectedly.")
    (output / "done.json").write_text(json.dumps(done), encoding="utf-8")


def main() -> None:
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
    if "engine" in options:
        tune_engine(folder, options, output, environment)
    else:
        trained = subprocess.run(
            [sys.executable, "-m", "funny_voice_trainer.speecht5", str(folder / "dataset"), str(output),
             "--steps", str(options["steps"])],
            env=environment,
        )
        if trained.returncode:
            raise SystemExit(trained.returncode)
    print("Packing the voice...", flush=True)
    outputs = [Path(os.environ["CGC_OUTPUTS"], name) for name in part_names(options.get("parts", 1))]
    archive = outputs[0] if len(outputs) == 1 else Path("voice.zip")
    with zipfile.ZipFile(archive, "w") as result:
        for path in output.rglob("*"):
            if path.is_file() and path.suffix in RESULT_SUFFIXES:
                result.write(path, path.relative_to(output).as_posix())
    if len(outputs) > 1:
        split(archive, outputs)


if __name__ == "__main__":
    main()
