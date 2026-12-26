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

_INSTALLED = "import importlib.metadata, sys; sys.exit(importlib.metadata.version(sys.argv[1]) != sys.argv[2])"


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
    with zipfile.ZipFile(Path(os.environ["CGC_OUTPUTS"], "voice.zip"), "w") as result:
        for path in output.rglob("*"):
            if path.is_file():
                result.write(path, path.relative_to(output).as_posix())


if __name__ == "__main__":
    main()
