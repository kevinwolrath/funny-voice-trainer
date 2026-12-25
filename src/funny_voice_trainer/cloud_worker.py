"""Runs on the rented computer: receives a bundle, trains, and serves the result.

Sent as source text when the pod is created, so it uses only the standard
library. It exits at its deadline, and the pod is configured to delete itself on
exit, so a lost connection cannot leave it running.
"""

import hashlib
import hmac
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

TOKEN = os.environ.pop("WORKER_TOKEN")
DEADLINE = time.monotonic() + float(os.environ["WORKER_SECONDS"])
WORK = Path(tempfile.mkdtemp())
BUNDLE, RESULT = WORK / "bundle.zip", WORK / "result.zip"
LOCK = threading.Lock()
STATE = {"state": "waiting", "lines": [], "size": 0, "sha256": ""}


def log(line):
    with LOCK:
        STATE["lines"].append(line)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def run(command, environment):
    process = subprocess.Popen(
        command, env=environment, text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    errors = []
    reader = threading.Thread(target=lambda: errors.extend(process.stderr))
    reader.start()
    for line in process.stdout:
        log(line.rstrip())
    reader.join()
    if process.wait():
        raise RuntimeError("".join(errors)[-1500:].strip() or f"exit code {process.returncode}")


def installed(requirement):
    name, _, version = requirement.partition("==")
    try:
        return importlib.metadata.version(name) == version
    except importlib.metadata.PackageNotFoundError:
        return False


def train():
    try:
        folder = WORK / "bundle"
        with zipfile.ZipFile(BUNDLE) as bundle:
            bundle.extractall(folder)
        options = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        environment = {
            **os.environ,
            "PYTHONPATH": str(folder / "src"),
            "PYTHONIOENCODING": "utf-8",
            "PIP_BREAK_SYSTEM_PACKAGES": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",  # The image turns on a downloader it does not include.
        }
        missing = [r for r in options["requirements"] if not installed(r)]
        if missing:
            log("Installing the speech tools...")
            run([sys.executable, "-m", "pip", "install", "--quiet", *missing], environment)
        output = WORK / "output"
        output.mkdir()
        run(
            [sys.executable, "-m", "funny_voice_trainer.speecht5", str(folder / "dataset"), str(output),
             "--steps", str(options["steps"])],
            environment,
        )
        with zipfile.ZipFile(RESULT, "w") as result:
            for path in output.rglob("*"):
                if path.is_file():
                    result.write(path, path.relative_to(output).as_posix())
        update = {"state": "done", "size": RESULT.stat().st_size, "sha256": sha256(RESULT)}
    except Exception as error:
        update = {"state": "failed", "error": str(error)}
    with LOCK:
        STATE.update(update)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not hmac.compare_digest(self.headers.get("X-Worker-Token", ""), TOKEN):
            return self.reply(403, {})
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        action = (self.command, url.path)
        if action == ("GET", "/status"):
            with LOCK:
                start = int(query.get("from", 0))
                return self.reply(200, {**STATE, "lines": STATE["lines"][start:]})
        if action == ("PUT", "/upload"):
            with LOCK:
                size = BUNDLE.stat().st_size if BUNDLE.exists() else 0
                if STATE["state"] == "waiting" and size == int(query["offset"]):
                    with BUNDLE.open("ab") as stream:
                        stream.write(body)
                    size += len(body)
            return self.reply(200, {"size": size})
        if action == ("POST", "/start"):
            with LOCK:
                if STATE["state"] == "waiting":
                    if sha256(BUNDLE) != query["sha256"]:
                        return self.reply(409, {"error": "The upload was damaged."})
                    STATE["state"] = "running"
                    threading.Thread(target=train, daemon=True).start()
            return self.reply(200, {})
        if action == ("GET", "/result") and STATE["state"] == "done":
            with RESULT.open("rb") as stream:
                stream.seek(int(query["offset"]))
                return self.reply(200, stream.read(int(query["length"])), "application/octet-stream")
        return self.reply(404, {})

    do_GET = do_PUT = do_POST = handle_request


server = ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("WORKER_PORT", 8000))), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
while time.monotonic() < DEADLINE:
    time.sleep(1)
os._exit(0)
