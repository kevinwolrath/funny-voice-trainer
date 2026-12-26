"""REQ-15/16/17: frozen CLI contract, exit codes and shared persistence."""

import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from funny_voice_trainer import VoiceLibrary
from funny_voice_trainer.cli import build_parser, main

from test_service import RecordingBackend

VOICE = Path(__file__).resolve().parents[1] / "voice.py"


def test_frozen_command_line_contract():
    parse = build_parser().parse_args
    a = parse(["add", "--speaker", "Kevin", "--mood", "angry", "--file", "recording.wav", "--text", "Clean your bedroom!"])
    assert (a.command, a.speaker, a.mood, a.file, a.text) == ("add", "Kevin", "angry", "recording.wav", "Clean your bedroom!")
    a = parse(["train", "--speaker", "Kevin", "--device", "local"])
    assert (a.command, a.speaker, a.device) == ("train", "Kevin", "local")
    a = parse(["train", "--speaker", "Kevin", "--device", "runpod", "--budget", "2"])
    assert (a.device, a.budget) == ("runpod", 2.0)
    a = parse(["speak", "--speaker", "Kevin", "--mood", "sarcastic", "--text", "I pooped my pants!", "--output", "funny.wav"])
    assert (a.command, a.speaker, a.mood, a.text, a.output) == ("speak", "Kevin", "sarcastic", "I pooped my pants!", "funny.wav")
    assert parse(["list"]).command == "list"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["add", "--speaker", "Kevin", "--mood", "angry", "--file", "x.wav"],
        ["add", "--speaker", "Kevin", "--file", "x.wav", "--text", "Hi"],
        ["train"],
        ["train", "--speaker", "Kevin", "--device", "abacus"],
        ["speak", "--speaker", "Kevin", "--mood", "sad"],
    ],
)
def test_usage_errors_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.fixture
def run(data_root):
    return lambda *args, **kw: main(["--data-dir", str(data_root), *map(str, args)], **kw)


def test_help_and_real_process_persistence(tmp_path, data_root, make_wav):
    """Separate processes, from another directory, without installing the package."""

    def voice(*args):
        return subprocess.run(
            [sys.executable, str(VOICE), "--data-dir", str(data_root), *map(str, args)],
            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        )

    shown = voice("--help")
    assert shown.returncode == 0 and "speak" in shown.stdout
    added = voice("add", "--speaker", "Uncle Bob", "--mood", "angry", "--file", make_wav(), "--text", "Clean your bedroom!")
    assert added.returncode == 0, added.stderr
    listed = voice("list")
    assert listed.returncode == 0
    assert "Uncle Bob" in listed.stdout and "angry" in listed.stdout


def test_cli_and_python_share_one_library(run, data_root, library, make_wav, capsys):
    assert run("add", "--speaker", "Kevin", "--mood", "angry", "--file", make_wav("a.wav", 200), "--text", "One") == 0
    assert library.list_recordings("Kevin")[0].text == "One"
    library.add_recording("Kevin", "sad", make_wav("b.wav", 300), "Two")
    capsys.readouterr()
    assert run("list", "--json") == 0
    (kevin,) = json.loads(capsys.readouterr().out)["speakers"]
    assert kevin["name"] == "Kevin"
    assert (kevin["moods"]["angry"]["count"], kevin["moods"]["sad"]["count"]) == (1, 1)
    assert [r["text"] for r in kevin["recordings"]] == ["One", "Two"]


def test_exit_codes_distinguish_failures(run, make_wav, tmp_path, capsys):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"nope")
    assert run("add", "--speaker", "Kevin", "--mood", "sad", "--file", bad, "--text", "Hi") == 2
    assert run("train", "--speaker", "Nobody") == 3
    assert run("add", "--speaker", "Kevin", "--mood", "sad", "--file", make_wav(), "--text", "Hi") == 0
    assert run("train", "--speaker", "Kevin", "--device", "local", backends=[]) == 4
    assert run("train", "--speaker", "Kevin", "--device", "runpod", "--budget", "0") == 2
    assert run("train", "--speaker", "Kevin", "--device", "runpod", "--budget", "2") == 5
    broken = RecordingBackend()
    broken.fail = True
    assert run("train", "--speaker", "Kevin", backends=[broken]) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err and "error:" in err


def test_train_and_speak_reach_the_shared_backend(run, library, make_wav, tmp_path):
    backend = RecordingBackend()
    output = tmp_path / "funny.wav"
    run("add", "--speaker", "Kevin", "--mood", "sarcastic", "--file", make_wav(), "--text", "Hi")
    assert run("train", "--speaker", "Kevin", "--device", "local", backends=[backend]) == 0
    assert run("speak", "--speaker", "Kevin", "--mood", "sarcastic", "--text", "I pooped my pants!", "--output", output, backends=[backend]) == 0
    assert backend.requests[0].text == "I pooped my pants!"
    with wave.open(str(output)) as wav:
        assert wav.getnframes() > 0
    assert run("delete-model", "--speaker", "Kevin", "--version", 1) == 2
    assert len(library.list_models("Kevin")) == 1
    assert run("delete-model", "--speaker", "Kevin", "--version", 1, "--yes") == 0
    assert library.list_models("Kevin") == []


def test_manage_library_from_cli(run, library, make_wav, capsys):
    run("add", "--speaker", "Dad", "--mood", "sad", "--file", make_wav(), "--text", "Hi")
    assert run("rename-speaker", "--speaker", "Dad", "--to", "Kevin") == 0
    assert run("export", "--speaker", "Kevin") == 0
    (recording,) = library.list_recordings("Kevin")
    assert run("delete-recording", "--id", recording.id) == 0
    assert run("delete-speaker", "--speaker", "Kevin") == 2
    assert library.get_speaker("Kevin")
    assert run("delete-speaker", "--speaker", "Kevin", "--yes") == 0
    assert library.list_speakers() == []


def test_consent_is_recorded(run, library, make_wav, capsys):
    run("add", "--speaker", "Kevin", "--mood", "sad", "--file", make_wav("a.wav", 200), "--text", "Hi")
    assert "consent" in capsys.readouterr().err
    assert library.get_speaker("Kevin").consent_at is None
    run("add", "--speaker", "Kevin", "--mood", "sad", "--file", make_wav("b.wav", 300), "--text", "Yo", "--consent")
    assert library.get_speaker("Kevin").consent_at


def test_train_on_a_range(run, make_wav, capsys):
    for i, mood in enumerate(["sad", "angry", "excited"]):
        assert run("add", "--speaker", "Kevin", "--mood", mood, "--file", make_wav(f"{i}.wav", 300 + i), "--text", "Hi") == 0
    assert run("train", "--speaker", "Kevin", "--range", "2-3", backends=[RecordingBackend()]) == 0
    assert "Trained Kevin v1: angry, excited." in capsys.readouterr().out
    assert run("train", "--speaker", "Kevin", "--range", "8-9", backends=[RecordingBackend()]) == 2
