"""REQ-05 and the revised REQ-18: configurable data root, never tracked by git."""

import os
import subprocess
from pathlib import Path

import pytest

from funny_voice_trainer import InvalidInput, VoiceLibrary, resolve_data_root

REPO = Path(__file__).resolve().parents[1]


def git(*args, cwd=REPO):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def test_default_root_is_repo_data_regardless_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if (REPO / ".env").exists():
        pytest.skip("developer has a local .env override")
    assert resolve_data_root() == REPO / "data"


def test_override_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("FUNNY_VOICE_DATA_ROOT", str(tmp_path / "env"))
    assert resolve_data_root() == (tmp_path / "env").resolve()
    assert resolve_data_root(tmp_path / "explicit") == (tmp_path / "explicit").resolve()


def test_dotenv_override(tmp_path, monkeypatch):
    import funny_voice_trainer.config as config

    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text('# comment\nFUNNY_VOICE_DATA_ROOT="./my voices"\n', encoding="utf-8")
    assert resolve_data_root() == (tmp_path / "my voices").resolve()


@pytest.mark.parametrize(
    "path",
    [
        "data/voice_library.sqlite3",
        "data/recordings/id/clip.wav",
        "data/recordings/id/dialogue.txt",
        "data/datasets/id/metadata.jsonl",
        "data/models/id/model.bin",
        "data/models/id/config.json",
        "data/generated/id/clip.wav",
    ],
)
def test_personal_artifacts_are_gitignored(path):
    assert git("check-ignore", "-q", "--no-index", path).returncode == 0


def test_no_personal_artifacts_are_tracked():
    tracked = git("ls-files").stdout.splitlines()
    assert tracked
    audio_or_weights = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".pt", ".pth", ".ckpt", ".safetensors", ".sqlite3"}
    assert not [p for p in tracked if p.startswith("data/") or Path(p).suffix.lower() in audio_or_weights]


def test_any_data_root_inside_a_git_repo_is_ignored(tmp_path, make_wav):
    repo = tmp_path / "repo"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    library = VoiceLibrary(repo / "family voices")
    library.add_recording("Kevin", "normal", make_wav(), "Private words")
    library.export_dataset()
    assert git("status", "--porcelain", "--untracked-files=all", cwd=repo).stdout == ""


def test_repository_root_is_rejected_as_data_root(tmp_path):
    for root in (REPO, REPO.parent):
        with pytest.raises(InvalidInput):
            VoiceLibrary(root)
    assert not (REPO / "voice_library.sqlite3").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need elevation on Windows")
def test_symlink_cannot_redirect_recordings_outside_root(library, data_root, tmp_path, make_wav):
    outside = tmp_path / "outside"
    outside.mkdir()
    folder = data_root / "recordings"
    if folder.exists():
        folder.rmdir()
    folder.symlink_to(outside, target_is_directory=True)
    with pytest.raises(InvalidInput):
        library.add_recording("Kevin", "normal", make_wav(), "Hello")
    assert list(outside.iterdir()) == []
