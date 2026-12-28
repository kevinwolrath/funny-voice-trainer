"""REQ-09/10/11/14/16/17: speakers, mood labels, imports, persistence, isolation."""

import json
import shutil
import sqlite3
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor

import pytest

from funny_voice_trainer import (
    DEFAULT_MOODS,
    ConflictError,
    InvalidInput,
    NotFound,
    VoiceLibrary,
)


def files_under(root):
    return [p for p in root.rglob("*") if p.is_file()]


@pytest.mark.parametrize(
    "name",
    ["Kevin", "Uncle Bob Smith", "Zoë 李", "O'Brien; DROP TABLE speakers", "CON", "👾"],
)
def test_arbitrary_new_name_creates_persistent_profile(library, data_root, make_wav, name):
    added = library.add_recording(name, "angry", make_wav(), "Clean your bedroom!")

    reopened = VoiceLibrary(data_root)
    assert [s.name for s in reopened.list_speakers()] == [name]
    (loaded,) = reopened.list_recordings(name)
    assert loaded == added
    assert (loaded.speaker, loaded.mood, loaded.text) == (name, "angry", "Clean your bedroom!")
    assert loaded.duration == pytest.approx(0.5)
    with wave.open(str(reopened.audio_path(loaded))) as wav:
        assert wav.getnframes() == 8000


@pytest.mark.parametrize("name", ["../../escape", "..\\..\\escape", "/etc/evil", "C:\\evil", "a/b", ".."])
def test_names_never_become_paths(library, data_root, tmp_path, make_wav, name):
    source = make_wav()
    recording = library.add_recording(name, "normal", source, "Hello")
    path = library.audio_path(recording)
    assert path.is_relative_to(data_root.resolve())
    assert "evil" not in str(path) and "escape" not in str(path)
    assert {p for p in files_under(tmp_path) if not p.is_relative_to(data_root)} == {source}


@pytest.mark.parametrize("name", ["", "   ", "bad\0name", "x" * 101])
def test_invalid_names_are_rejected(library, make_wav, name):
    with pytest.raises(InvalidInput):
        library.add_recording(name, "normal", make_wav(), "Hello")
    assert library.list_speakers() == []


def test_name_lookup_ignores_case_and_extra_spaces(library, make_wav):
    library.add_recording("Uncle Bob", "normal", make_wav("a.wav", 300), "One")
    library.add_recording("  uncle   BOB ", "happy", make_wav("b.wav", 400), "Two")
    assert [s.name for s in library.list_speakers()] == ["Uncle Bob"]
    assert len(library.list_recordings("UNCLE BOB")) == 2


def test_all_moods_round_trip_through_library_and_export(library, data_root, make_wav):
    assert set(DEFAULT_MOODS) == {
        "normal", "happy", "sad", "angry", "sarcastic", "excited", "scared", "whispering",
    }
    moods = [*DEFAULT_MOODS, "grumpy robot"]
    for i, mood in enumerate(moods):
        library.add_recording("Steve", mood, make_wav(f"{i}.wav", 200 + 50 * i), f"Line {i}")

    reopened = VoiceLibrary(data_root)
    assert [r.mood for r in reopened.list_recordings("Steve")] == moods
    assert set(moods) <= set(reopened.list_moods())

    dataset = reopened.export_dataset(["Steve"])
    rows = [
        json.loads(line)
        for line in (dataset.path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(r["speaker"], r["mood"], r["text"]) for r in rows] == [
        ("Steve", mood, f"Line {i}") for i, mood in enumerate(moods)
    ]
    for row in rows:
        with wave.open(str(dataset.path / row["audio"])) as wav:
            assert wav.getnframes() == 8000


@pytest.mark.parametrize("mood", ["", "  ", "bad\0mood"])
def test_missing_mood_is_rejected(library, make_wav, mood):
    with pytest.raises(InvalidInput):
        library.add_recording("Kevin", mood, make_wav(), "Hello")


def test_identical_transcripts_stay_isolated_by_speaker(library, make_wav):
    kevin = library.add_recording("Kevin", "happy", make_wav("k.wav", 200), "Same words")
    steve = library.add_recording("Steve", "sad", make_wav("s.wav", 600), "Same words")
    assert kevin.speaker_id != steve.speaker_id
    assert library.list_recordings("Kevin") == [kevin]
    assert library.list_recordings("Steve") == [steve]
    assert library.audio_path(kevin).read_bytes() != library.audio_path(steve).read_bytes()

    dataset = library.export_dataset(["Kevin"])
    assert "Steve" not in (dataset.path / "metadata.jsonl").read_text(encoding="utf-8")

    library.delete_speaker("Steve")
    assert library.list_recordings() == [kevin]
    assert library.audio_path(kevin).is_file()


def test_rename_keeps_id_and_recordings_and_rejects_collisions(library, make_wav):
    recording = library.add_recording("Dad", "normal", make_wav(), "Hello")
    library.create_speaker("Bob")
    renamed = library.rename_speaker("Dad", "Kevin")
    assert renamed.id == recording.speaker_id
    assert library.list_recordings("Kevin")[0].id == recording.id
    with pytest.raises(NotFound):
        library.get_speaker("Dad")
    with pytest.raises(ConflictError):
        library.rename_speaker("Kevin", "bob")


def test_summary_counts_and_durations(library, make_wav):
    library.add_recording("Kevin", "happy", make_wav("a.wav", 200, 0.5), "A")
    library.add_recording("Kevin", "happy", make_wav("b.wav", 300, 1.0), "B")
    library.add_recording("Kevin", "sad", make_wav("c.wav", 400, 0.25), "C")
    library.create_speaker("Steve")
    kevin, steve = library.summary()
    assert (kevin.speaker.name, kevin.count, kevin.duration) == ("Kevin", 3, pytest.approx(1.75))
    assert (kevin.moods["happy"].count, kevin.moods["happy"].duration) == (2, pytest.approx(1.5))
    assert (kevin.moods["sad"].count, kevin.moods["sad"].duration) == (1, pytest.approx(0.25))
    assert kevin.moods["angry"].count == 0
    assert (steve.speaker.name, steve.count) == ("Steve", 0)


def test_invalid_audio_or_transcript_leaves_no_trace(library, data_root, tmp_path, make_wav):
    fake = tmp_path / "fake.wav"
    fake.write_bytes(b"this is not audio")
    truncated = tmp_path / "truncated.wav"
    truncated.write_bytes(make_wav().read_bytes()[:5000])
    before = set(files_under(data_root))
    for path in (fake, truncated, make_wav("empty.wav", seconds=0), tmp_path / "missing.wav", tmp_path):
        with pytest.raises((InvalidInput, NotFound)):
            library.add_recording("Kevin", "normal", path, "Hello")
    for text in ("", " \n "):
        with pytest.raises(InvalidInput):
            library.add_recording("Kevin", "normal", make_wav(), text)
    assert library.list_speakers() == []
    assert set(files_under(data_root)) == before


def test_import_copies_audio_and_never_overwrites(library, make_wav):
    source = make_wav()
    original = source.read_bytes()
    first = library.add_recording("Kevin", "normal", source, "One")
    make_wav(source.name, hz=900)
    second = library.add_recording("Kevin", "normal", source, "Two")
    assert library.audio_path(first).read_bytes() == original
    assert library.audio_path(second).read_bytes() == source.read_bytes()
    with pytest.raises(ConflictError):
        library.add_recording("Kevin", "sad", source, "Two again")
    source.unlink()
    assert library.audio_path(second).is_file()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("extension", ["mp3", "flac", "ogg", "m4a", "webm"])
def test_compressed_audio_is_converted_to_wav(library, make_wav, tmp_path, extension):
    source = tmp_path / f"clip.{extension}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", make_wav(rate=48000), *(["-c:a", "libopus"] if extension in ("ogg", "webm") else []), source],
        check=True,
    )
    recording = library.add_recording("Kevin", "normal", source, "Hello")
    with wave.open(str(library.audio_path(recording))) as wav:
        assert wav.getsampwidth() == 2
    assert recording.duration == pytest.approx(0.5, abs=0.15)
    assert recording.original_filename == source.name


def test_missing_ffmpeg_gives_actionable_error(library, tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"ID3 whatever")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(InvalidInput, match="ffmpeg"):
        library.add_recording("Kevin", "normal", clip, "Hello")


def test_datasets_are_versioned_snapshots(library, make_wav):
    library.add_recording("Kevin", "normal", make_wav("a.wav", 200), "One")
    first = library.export_dataset(["Kevin"])
    before = (first.path / "metadata.jsonl").read_bytes()
    library.add_recording("Steve", "happy", make_wav("b.wav", 300), "Two")
    second = library.export_dataset()
    assert first.path != second.path
    assert (first.count, second.count) == (1, 2)
    assert (first.path / "metadata.jsonl").read_bytes() == before


def test_export_without_recordings_fails(library):
    with pytest.raises(InvalidInput):
        library.export_dataset()
    library.create_speaker("Kevin")
    with pytest.raises(InvalidInput):
        library.export_dataset(["Kevin"])


def test_deletion_removes_every_copy_of_the_audio(library, data_root, make_wav):
    doomed = library.add_recording("Kevin", "normal", make_wav("a.wav", 200), "One")
    kept = library.add_recording("Steve", "normal", make_wav("b.wav", 300), "Two")
    library.export_dataset()
    steve_only = library.export_dataset(["Steve"])
    library.delete_recording(doomed.id)
    assert library.list_recordings() == [kept]
    assert not [p for p in files_under(data_root) if doomed.id in p.name]
    assert (steve_only.path / "metadata.jsonl").is_file()
    with pytest.raises(NotFound):
        library.delete_recording(doomed.id)


def test_library_can_be_moved(library, data_root, tmp_path, make_wav):
    library.add_recording("Kevin", "normal", make_wav(), "Hello")
    moved = tmp_path / "elsewhere" / "data"
    shutil.copytree(data_root, moved)
    shutil.rmtree(data_root)
    copy = VoiceLibrary(moved)
    (recording,) = copy.list_recordings("Kevin")
    assert copy.audio_path(recording).is_file()


def test_concurrent_adds_share_one_new_profile(library, make_wav):
    files = [make_wav(f"{i}.wav", 200 + 40 * i) for i in range(12)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda f: library.add_recording("Kevin", "happy", f, f.name), files))
    assert [s.name for s in library.list_speakers()] == ["Kevin"]
    assert len(library.list_recordings("Kevin")) == 12


def test_existing_database_with_legacy_speaker_column_still_works(library, make_wav):
    db = sqlite3.connect(library.root / "voice_library.sqlite3")
    db.execute("ALTER TABLE speakers ADD COLUMN consent_at TEXT")
    db.close()
    reopened = VoiceLibrary(library.root)
    added = reopened.add_recording("Kevin", "normal", make_wav(), "Hello")
    assert reopened.get_speaker("Kevin").name == "Kevin"
    assert reopened.list_recordings("Kevin") == [added]
