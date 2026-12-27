"""Persistent speakers, recordings, datasets and models.

Metadata lives in SQLite; audio and weights live in directories named by random
ID. Speaker names are display labels and are never used in paths. Every method
opens its own connection, so one instance can be shared between web threads.
"""

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import unicodedata
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .audio import SUFFIXES, normalise_to_wav
from .config import resolve_data_root
from .errors import ConflictError, InvalidInput, NotFound

DEFAULT_MOODS = ("normal", "happy", "sad", "angry", "sarcastic", "excited", "scared", "whispering")

_SCHEMA_VERSION = 2
_SCHEMA = """
CREATE TABLE speakers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    consent_at TEXT
);
CREATE TABLE recordings (
    id TEXT PRIMARY KEY,
    speaker_id TEXT NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    mood TEXT NOT NULL CHECK (mood <> ''),
    text TEXT NOT NULL CHECK (text <> ''),
    original_filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    duration REAL NOT NULL,
    sample_rate INTEGER NOT NULL,
    channels INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    source TEXT,
    UNIQUE (speaker_id, sha256)
);
CREATE TABLE datasets (id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
CREATE TABLE dataset_recordings (
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    PRIMARY KEY (dataset_id, recording_id)
);
CREATE TABLE models (
    id TEXT PRIMARY KEY,
    speaker_id TEXT NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    backend TEXT NOT NULL,
    device TEXT NOT NULL,
    moods TEXT NOT NULL,
    details TEXT NOT NULL,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    UNIQUE (speaker_id, version)
);
"""


@dataclass(frozen=True)
class Speaker:
    id: str
    name: str
    created_at: str
    consent_at: str | None


@dataclass(frozen=True)
class Recording:
    id: str
    speaker_id: str
    speaker: str
    mood: str
    text: str
    original_filename: str
    duration: float
    sample_rate: int
    channels: int
    created_at: str
    source: str | None
    """The original file, if the recording is linked rather than copied into the library."""


@dataclass(frozen=True)
class LinkReport:
    linked: int
    copies_left: int


@dataclass(frozen=True)
class Dataset:
    """A self-contained snapshot: ``metadata.jsonl`` plus an ``audio`` directory."""

    id: str
    path: Path
    count: int


@dataclass(frozen=True)
class Model:
    id: str
    speaker_id: str
    speaker: str
    version: int
    backend: str
    device: str
    moods: tuple[str, ...]
    details: dict = field(hash=False)
    dataset_id: str | None
    created_at: str
    path: Path


@dataclass(frozen=True)
class MoodStats:
    count: int = 0
    duration: float = 0.0


@dataclass(frozen=True)
class SpeakerSummary:
    speaker: Speaker
    count: int
    duration: float
    moods: dict[str, MoodStats]


def clean_text(value: str, label: str, max_length: int | None = None) -> str:
    """Normalise Unicode and whitespace; reject empty or unprintable text."""
    text = " ".join(unicodedata.normalize("NFC", value).split())
    if not text:
        raise InvalidInput(f"{label} must not be empty.")
    if any(unicodedata.category(c) in ("Cc", "Cs") for c in text):
        raise InvalidInput(f"{label} contains control characters.")
    if max_length and len(text) > max_length:
        raise InvalidInput(f"{label} must be at most {max_length} characters.")
    return text


def clean_mood(mood: str) -> str:
    return clean_text(mood, "Mood", 50).lower()


def _clean_name(name: str) -> tuple[str, str]:
    name = clean_text(name, "Speaker name", 100)
    return name, unicodedata.normalize("NFC", name.casefold())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class VoiceLibrary:
    """The single store used by the CLI, website and other Python code."""

    def __init__(self, data_root: str | Path | None = None):
        self.root = resolve_data_root(data_root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Keeps personal data untracked even if the root is inside another repository.
        ignore = self.root / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")
        with self._write() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in _SCHEMA.split(";"):
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            elif version == 1:
                db.execute("ALTER TABLE recordings ADD COLUMN source TEXT")
                db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            elif version != _SCHEMA_VERSION:
                raise InvalidInput(
                    f"The library in {self.root} uses format {version}; this version supports {_SCHEMA_VERSION}."
                )

    # Speakers

    def create_speaker(self, name: str) -> Speaker:
        with self._write() as db:
            if self._find_speaker(db, name):
                raise ConflictError(f'Speaker "{_clean_name(name)[0]}" already exists.')
            return self._insert_speaker(db, name)

    def get_speaker(self, name: str) -> Speaker:
        with self._read() as db:
            return self._require_speaker(db, name)

    def list_speakers(self) -> list[Speaker]:
        with self._read() as db:
            return [_speaker(row) for row in db.execute("SELECT * FROM speakers ORDER BY name_key")]

    def rename_speaker(self, name: str, new_name: str) -> Speaker:
        with self._write() as db:
            speaker = self._require_speaker(db, name)
            other = self._find_speaker(db, new_name)
            if other and other.id != speaker.id:
                raise ConflictError(f'Speaker "{other.name}" already exists.')
            db.execute(
                "UPDATE speakers SET name = ?, name_key = ? WHERE id = ?", (*_clean_name(new_name), speaker.id)
            )
            return self._require_speaker(db, new_name)

    def confirm_consent(self, name: str) -> Speaker:
        """Record that the speaker consents, with parental permission for a minor."""
        with self._write() as db:
            speaker = self._require_speaker(db, name)
            self._set_consent(db, speaker.id)
            return self._require_speaker(db, name)

    def delete_speaker(self, name: str) -> None:
        """Delete a speaker with their recordings, datasets, models and generated speech."""
        with self._write() as db:
            speaker = self._require_speaker(db, name)
            recordings = [r["id"] for r in db.execute("SELECT id FROM recordings WHERE speaker_id = ?", (speaker.id,))]
            models = [r["id"] for r in db.execute("SELECT id FROM models WHERE speaker_id = ?", (speaker.id,))]
            self._delete_datasets_with(db, recordings)
            db.execute("DELETE FROM speakers WHERE id = ?", (speaker.id,))
            # Files go before the commit: if one is locked, the profile stays and can be deleted again.
            for model_id in models:
                self._remove_tree("models", model_id)
            self._remove_tree("recordings", speaker.id)
            self._remove_tree("generated", speaker.id)

    # Recordings

    def add_recording(
        self, speaker: str, mood: str, file: str | Path, text: str, *, consent: bool = False, link: bool = False
    ) -> Recording:
        """Add an audio file, creating the speaker if new.

        The file is copied into the library. With ``link``, only its location is saved, so it must stay there.
        """
        _clean_name(speaker)
        mood = clean_mood(mood)
        text = clean_text(text, "Dialogue text")
        source = Path(file)
        if not source.is_file():
            raise NotFound(f"Audio file not found: {source}")
        original = str(source.resolve()) if link else None
        if link and self._is_ours(source):
            raise InvalidInput("Files inside the library itself cannot be linked.")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()

        recording_id = uuid.uuid4().hex
        target = None
        with self.workspace() as work:
            prepared = work / "audio.wav"
            info = normalise_to_wav(source, prepared)
            try:
                with self._write() as db:
                    profile = self._find_speaker(db, speaker) or self._insert_speaker(db, speaker)
                    if consent:
                        self._set_consent(db, profile.id)
                    duplicate = db.execute(
                        "SELECT id, mood FROM recordings WHERE speaker_id = ? AND (sha256 = ? OR source = ?)",
                        (profile.id, digest, original),
                    ).fetchone()
                    if duplicate:
                        raise ConflictError(
                            f"{profile.name} already has this audio as {duplicate['mood']} recording {duplicate['id']}. "
                            "Delete that recording first to change its labels."
                        )
                    db.execute(
                        "INSERT INTO recordings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            recording_id, profile.id, mood, text, source.name, digest,
                            info.duration, info.sample_rate, info.channels, _now(), original,
                        ),
                    )
                    if not link:
                        target = self._recording_path(profile.id, recording_id)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(prepared, target)
            except BaseException:
                if target:
                    target.unlink(missing_ok=True)
                raise
        return self.get_recording(recording_id)

    def get_recording(self, recording_id: str) -> Recording:
        with self._read() as db:
            return self._require_recording(db, recording_id)

    def list_recordings(self, speaker: str | None = None) -> list[Recording]:
        with self._read() as db:
            where, args = "", ()
            if speaker is not None:
                where, args = "WHERE s.id = ?", (self._require_speaker(db, speaker).id,)
            rows = db.execute(f"{_SELECT_RECORDINGS} {where} ORDER BY r.rowid", args)
            return [_recording(row) for row in rows]

    def audio_path(self, recording: Recording) -> Path:
        """The library's WAV, or the linked original, which may be missing or in another format."""
        return Path(recording.source) if recording.source else self._recording_path(recording.speaker_id, recording.id)

    def link_recordings(self, folder: str | Path) -> LinkReport:
        """Use the identical originals in a folder, and delete the library's copies of them.

        Also finds linked originals again after they were moved. Recordings without an original there stay as they are.
        """
        folder = Path(folder).resolve()
        if not folder.is_dir():
            raise NotFound(f"Folder not found: {folder}")
        with self._read() as db:
            rows = db.execute("SELECT id, speaker_id, sha256, source FROM recordings").fetchall()
        waiting = {row["sha256"] for row in rows if not row["source"] or not Path(row["source"]).is_file()}
        originals: dict[str, Path] = {}
        for path in folder.rglob("*"):
            if len(originals) == len(waiting):
                break
            if path.suffix.lower() in SUFFIXES and path.is_file() and not self._is_ours(path):
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest in waiting:
                    originals.setdefault(digest, path.resolve())
        found = [row for row in rows if row["sha256"] in originals]
        with self._write() as db:
            db.executemany(
                "UPDATE recordings SET source = ? WHERE id = ?", [(str(originals[r["sha256"]]), r["id"]) for r in found]
            )
        for row in found:  # Only now that the links are saved.
            try:
                self._recording_path(row["speaker_id"], row["id"]).unlink(missing_ok=True)
            except OSError:
                pass  # In use. Deleting the recording removes it.
        return LinkReport(len(found), sum(not r["source"] for r in rows if r["sha256"] not in originals))

    def delete_recording(self, recording_id: str) -> None:
        """Delete a recording and any dataset snapshot containing a copy of it.

        Models already trained on it are kept, and so is the original of a linked recording.
        """
        with self._write() as db:
            recording = self._require_recording(db, recording_id)
            self._delete_datasets_with(db, [recording.id])
            db.execute("DELETE FROM recordings WHERE id = ?", (recording.id,))
            self._recording_path(recording.speaker_id, recording.id).unlink(missing_ok=True)

    def list_moods(self) -> list[str]:
        """Built-in moods followed by any custom ones in use."""
        with self._read() as db:
            used = [row["mood"] for row in db.execute("SELECT DISTINCT mood FROM recordings ORDER BY mood")]
        return [*DEFAULT_MOODS, *(mood for mood in used if mood not in DEFAULT_MOODS)]

    def summary(self) -> list[SpeakerSummary]:
        """Sample counts and seconds per speaker and mood, including empty built-in moods."""
        with self._read() as db:
            stats: dict[str, dict[str, MoodStats]] = {}
            for row in db.execute(
                "SELECT speaker_id, mood, COUNT(*) AS n, SUM(duration) AS seconds"
                " FROM recordings GROUP BY speaker_id, mood ORDER BY mood"
            ):
                stats.setdefault(row["speaker_id"], {})[row["mood"]] = MoodStats(row["n"], row["seconds"])
            speakers = [_speaker(row) for row in db.execute("SELECT * FROM speakers ORDER BY name_key")]
        result = []
        for speaker in speakers:
            moods = {mood: MoodStats() for mood in DEFAULT_MOODS} | stats.get(speaker.id, {})
            result.append(
                SpeakerSummary(
                    speaker,
                    sum(m.count for m in moods.values()),
                    sum(m.duration for m in moods.values()),
                    moods,
                )
            )
        return result

    # Datasets

    def training_recordings(self, speakers: Iterable[str] | None = None, only: Iterable[str] | None = None) -> list[Recording]:
        """Return recordings to train on, or explain why there is nothing usable.

        ``only`` keeps just the recordings with these IDs.
        """
        if speakers is None:
            recordings = self.list_recordings()
        else:
            profiles = {self.get_speaker(name).id: name for name in speakers}
            recordings = [r for name in profiles.values() for r in self.list_recordings(name)]
        if not recordings:
            raise InvalidInput("There are no recordings to use. Add some first.")
        if only is not None:
            wanted = set(only)
            recordings = [r for r in recordings if r.id in wanted]
            if not wanted:
                raise InvalidInput("No recordings were chosen.")
            if len(recordings) != len(wanted):
                raise InvalidInput("Some of the chosen recordings no longer exist or belong to someone else. Choose again.")
        for recording in recordings:
            if not self.audio_path(recording).is_file():
                if recording.source:
                    raise InvalidInput(
                        f"This linked file is missing: {recording.source}. Put it back, or if you moved its folder,"
                        " choose the new place under Change to linking on the Record page."
                    )
                raise InvalidInput(
                    f"The audio for recording {recording.id} is missing. Restore it from a backup or delete the recording."
                )
        return recordings

    def export_dataset(self, speakers: Iterable[str] | None = None, only: Iterable[str] | None = None) -> Dataset:
        """Snapshot labelled recordings for the given speakers, or for everyone."""
        recordings = self.training_recordings(speakers, only)
        dataset_id = uuid.uuid4().hex
        with self.workspace() as work:
            folder = work / "dataset"
            (folder / "audio").mkdir(parents=True)
            with (folder / "metadata.jsonl").open("w", encoding="utf-8", newline="\n") as metadata:
                for recording in recordings:
                    audio = f"audio/{recording.id}.wav"
                    info = normalise_to_wav(self.audio_path(recording), folder / audio)  # A linked file may have changed.
                    row = {
                        "audio": audio,
                        "text": recording.text,
                        "speaker_id": recording.speaker_id,
                        "speaker": recording.speaker,
                        "mood": recording.mood,
                        "duration": info.duration,
                        "sample_rate": info.sample_rate,
                    }
                    metadata.write(json.dumps(row, ensure_ascii=False) + "\n")
            with self._install(folder, "datasets", dataset_id) as (db, path):
                db.execute("INSERT INTO datasets VALUES (?, ?)", (dataset_id, _now()))
                db.executemany(
                    "INSERT INTO dataset_recordings VALUES (?, ?)", [(dataset_id, r.id) for r in recordings]
                )
        return Dataset(dataset_id, path, len(recordings))

    def delete_dataset(self, dataset_id: str) -> None:
        with self._write() as db:
            if db.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,)).rowcount:
                self._remove_tree("datasets", dataset_id)

    # Models

    def add_model(
        self,
        speaker: Speaker,
        files: Path,
        *,
        backend: str,
        device: str,
        moods: Iterable[str],
        details: dict | None = None,
    ) -> Model:
        """Move a directory of trained files into the registry as the next version."""
        model_id = uuid.uuid4().hex
        with self._install(files, "models", model_id) as (db, _):
            version = db.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM models WHERE speaker_id = ?", (speaker.id,)
            ).fetchone()[0]
            db.execute(
                "INSERT INTO models VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                (
                    model_id, speaker.id, version, backend, device,
                    json.dumps(list(moods)), json.dumps(details or {}, default=str), _now(),
                ),
            )
        return next(model for model in self.list_models() if model.id == model_id)

    def list_models(self, speaker: str | None = None) -> list[Model]:
        """Models, oldest version first for each speaker."""
        with self._read() as db:
            where, args = "", ()
            if speaker is not None:
                where, args = "WHERE s.id = ?", (self._require_speaker(db, speaker).id,)
            rows = db.execute(
                "SELECT m.*, s.name AS speaker FROM models m JOIN speakers s ON s.id = m.speaker_id"
                f" {where} ORDER BY s.name_key, m.version",
                args,
            ).fetchall()
        return [
            Model(
                **{
                    **dict(row),
                    "moods": tuple(json.loads(row["moods"])),
                    "details": json.loads(row["details"]),
                    "path": self._inside("models", row["id"]),
                }
            )
            for row in rows
        ]

    def delete_model(self, speaker: str, version: int) -> None:
        """Delete one trained version. Recordings, other versions and generated speech stay."""
        with self._write() as db, self.workspace() as work:
            profile = self._require_speaker(db, speaker)
            row = db.execute(
                "SELECT id FROM models WHERE speaker_id = ? AND version = ?", (profile.id, version)
            ).fetchone()
            if not row:
                raise NotFound(f"{profile.name} has no model version {version}.")
            db.execute("DELETE FROM models WHERE id = ?", (row["id"],))
            path = self._inside("models", row["id"])
            if path.exists():
                try:
                    os.replace(path, work / "model")  # All or nothing, unlike deleting file by file.
                except OSError as error:
                    raise ConflictError("This voice is in use. Restart the app, then delete it again.") from error

    # Files and transactions

    @contextmanager
    def workspace(self) -> Iterator[Path]:
        """A temporary directory on the same filesystem as the library."""
        parent = self._inside("tmp")
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as folder:
            yield Path(folder)

    def generated_path(self, speaker: Speaker) -> Path:
        """A new, unused path for generated speech."""
        path = self._inside("generated", speaker.id, f"{uuid.uuid4().hex}.wav")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _inside(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts).resolve()
        if not path.is_relative_to(self.root):
            raise InvalidInput(f"Library path leads outside the data root: {'/'.join(parts)}")
        return path

    def _is_ours(self, path: Path) -> bool:
        return path.resolve().is_relative_to(self.root)

    def _recording_path(self, speaker_id: str, recording_id: str) -> Path:
        return self._inside("recordings", speaker_id, f"{recording_id}.wav")

    def _remove_tree(self, *parts: str) -> None:
        path = self._inside(*parts)
        if path.exists():
            shutil.rmtree(path)

    @contextmanager
    def _install(self, folder: Path, kind: str, item_id: str) -> Iterator[tuple[sqlite3.Connection, Path]]:
        """Publish a finished directory together with its database rows, or neither."""
        target = self._inside(kind, item_id)
        try:
            with self._write() as db:
                yield db, target
                target.parent.mkdir(exist_ok=True)
                os.replace(folder, target)
        except BaseException:
            shutil.rmtree(target, ignore_errors=True)
            raise

    def _delete_datasets_with(self, db: sqlite3.Connection, recording_ids: list[str]) -> None:
        datasets = {
            row["dataset_id"]
            for recording_id in recording_ids
            for row in db.execute(
                "SELECT dataset_id FROM dataset_recordings WHERE recording_id = ?", (recording_id,)
            )
        }
        for dataset_id in datasets:
            db.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            self._remove_tree("datasets", dataset_id)

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.root / "voice_library.sqlite3", timeout=30, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")  # Deleted dialogue must not linger in the file.
            yield db
        finally:
            db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._read() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.execute("COMMIT")
            except sqlite3.IntegrityError as error:
                db.execute("ROLLBACK")
                raise ConflictError("The library changed while this was running. Nothing was saved; try again.") from error
            except BaseException:
                db.execute("ROLLBACK")
                raise

    # Row helpers

    def _find_speaker(self, db: sqlite3.Connection, name: str) -> Speaker | None:
        row = db.execute("SELECT * FROM speakers WHERE name_key = ?", (_clean_name(name)[1],)).fetchone()
        return _speaker(row) if row else None

    def _require_speaker(self, db: sqlite3.Connection, name: str) -> Speaker:
        speaker = self._find_speaker(db, name)
        if not speaker:
            raise NotFound(f'No speaker named "{_clean_name(name)[0]}".')
        return speaker

    def _insert_speaker(self, db: sqlite3.Connection, name: str) -> Speaker:
        display, key = _clean_name(name)
        db.execute("INSERT INTO speakers VALUES (?, ?, ?, ?, NULL)", (uuid.uuid4().hex, display, key, _now()))
        return self._require_speaker(db, name)

    @staticmethod
    def _set_consent(db: sqlite3.Connection, speaker_id: str) -> None:
        db.execute("UPDATE speakers SET consent_at = COALESCE(consent_at, ?) WHERE id = ?", (_now(), speaker_id))

    def _require_recording(self, db: sqlite3.Connection, recording_id: str) -> Recording:
        row = db.execute(f"{_SELECT_RECORDINGS} WHERE r.id = ?", (recording_id,)).fetchone()
        if not row:
            raise NotFound(f"No recording with ID {recording_id}.")
        return _recording(row)


_SELECT_RECORDINGS = (
    "SELECT r.id, r.speaker_id, s.name AS speaker, r.mood, r.text, r.original_filename,"
    " r.duration, r.sample_rate, r.channels, r.created_at, r.source"
    " FROM recordings r JOIN speakers s ON s.id = r.speaker_id"
)


def _speaker(row: sqlite3.Row) -> Speaker:
    return Speaker(row["id"], row["name"], row["created_at"], row["consent_at"])


def _recording(row: sqlite3.Row) -> Recording:
    return Recording(**dict(row))
