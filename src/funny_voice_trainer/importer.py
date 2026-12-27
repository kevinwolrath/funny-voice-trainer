"""Import a folder of audio described by a CSV file."""

import csv
import io
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from .errors import ConflictError, InvalidInput, NotFound, VoiceError
from .library import Recording, VoiceLibrary

# Accepted column headings, compared without case, spaces, dashes or underscores.
COLUMNS = {
    "file": {"file", "filename", "filepath", "path", "audio", "audiofile", "wav", "clip", "recording"},
    "speaker": {"speaker", "speakername", "name", "who", "voice", "person"},
    "mood": {"mood", "delivery", "emotion", "style", "tone", "feeling"},
    "text": {"text", "transcript", "transcription", "dialogue", "dialog", "words", "sentence", "line"},
}

# Other words for a built-in mood, so the same delivery is not trained as two moods.
MOOD_SYNONYMS = {"neutral": "normal"}


@dataclass(frozen=True)
class RowProblem:
    row: int
    """Line number in the CSV, counting the heading as 1."""
    file: str
    reason: str


@dataclass(frozen=True)
class ImportReport:
    added: list[Recording]
    already_present: int
    problems: list[RowProblem]


def import_folder(
    library: VoiceLibrary,
    folder: str | Path,
    csv_file: str | Path | None = None,
    *,
    speaker: str | None = None,
    mood: str | None = None,
    consent: bool = False,
) -> ImportReport:
    """Add every recording listed in the CSV, as links: the audio files stay where they are.

    ``speaker`` and ``mood`` fill in for a missing column or blank cell. Bad rows
    are reported without stopping the rest, and files already imported are
    counted but not added again, so a corrected folder can simply be re-imported.
    """
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise NotFound(f"Folder not found: {folder}")
    rows = _read_rows(_find_csv(folder, csv_file), speaker, mood)
    files = _index(folder)

    added, problems, already_present = [], [], 0
    for number, row in rows:
        try:
            if not row["file"]:
                raise InvalidInput("The file name is blank.")
            if row["shifted"]:
                raise InvalidInput("This line has more columns than the headings. Put quotes around text containing commas.")
            path = _locate(row["file"], folder, files)
            mood_label = MOOD_SYNONYMS.get(row["mood"].lower(), row["mood"])
            added.append(library.add_recording(row["speaker"], mood_label, path, row["text"], consent=consent, link=True))
        except ConflictError:
            already_present += 1
        except VoiceError as error:
            problems.append(RowProblem(number, row["file"], str(error)))
    return ImportReport(added, already_present, problems)


def _find_csv(folder: Path, csv_file: str | Path | None) -> Path:
    if csv_file is not None:
        path = Path(csv_file)
        path = path if path.is_file() else folder / path
        if not path.is_file():
            raise NotFound(f"CSV file not found: {csv_file}")
        return path
    found = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    if len(found) != 1:
        names = ", ".join(p.name for p in found)
        raise InvalidInput(f"The folder must contain one CSV file; found {names or 'none'}.")
    return found[0]


def _read_rows(path: Path, speaker: str | None, mood: str | None) -> list[tuple[int, dict]]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")  # Excel's plain "CSV" format on Windows.
    heading = text.lstrip().partition("\n")[0]
    delimiter = max(",;\t|", key=heading.count)
    reader = csv.reader(io.StringIO(text.lstrip(), newline=""), delimiter=delimiter)
    try:
        headings = ["".join(c for c in cell.lower() if c.isalnum()) for cell in next(reader, [])]
        positions = {
            field: next((i for i, name in enumerate(headings) if name in names), None)
            for field, names in COLUMNS.items()
        }
        defaults = {"speaker": speaker, "mood": mood}
        missing = [field for field, at in positions.items() if at is None and not defaults.get(field)]
        if missing:
            raise InvalidInput(
                f"{path.name} needs a heading row with file, transcript, delivery (or mood) and speaker. Missing: {', '.join(missing)}."
            )
        rows = []
        for cells in reader:
            if not any(cell.strip() for cell in cells):
                continue
            row = {
                field: (cells[at].strip() if at is not None and at < len(cells) else "") or defaults.get(field) or ""
                for field, at in positions.items()
            }
            # Usually an unquoted comma in the transcript, which would shift every later label.
            row["shifted"] = any(cell.strip() for cell in cells[len(headings):])
            rows.append((reader.line_num, row))
    except csv.Error as error:
        raise InvalidInput(f"{path.name} could not be read as CSV: {error}") from error
    if not rows:
        raise InvalidInput(f"{path.name} lists no recordings.")
    return rows


def _index(folder: Path) -> dict[str, list[Path]]:
    """Files by relative path, name, and name without extension, all lower case."""
    index: dict[str, list[Path]] = {}
    for path in sorted(folder.rglob("*")):
        # Resolving stops a link in the folder from pulling in files from elsewhere.
        if path.is_file() and path.suffix.lower() != ".csv" and path.resolve().is_relative_to(folder):
            relative = path.relative_to(folder)
            for key in {relative.as_posix(), relative.with_suffix("").as_posix(), path.name, path.stem}:
                index.setdefault(key.lower(), []).append(path)
    return index


def _locate(name: str, folder: Path, files: dict[str, list[Path]]) -> Path:
    relative = PurePosixPath(PureWindowsPath(name).as_posix())
    exact = folder / relative
    candidates = files.get(str(relative).lower()) or files.get(relative.name.lower()) or []
    if exact in candidates:
        return exact
    if not candidates:
        raise NotFound("This file is not in the folder.")
    if len(candidates) > 1:
        raise InvalidInput("Several files match this name. Write the path inside the folder, with its extension.")
    return candidates[0]
