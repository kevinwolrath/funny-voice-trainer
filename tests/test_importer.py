"""REQ-17 and owner follow-up: import a folder described by a CSV."""

import json
import sqlite3

import pytest

from funny_voice_trainer import InvalidInput, LinkReport, NotFound, VoiceLibrary, import_folder
from funny_voice_trainer.cli import main


@pytest.fixture
def folder(tmp_path, make_wav):
    root = tmp_path / "clips"
    (root / "angry ones").mkdir(parents=True)
    for i, name in enumerate(["a.wav", "b.wav", "angry ones/c.wav"]):
        make_wav(f"clips/{name}", 200 + 100 * i)
    return root


def write(folder, text, name="details.csv", encoding="utf-8"):
    (folder / name).write_bytes(text.encode(encoding))


GOOD = 'file,speaker,mood,text\na.wav,Kevin,normal,Hello\nb.wav,Uncle Bob,happy,"Pancakes, hooray!"\nangry ones/c.wav,Kevin,angry,Clean your bedroom!\n'


def labels(report):
    return [(r.speaker, r.mood, r.text) for r in report.added]


def test_whole_folder_is_imported_with_its_labels(library, folder):
    write(folder, GOOD)
    report = import_folder(library, folder, consent=True)
    assert labels(report) == [
        ("Kevin", "normal", "Hello"), ("Uncle Bob", "happy", "Pancakes, hooray!"), ("Kevin", "angry", "Clean your bedroom!"),
    ]
    assert report.problems == [] and library.list_recordings() == report.added
    assert library.audio_path(report.added[2]).read_bytes() == (folder / "angry ones/c.wav").read_bytes()
    assert library.get_speaker("Kevin").consent_at


def test_reimport_adds_only_what_is_new(library, folder, make_wav):
    write(folder, GOOD)
    import_folder(library, folder)
    make_wav("clips/d.wav", 900)
    write(folder, GOOD + "d.wav,Kevin,sad,New one\n")
    again = import_folder(library, folder)
    assert (len(again.added), again.already_present) == (1, 3)


@pytest.mark.parametrize(
    "text, encoding",
    [
        ("Filename;Name;Emotion;Transcript\r\na.wav;Zoë;sad;Très bien\r\n", "cp1252"),
        ("File Name\tSpeaker\tMood\tDialogue\na\tZoë\tsad\tTrès bien\n", "utf-8-sig"),
        ("text,mood,speaker,audio_file\nTrès bien,sad,Zoë,.\\A.WAV\n\n", "utf-8"),
    ],
)
def test_common_spreadsheet_variations(library, folder, text, encoding):
    write(folder, text, encoding=encoding)
    assert labels(import_folder(library, folder)) == [("Zoë", "sad", "Très bien")]


INDEX = "file,length (s),transcript,delivery,how delivery was judged,how the voice sounds (measured),background left,speaker,speaker match"


@pytest.mark.parametrize("delimiter", [",", "\t"])
def test_voice_index_format(library, folder, delimiter):
    """Owner's index file: delivery is the mood; the measurements are not needed."""
    row = 'a.wav,2.0,"Pancakes, hooray!",Excited,by ear,"high, fast",none,Kevin,0.93'
    if delimiter == "\t":
        row = "a.wav\t2.0\tPancakes, hooray!\tExcited\tby ear\thigh, fast\tnone\tKevin\t0.93"
    write(folder, INDEX.replace(",", delimiter) + "\n" + row + "\n")
    report = import_folder(library, folder)
    assert report.problems == []
    assert labels(report) == [("Kevin", "excited", "Pancakes, hooray!")]


def test_voice_index_with_blank_delivery_is_reported(library, folder):
    write(folder, INDEX + "\na.wav,2.0,Hello,,,,,Kevin,\nb.wav,,Hi,happy,,,,Kevin,\n")
    report = import_folder(library, folder)
    assert [p.row for p in report.problems] == [2]
    assert labels(report) == [("Kevin", "happy", "Hi")]


def test_neutral_is_imported_as_normal(library, folder):
    write(folder, INDEX + "\na.wav,1.92,Hello,Neutral,script,high pitch,effects,Kevin,0.59\n")
    assert labels(import_folder(library, folder)) == [("Kevin", "normal", "Hello")]


def test_unquoted_comma_is_reported_not_shifted(library, folder):
    write(folder, INDEX + "\na.wav,2.0,Hello, Kevin,sad,script,low,none,Kevin,0.9\nb.wav,2.0,Hi,sad,script,low,none,Kevin,0.9,,\n")
    report = import_folder(library, folder)
    assert [(p.row, p.file) for p in report.problems] == [(2, "a.wav")]
    assert "quotes" in report.problems[0].reason
    assert labels(report) == [("Kevin", "sad", "Hi")]


def test_bad_rows_are_reported_and_good_rows_kept(library, folder, tmp_path, make_wav):
    make_wav("secret.wav", 800)
    (folder / "broken.wav").write_bytes(b"nope")
    write(folder, "file,speaker,mood,text\na.wav,Kevin,normal,Hello\nmissing.wav,Kevin,sad,Hi\n../secret.wav,Kevin,sad,Hi\nb.wav,Kevin,,Hi\nb.wav,Kevin,sad,\nbroken.wav,Kevin,sad,Hi\n")
    report = import_folder(library, folder)
    assert len(report.added) == 1
    assert [p.row for p in report.problems] == [3, 4, 5, 6, 7]
    assert all(p.reason for p in report.problems)


def test_defaults_fill_missing_columns(library, folder):
    write(folder, "file,text\na.wav,Hello\n")
    with pytest.raises(InvalidInput, match="speaker, mood"):
        import_folder(library, folder)
    assert labels(import_folder(library, folder, speaker="Kevin", mood="happy")) == [("Kevin", "happy", "Hello")]


def test_ambiguous_or_missing_csv(library, folder, tmp_path):
    with pytest.raises(InvalidInput, match="one CSV"):
        import_folder(library, folder)
    write(folder, GOOD)
    write(folder, GOOD, "other.csv")
    with pytest.raises(InvalidInput, match="other.csv"):
        import_folder(library, folder)
    assert len(import_folder(library, folder, "other.csv").added) == 3
    with pytest.raises(NotFound):
        import_folder(library, tmp_path / "nowhere")


def test_same_name_in_two_subfolders_needs_a_path(library, folder, make_wav):
    make_wav("clips/angry ones/a.wav", 700)
    write(folder, "file,speaker,mood,text\na.wav,Kevin,sad,Top\nangry ones/a.wav,Kevin,sad,Nested\n")
    assert [r.text for r in import_folder(library, folder).added] == ["Top", "Nested"]


def test_cli_import(data_root, library, folder, capsys):
    write(folder, GOOD)
    command = ["--data-dir", str(data_root), "import", "--folder", str(folder)]
    assert main(command) == 0
    assert "Added 3" in capsys.readouterr().out
    write(folder, GOOD + "gone.wav,Kevin,sad,Hi\n")
    assert main(command) == 2
    assert "line 5, gone.wav" in capsys.readouterr().err


def test_web_import(library, folder):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from funny_voice_trainer.web import create_app

    write(folder, GOOD)
    with TestClient(create_app(library, []), base_url="http://localhost") as client:
        assert client.post("/api/import", json={"folder": "clips"}).status_code == 422
        assert client.post("/api/import", json={"folder": ""}).status_code == 422
        report = client.post("/api/import", json={"folder": f'"{folder}"', "consent": True}).json()
        assert report == {"added": 3, "already_present": 0, "problems": []}
        recording = library.list_recordings("Uncle Bob")[0]
        assert client.get(f"/api/recordings/{recording.id}/audio").content == (folder / "b.wav").read_bytes()
        assert client.post("/api/link", json={"folder": str(folder)}).json() == {"linked": 0, "copies_left": 0}
    assert {s.name for s in library.list_speakers()} == {"Kevin", "Uncle Bob"}


# Linking: owner request 2026-12-27


def copies(library):
    return list((library.root / "recordings").rglob("*.wav"))


def test_importing_links_and_never_touches_the_originals(library, folder):
    write(folder, GOOD)
    before = {p: p.read_bytes() for p in folder.rglob("*.wav")}
    added = import_folder(library, folder).added
    assert copies(library) == [] and library.audio_path(added[0]) == (folder / "a.wav").resolve()
    dataset = library.export_dataset()
    assert len(list((dataset.path / "audio").iterdir())) == 3
    library.delete_recording(added[0].id)
    library.delete_speaker("Uncle Bob")
    library.delete_speaker("Kevin")
    assert {p: p.read_bytes() for p in folder.rglob("*.wav")} == before


def test_an_edited_original_is_used_and_not_added_twice(library, folder, make_wav):
    write(folder, GOOD)
    import_folder(library, folder)
    make_wav("clips/a.wav", 777, seconds=2)
    assert import_folder(library, folder).already_present == 3
    rows = [json.loads(line) for line in (library.export_dataset().path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["duration"] == pytest.approx(2)


def test_a_moved_folder_is_explained_and_can_be_found_again(library, folder, tmp_path):
    write(folder, GOOD)
    import_folder(library, folder)
    folder.rename(tmp_path / "moved")
    with pytest.raises(InvalidInput, match="a.wav.*Change to linking"):
        library.export_dataset()
    assert library.link_recordings(tmp_path / "moved") == LinkReport(3, 0)
    assert library.export_dataset().count == 3


def test_copies_change_to_links_only_where_an_identical_original_exists(library, folder, make_wav):
    kept = library.add_recording("Kevin", "sad", make_wav("mic.wav", 999), "No original")
    for name in ("a.wav", "angry ones/c.wav"):
        library.add_recording("Kevin", "sad", folder / name, name)
    make_wav("clips/a.wav", 555)  # Edited since: not the same any more.
    assert library.link_recordings(folder) == LinkReport(1, 2)
    first, a, c = library.list_recordings("Kevin")
    assert first == kept and a.source is None and c.source == str((folder / "angry ones/c.wav").resolve())
    assert sorted(copies(library)) == sorted([library.audio_path(first), library.audio_path(a)])
    assert library.export_dataset().count == 3


def test_the_librarys_own_files_are_never_taken_for_originals(library, folder):
    recording = library.add_recording("Kevin", "sad", folder / "a.wav", "Hello")
    library.export_dataset()
    assert library.link_recordings(library.root) == LinkReport(0, 1)
    assert library.audio_path(recording).is_file()
    with pytest.raises(InvalidInput, match="inside the library"):
        library.add_recording("Steve", "sad", library.audio_path(recording), "Hello", link=True)
    with pytest.raises(NotFound):
        library.link_recordings(folder / "nowhere")


def test_a_library_from_before_linking_still_opens(library, folder):
    recording = library.add_recording("Kevin", "sad", folder / "a.wav", "Hello")
    db = sqlite3.connect(library.root / "voice_library.sqlite3")
    db.execute("ALTER TABLE recordings DROP COLUMN source")
    db.execute("PRAGMA user_version = 1")
    db.close()
    reopened = VoiceLibrary(library.root)
    assert reopened.list_recordings() == [recording]
    assert reopened.link_recordings(folder) == LinkReport(1, 0)


def test_cli_link(data_root, library, folder, capsys):
    library.add_recording("Kevin", "sad", folder / "a.wav", "Hello")
    assert main(["--data-dir", str(data_root), "link", "--folder", str(folder)]) == 0
    assert "Linked 1 recordings; 0 are still copies" in capsys.readouterr().out


def test_a_linked_file_in_another_format_plays_and_trains(library, tmp_path, make_wav):
    soundfile = pytest.importorskip("soundfile")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from funny_voice_trainer.web import create_app

    audio, rate = soundfile.read(make_wav())
    soundfile.write(tmp_path / "clip.flac", audio, rate)
    recording = library.add_recording("Kevin", "sad", tmp_path / "clip.flac", "Hello", link=True)
    with TestClient(create_app(library, []), base_url="http://localhost") as client:
        assert client.get(f"/api/recordings/{recording.id}/audio").content.startswith(b"RIFF")
    (wav,) = (library.export_dataset().path / "audio").iterdir()
    assert wav.read_bytes().startswith(b"RIFF")
