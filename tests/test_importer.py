"""REQ-17 and owner follow-up: import a folder described by a CSV."""

import json

import pytest

from funny_voice_trainer import InvalidInput, NotFound, import_folder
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
    paths = [p.relative_to(folder).as_posix() for p in sorted(folder.rglob("*")) if p.is_file()]

    def send(names):
        files = [("files", ("x", (folder / p).read_bytes())) for p in paths]
        return client.post("/api/import", data={"paths": json.dumps(names), "consent": "true"}, files=files)

    with TestClient(create_app(library, []), base_url="http://localhost") as client:
        assert send(["../../evil.wav", *paths[1:]]).status_code == 422
        assert library.list_speakers() == []
        assert send(paths).json() == {"added": 3, "already_present": 0, "problems": []}
    assert {s.name for s in library.list_speakers()} == {"Kevin", "Uncle Bob"}
