"""Command line front end. All behaviour lives in the shared library and service."""

import argparse
import json
import signal
import sys
import threading
from collections.abc import Iterable, Sequence
from dataclasses import asdict

from .backends import VoiceBackend
from .errors import ApprovalRequired, BackendUnavailable, ConflictError, InvalidInput, NotFound, VoiceError
from .importer import import_folder
from .library import DEFAULT_MOODS, VoiceLibrary
from .service import DEVICES, VoiceService
from .tags import TagError

_EXIT_CODES = {InvalidInput: 2, TagError: 2, ConflictError: 2, NotFound: 3, BackendUnavailable: 4, ApprovalRequired: 5}


def _range(value: str) -> tuple[int, int]:
    first, _, last = value.partition("-")
    if not (first.isdecimal() and last.isdecimal() and 1 <= int(first) <= int(last)):
        raise argparse.ArgumentTypeError("use two numbers, such as 1-200")
    return int(first), int(last)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice.py",
        description="Record, train and speak with family voices. Everything stays on this computer unless you approve a RunPod run.",
        epilog="Exit codes: 0 success, 1 failure, 2 invalid input, 3 not found, 4 no TTS engine, 5 approval required.",
    )
    parser.add_argument("--data-dir", help="data directory (default: FUNNY_VOICE_DATA_ROOT or the project's data/)")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def command(name: str, help: str, speaker: bool = True) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help, description=help)
        if speaker:
            sub.add_argument("--speaker", required=True, help="any name, e.g. Kevin")
        return sub

    add = command("add", "add a labelled recording, creating the speaker if new")
    add.add_argument("--mood", required=True, help=f"{', '.join(DEFAULT_MOODS)}, or your own label")
    add.add_argument("--file", required=True, help="WAV, or any common format if ffmpeg is installed")
    add.add_argument("--text", required=True, help="the exact words spoken")
    add.add_argument("--consent", action="store_true", help="confirm the speaker, and a parent for a minor, agrees")

    bulk = command("import", "link a whole folder of recordings listed in a CSV file", speaker=False)
    bulk.add_argument("--folder", required=True, help="folder holding the audio files and one CSV")
    bulk.add_argument("--csv", help="which CSV to use, if the folder has several or it is elsewhere")
    bulk.add_argument("--speaker", help="used where the CSV gives no speaker")
    bulk.add_argument("--mood", help="used where the CSV gives no mood")
    bulk.add_argument("--consent", action="store_true", help="confirm every speaker, and a parent for a minor, agrees")

    link = command("link", "use the originals in a folder instead of the library's copies of them", speaker=False)
    link.add_argument("--folder", required=True, help="where the originals are; subfolders are included")

    listing = command("list", "show speakers, samples per mood and models", speaker=False)
    listing.add_argument("--speaker", help="show only this speaker, with each recording")
    listing.add_argument("--json", action="store_true", help="machine-readable output including recordings")

    train = command("train", "train a new model version on a speaker's recordings")
    train.add_argument("--device", choices=DEVICES, default="local")
    train.add_argument("--engine", help="speech engine, such as speecht5, qwen3-clone or f5-tuned (default: speecht5)")
    train.add_argument("--budget", type=float, help="maximum US dollars for a runpod run")

    train.add_argument(
        "--range", type=_range, metavar="FROM-TO", help="train on only these recordings, numbered in the order they were added"
    )
    train.add_argument("--steps", type=int, help="training steps; more takes longer (default: chosen for the device)")
    train.add_argument(
        "--approve-cloud", action="store_true", help="agree to upload these recordings to RunPod and spend up to --budget"
    )

    web = command("web", "open the website on this computer", speaker=False)
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    speak = command("speak", "say something new in a trained voice")
    speak.add_argument("--mood", required=True)
    speak.add_argument("--text", required=True)
    speak.add_argument("--output", help="WAV file to write (default: a new file in the data directory)")
    speak.add_argument("--model-version", type=int, help="default: latest")
    speak.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    speak.add_argument("--strict", action="store_true", help="refuse unclosed, mismatched or misspelled tags instead of guessing")
    speak.add_argument("--transition-gap", type=float, help="seconds of silence where mood or pace changes (default: 0.2)")

    command("voices", "show the voices that can speak, as JSON", speaker=False)
    able = command("capabilities", "show the moods, tags and limits of a voice, as JSON")
    able.add_argument("--model-version", type=int, help="default: latest")
    validate = command("validate", "check tagged text without saying it, as JSON; exits with 2 if it is not valid")
    validate.add_argument("--mood", required=True)
    validate.add_argument("--text", required=True)
    validate.add_argument("--model-version", type=int, help="default: latest")
    validate.add_argument("--forgiving", action="store_true", help="accept what speak accepts without --strict")

    export = command("export", "write a labelled dataset into the data directory", speaker=False)
    export.add_argument("--speaker", action="append", help="repeat for several speakers (default: everyone)")

    command("consent", "record that the speaker, and a parent for a minor, agrees")
    rename = command("rename-speaker", "rename a speaker, keeping their recordings")
    rename.add_argument("--to", required=True, help="new name")
    delete = command("delete-recording", "delete one recording", speaker=False)
    delete.add_argument("--id", required=True, help="recording ID shown by list --speaker")
    model = command("delete-model", "delete one trained version of a voice")
    model.add_argument("--version", type=int, required=True, help="version to delete")
    model.add_argument("--yes", action="store_true", help="confirm permanent deletion")
    remove = command("delete-speaker", "delete a speaker and all their recordings, models and speech")
    remove.add_argument("--yes", action="store_true", help="confirm permanent deletion")
    return parser


def main(argv: Sequence[str] | None = None, *, backends: Iterable[VoiceBackend] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # Windows consoles may lack characters used in names.
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        _run(args, VoiceService(VoiceLibrary(args.data_dir), backends))
        return 0
    except VoiceError as error:
        print(f"error: {error}", file=sys.stderr)
        return _EXIT_CODES.get(type(error), 1)
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130


def _run(args: argparse.Namespace, service: VoiceService) -> None:
    library = service.library
    if args.command == "add":
        recording = library.add_recording(args.speaker, args.mood, args.file, args.text, consent=args.consent)
        print(f"Added {recording.mood} recording {recording.id} for {recording.speaker} ({recording.duration:.1f}s).")
        if not library.get_speaker(args.speaker).consent_at:
            print(
                f"note: consent is not recorded for {recording.speaker}. Once the speaker agrees (and a parent,"
                " for a minor), run the consent command.",
                file=sys.stderr,
            )
    elif args.command == "import":
        report = import_folder(
            library, args.folder, args.csv, speaker=args.speaker, mood=args.mood, consent=args.consent
        )
        print(f"Added {len(report.added)} recordings; {report.already_present} were already in the library.")
        for problem in report.problems:
            print(f"  line {problem.row}, {problem.file or '(no file)'}: {problem.reason}", file=sys.stderr)
        if report.problems:
            raise InvalidInput(f"{len(report.problems)} rows were not imported. Fix them and import again.")
    elif args.command == "link":
        report = library.link_recordings(args.folder)
        print(f"Linked {report.linked} recordings; {report.copies_left} are still copies.")
    elif args.command == "list":
        _list(args, library)
    elif args.command == "train":
        chosen = None
        if args.range:
            first, last = args.range
            chosen = [r.id for r in library.list_recordings(args.speaker)[first - 1:last]]
        stopping = _stop_on_ctrl_c()
        model = service.train(
            args.speaker,
            device=args.device,
            budget=args.budget,
            approved=args.approve_cloud,
            steps=args.steps,
            recording_ids=chosen,
            engine=args.engine,
            progress=_show_progress(),
            stopping=stopping,
        )
        if model.details.get("stopped"):
            print(model.details["stopped"], file=sys.stderr)
        print(f"Trained {model.speaker} v{model.version}: {', '.join(model.moods)}.")
    elif args.command == "web":
        try:
            from .web import serve
        except ImportError as error:
            raise BackendUnavailable(f'The website needs: pip install -e ".[web]" ({error})') from error
        serve(library, args.port, not args.no_browser, service.backends)
    elif args.command == "speak":
        output = service.speak(
            args.speaker, args.mood, args.text, args.output, version=args.model_version, overwrite=args.overwrite,
            strict=args.strict, transition_gap=args.transition_gap, progress=_show_progress(),
        )
        print(f"Saved {output}")
    elif args.command == "voices":
        print(json.dumps(service.voices(), indent=2))
    elif args.command == "capabilities":
        print(json.dumps(service.capabilities(library.get_speaker(args.speaker).id, args.model_version), indent=2))
    elif args.command == "validate":
        voice = library.get_speaker(args.speaker).id
        result = service.validate(voice, args.mood, args.text, args.model_version, strict=not args.forgiving)
        print(json.dumps(result, indent=2))
        if not result["valid"]:
            raise InvalidInput("The text cannot be spoken as written.")
    elif args.command == "export":
        dataset = library.export_dataset(args.speaker)
        print(f"Exported {dataset.count} recordings to {dataset.path}")
    elif args.command == "consent":
        print(f"Consent recorded for {library.confirm_consent(args.speaker).name}.")
    elif args.command == "rename-speaker":
        print(f"Renamed to {library.rename_speaker(args.speaker, args.to).name}.")
    elif args.command == "delete-recording":
        library.delete_recording(args.id)
        print("Recording deleted. Models already trained on it are unchanged.")
    elif args.command == "delete-model":
        speaker = library.get_speaker(args.speaker)
        if not args.yes:
            raise InvalidInput(f"This permanently deletes version {args.version} of {speaker.name}'s voice. Add --yes to confirm.")
        library.delete_model(args.speaker, args.version)
        print(f"Deleted version {args.version} of {speaker.name}'s voice.")
    elif args.command == "delete-speaker":
        speaker = library.get_speaker(args.speaker)
        if not args.yes:
            raise InvalidInput(f"This permanently deletes everything for {speaker.name}. Add --yes to confirm.")
        library.delete_speaker(args.speaker)
        print(f"Deleted {speaker.name}.")


def _stop_on_ctrl_c():
    """Ctrl+C once stops training and keeps the voice so far; twice throws it away."""
    pressed = threading.Event()

    def press(*_):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        pressed.set()
        print("Stopping and saving. Press Ctrl+C again to throw this training away.", file=sys.stderr)

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, press)
    return pressed.is_set


def _show_progress():
    shown = [None]

    def show(message: str) -> None:
        if message != shown[0]:  # Engines repeat the last message while they work.
            print(message, file=sys.stderr)
        shown[0] = message

    return show


def _list(args: argparse.Namespace, library: VoiceLibrary) -> None:
    summaries = library.summary()
    if args.speaker:
        wanted = library.get_speaker(args.speaker).id
        summaries = [s for s in summaries if s.speaker.id == wanted]
    if args.json:
        speakers = [
            {
                **asdict(s.speaker),
                "count": s.count,
                "duration": s.duration,
                "moods": {mood: asdict(stats) for mood, stats in s.moods.items()},
                "recordings": [asdict(r) for r in library.list_recordings(s.speaker.name)],
                "models": [asdict(m) for m in library.list_models(s.speaker.name)],
            }
            for s in summaries
        ]
        print(json.dumps({"data_root": str(library.root), "speakers": speakers}, indent=2, default=str))
        return
    if not summaries:
        print("No speakers yet. Use the add command to create one.")
    for s in summaries:
        models = library.list_models(s.speaker.name)
        trained = f"model v{models[-1].version}" if models else "not trained"
        print(f"{s.speaker.name}: {s.count} recordings, {s.duration:.1f}s, {trained}")
        for mood, stats in s.moods.items():
            print(f"  {mood:<12} {stats.count:>4}  {stats.duration:>7.1f}s")
        if args.speaker:
            for r in library.list_recordings(s.speaker.name):
                print(f"  {r.id}  {r.mood}: {r.text}")
