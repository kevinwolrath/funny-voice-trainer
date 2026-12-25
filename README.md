# Funny Voice Trainer

Local-first family voice training and speech generation with arbitrary speaker names and mood-labelled recordings. A shared Python backend will serve a CLI and simple Record / Train / Speak website.

## Development

Python 3.11 is the initial development target; adjust if the selected TTS stack requires it.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Run the tests with `python -m pytest`. Installing [ffmpeg](https://ffmpeg.org/) is optional; it allows importing MP3, M4A, FLAC, OGG and WebM as well as PCM WAV.

## Command line

Speaker names are free text; a new name creates a new profile. Moods are normal, happy, sad, angry, sarcastic, excited, scared, whispering, or any label you choose.

```powershell
python voice.py add --speaker "Kevin" --mood angry --file recording.wav --text "Clean your bedroom!" --consent
python voice.py list
python voice.py list --speaker "Kevin"
python voice.py train --speaker "Kevin" --device local
python voice.py speak --speaker "Kevin" --mood sarcastic --text "I pooped my pants!" --output funny.wav
```

To train with new files, `add` each one and then `train`: training always uses everything saved for that speaker and creates a new model version, keeping earlier ones. `python voice.py --help` lists the commands for exporting, renaming, deleting and recording consent, and the exit codes.

**Not working yet:** no speech engine is installed until [#3](../../issues/3). `train` checks the request and exits with code 4; `speak` exits with code 3 because no model can exist yet. `train --device runpod` checks the budget and always stops with code 5; it cannot upload or spend anything until [#5](../../issues/5).

## Python

The CLI is a thin layer over a package with no third-party dependencies, for use by the website and other applications:

```python
from funny_voice_trainer import VoiceLibrary, VoiceService

library = VoiceLibrary()  # or VoiceLibrary("D:/voices")
library.add_recording("Kevin", "angry", "recording.wav", "Clean your bedroom!")
service = VoiceService(library)
model = service.train("Kevin", progress=print)
wav_path = service.speak("Kevin", "angry", "Anything at all")
```

Expected failures are subclasses of `VoiceError` with messages suitable for users. A speech engine implements `VoiceBackend` and is returned by `default_backends()` in `backends.py`.

## Implementation order

- [Master specification #1](../../issues/1)
- [Python library and CLI #2](../../issues/2)
- [Local TTS and fine-tuning #3](../../issues/3)
- [Website #4](../../issues/4)
- [RunPod integration #5](../../issues/5)

## Data

Recordings, transcripts, datasets, models and generated speech are stored in `data/`, which Git ignores entirely. To store them elsewhere, set `FUNNY_VOICE_DATA_ROOT` in the environment or `.env`, or pass `--data-dir` before the command.

**Deleting the checkout deletes `data/` too, so back it up first.** Avoid `git clean -x`, which also deletes it. The directory can be copied or moved as a whole.

Deleting a recording also deletes dataset snapshots containing it, but not models already trained on it. Deleting a speaker removes their recordings, datasets, models and speech stored in `data/`; files written elsewhere with `--output` remain. Only use recordings with speaker consent and parental permission for minors. Do not commit personal audio or model weights.

Local development and smoke tests precede optional RunPod training (US$2 experiment cap, explicit approval before spending or personal-data upload). No TTS technology is selected yet.

The voice library and CLI are implemented; speech training and generation, the website and RunPod support are not.
