# Funny Voice Trainer

Record your voice in different moods, train a computer voice on it, then make it say anything. It runs on your own computer; renting a faster one from RunPod is optional.

## Start

1. Install [Python](https://www.python.org/downloads/) 3.11 or newer. On Windows, tick "Add python.exe to PATH".
2. On GitHub choose **Code > Download ZIP** and unzip it.
3. Double-click `start.bat`. On Linux or Mac run `./start.sh`.

The first start downloads about 3 GB. After that the website opens at http://localhost:8000. The first training run downloads the base speech model, about 700 MB. Everything afterwards works offline.

An NVIDIA graphics card with about 8 GB of memory is recommended. If training says it is using the CPU, update the NVIDIA driver, delete `.venv` and start again.

## Use

- **Record:** type any name, choose a mood, read a line and save it. You can also choose an audio file, or a whole folder.
- **Train:** choose the speaker, the voice engine and where to train. Each run makes a new version and keeps the old ones.
- **Speak:** choose a voice and mood, type anything and press **Make it talk**. **Compare all engines saying this** plays the same line from the newest voice of each engine.

A voice only has the moods it was trained on. Aim for at least three minutes of clear speech per person, in clips of 2 to 15 seconds, with several clips per mood. The model is English only.

### Tags: moods, pauses and drawn-out words

Tags in the text change how it is said. On the Speak page, select some words and press a tag button, or type them. They also work on the command line.

```
<angry>You're <long>so stupid</long>! <slow>Go and clean your room.</slow></angry> <pause 1.5> <sad>Boo hoo.</sad> <hmm>
```

| Tag | What it does |
|---|---|
| `<angry>...</angry>` | Says the words in that mood. Use any mood the voice was trained on. For a mood that is also a tag, such as one named "slow", write `<mood:slow>`. |
| `<slow>...</slow>`, `<fast>...</fast>` | Changes the pace. F5-TTS voices only. Can share a tag with a mood: `<sad slow>`. |
| `<long>so</long>` | Draws words out, by spelling them "sooooo". You can also type the extra letters yourself. |
| `<pause>`, `<pause 2>` | Silence: 0.7 seconds, or the number you give, up to 10. Works at the start and end too. Pauses side by side add up, to at most 10. |
| `<hmm>`, `<haha>`, `<ugh>`, `<sigh>` | Adds that sound, spelled out for the voice to say. |

Words outside tags use the mood chosen on the page. A tag lasts until it is closed; `</>` closes the last one. The app says each part separately and joins them with a gap of 0.2 seconds, so change mood or pace between phrases, not in the middle of one. The exact rules are in [docs/voice-api.md](docs/voice-api.md).

Tags work best with F5-TTS voices. The sounds vary from take to take, so press **Make it talk** again if one comes out wrong; Fish Speech sometimes keeps going long after them.

### Add a whole folder

Put the audio files and one CSV in a folder, then use **Add a whole folder at once** on the Record page, or `python voice.py import --folder "C:\clips"`.

```csv
file,length (s),transcript,delivery,how delivery was judged,how the voice sounds (measured),background left,speaker,speaker match
clip1.wav,2.4,Clean your bedroom!,angry,script,low pitch,none,Kevin,0.95
angry/clip2.mp3,3.1,"Pancakes, hooray!",happy,script,high pitch,effects,Kevin,0.91
```

Only `file`, `transcript`, `delivery` and `speaker` must be filled in; the other columns are optional and are not saved. `delivery` is the mood (`neutral` is imported as `normal`), and `transcript` must be the exact words spoken. Files saved by Excel work, columns can be in any order, and common alternative headings such as filename, name, mood and text are understood. Rows with problems are listed and the rest are added. Fix them and add the folder again: clips already in the library are skipped.

**The files are linked, not copied:** keep them where they are, because playing and training use the originals. The app never changes or deletes them. Clips recorded on the website or chosen one at a time have no such folder, so those are saved in `data`.

Clips copied into the app by an earlier version can be switched over with **Change to linking** on the Record page, or `python voice.py link --folder "C:\clips"`. It deletes the app's copy only where it finds an identical original. Use it again if you move the originals.

## Train on part of a library

Add as many recordings as you like, then choose **A range** or **Pick them** under **Which recordings?** on the Train page. On the command line, use `--range 1-200`. Clips are numbered in the order they were added, which for a folder is the order of the CSV rows; deleting a clip renumbers the ones after it. The page shows which moods your choice includes: a voice can only learn moods it was trained on.

### Stop without losing the work

Press **Stop and keep the voice so far** on the Train page, or Ctrl+C once on the command line. The voice is saved as a new version you can use, with a note of the step it reached. Training also saves itself every few minutes, so a crash keeps everything up to the last save.

- **On this computer** it stops within seconds.
- **On RunPod** it waits for the next save to arrive, which can take a few minutes, then deletes the rented computer. The same happens by itself if the rented computer fails. If training would run past its time limit, it stops early and keeps the voice.

A stopped voice cannot be trained further: the next run starts from the beginning. Closing the website with Ctrl+C also keeps the voice, but closing its window during training does not.

## Voice engines

SpeechT5 is installed with the app. Four newer engines are experimental, and speak only with an NVIDIA card in this computer. Fine-tuning F5-TTS or Qwen3-TTS can also run on RunPod; the others train here. To add them, install [uv](https://docs.astral.sh/uv/) and Git, then run:

```
engines\setup.bat
```

Name one or more to install only those: `engines\setup.bat qwen3 f5 chatterbox fish`. Each has its own folder and does not affect SpeechT5 or your recordings. Restart the website, then choose under **Which voice engine?** on the Train page, or use `--engine qwen3-clone` on the command line.

- **Instant copy** is ready in seconds. It imitates a few seconds of each mood, so good clean clips matter more than many clips.
- **Fine-tuned** also trains on every chosen clip, and needs at least a minute of speech.

Measurements, licences and known problems are in [docs/voice-engines.md](docs/voice-engines.md).

## Train on RunPod

Cloud training goes through [cloud-gpu-controller](https://github.com/kevinwolrath/cloud-gpu-controller), a separate program on this computer. It holds the RunPod keys and controls budgets, deadlines, its watchdog and deleting the rented computer. This app only holds a token for the `funny-voice` project, and never contacts RunPod itself.

**Setup.** Give the controller a deployment with a `funny-voice` project whose budget is US$2, `transfer.max_output_bytes` of at least 700 MB, and `transfer.chunk_bytes` of 8388608. The default of 1 MB makes downloads about six times slower, which can run past the deadline. Create a token, then add it to `.env` as `CGC_TOKEN`, with `CGC_SERVER` if the address differs from `.env.example`:

```
cgc admin token-create --config admin-config.json --name funny-voice-app --project funny-voice
```

The controller refuses real jobs until its owner completes the live approval steps in its own documentation. The watchdog, supervisor and `cgc serve` must be running during a job. The job is always named `funny-voice-train`.

**Start and stop.** If the controller is checked out beside this project, with its deployment in `local/funny-voice` and its watchdog in `local/funny-voice-watchdog`, the Train page has **Start cloud training** and **Stop cloud training** buttons. Start asks the owner to confirm the conditions of the controller's same-computer watchdog exception, records that in `live-approval.json` for 12 hours, starts the three programs and runs the controller's live safety check. If the check fails, they are stopped again. Under that exception a run may cost at most US$1, whatever budget is entered. The programs keep running if the website closes, so the safeguards survive it. Stop refuses while a rented computer may still exist. Use `CLOUD_GPU_CONTROLLER` in `.env` if the checkout is somewhere else.

**Each run.** The app shows what will be uploaded, the computer's price and the worst-case cost, and an adult must approve. The most a run may spend starts at US$2, and you can change it for each run on the Train page or with `--budget`. The controller's own limits always apply as well: raise its project and global budgets too if you want to spend more than they allow. The recordings, their words and their moods are uploaded; speaker names are not. The finished voice is downloaded, and speech is always generated on your own computer.

The controller deletes the rented computer when training finishes, fails or is stopped, and at the deadline even if this app is closed. To check, run `cgc jobs`.

**The controller keeps its own copy** of the uploaded recordings and the finished voice, in `state/artifacts` in its deployment folder. Deleting a speaker in this app does not remove it; delete the job's folder there yourself.

## Privacy

Only record people who agree, with a parent's permission for children. The app reminds you when this has not been noted for a speaker. Generated speech imitates a real person, so never use it to deceive anyone.

Recordings, words, voices and generated speech are stored in `data`, which Git ignores. Linked clips stay in your own folder, so back that up too. Training makes a temporary copy of the clips and deletes it when it ends. **Deleting this folder deletes `data` too, so back it up first.** Avoid `git clean -x`, which also deletes it. To store it elsewhere, set `FUNNY_VOICE_DATA_ROOT` in `.env`.

To delete one trained version of a voice, choose it under **Voice version** on the Speak page and press **Delete this version**, or run `delete-model --speaker NAME --version 2 --yes`. Deleting a recording does not change voices already trained on it. Deleting a speaker removes their recordings, voices and speech. The experimental engines also keep a log of their last run in `engines/<name>/.venv/worker.log`, which can include words you asked them to say; it is replaced on the next start. The website only accepts connections from this computer.

## Command line

```
python voice.py add --speaker "Kevin" --mood angry --file recording.wav --text "Clean your bedroom!" --consent
python voice.py import --folder clips
python voice.py link --folder clips
python voice.py list
python voice.py train --speaker "Kevin" --device local
python voice.py train --speaker "Kevin" --device runpod --budget 2 --approve-cloud
python voice.py speak --speaker "Kevin" --mood sarcastic --text "I pooped my pants!" --output funny.wav
```

After `start.bat` has run, use `.venv\Scripts\python` in place of `python`. `--approve-cloud` agrees to that run's upload and cost. `python voice.py --help` lists every command and the exit codes.

## Develop

The website and CLI are thin layers over one package, which other Python programs can use:

```python
from funny_voice_trainer import VoiceLibrary, VoiceService, import_folder

library = VoiceLibrary()
import_folder(library, "clips")
service = VoiceService(library)
service.train("Kevin", progress=print)
wav_path = service.speak("Kevin", "angry", "Anything at all")
```

Other programs can list voices, see what each can do, check tagged text without speaking it, and ask for speech, through the website, Python or the command line. See [docs/voice-api.md](docs/voice-api.md).

Expected failures are subclasses of `VoiceError` with messages suitable for users.

By default, voices are made by fine-tuning [SpeechT5](https://huggingface.co/microsoft/speecht5_tts). Its voice vector is trained as one part per speaker plus one part per mood, together with the network's weights. RunPod runs the same training code, with 3000 steps by default instead of 1000. F5-TTS and Qwen3-TTS use the same steps in both places. A Qwen3-TTS voice (2.5 GB) comes back in four parts, because the controller limits the size of each file. The experimental engines need conflicting packages, so each runs as a separate process from its folder in `engines`, through `external.py`.

```
python -m pip install -e ".[speech,web,dev]"
python -m pytest
```

The tests run real training on a miniature model with synthetic tones, and never contact RunPod. The cloud tests use the real controller with its offline simulator, and are skipped unless its checkout is beside this one or named in `CLOUD_GPU_CONTROLLER`. The browser test needs Node with Playwright.

Tickets: [requirements](../../issues/1), [library and CLI](../../issues/2), [speech engine](../../issues/3), [website](../../issues/4), [RunPod](../../issues/5).
