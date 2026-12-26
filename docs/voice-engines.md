# Voice engine experiment, 26 December 2026

SpeechT5 sounded choppy, so four newer open-source engines were tried on the development computer: Windows 11 with an NVIDIA RTX 4070 (8 GB). Nothing was rented or uploaded. **No winner is chosen here: the owner judges the sound.**

The test voice is "Sam" from the public [EmoV-DB](https://github.com/numediart/EmoV-DB): 500 clips (39 minutes), 100 in each of five moods: normal, angry, amused, sleepy and disgusted. Every engine then said the same three new sentences in each mood.

## Measurements

"Exact lines" counts the 15 lines in which speech recognition (Whisper small) heard every word correctly. It shows whether the words are right, not whether the voice sounds natural or in the right mood. Each line was made once, so small differences mean nothing.

| Engine | Training time | Training memory | Speaking memory | Time per line | Speech per line | Longest line | Exact lines | Size per voice |
|---|---|---|---|---|---|---|---|---|
| SpeechT5 (baseline) | 5 min | not measured | not measured | 3 s | 13.4 s | 26.7 s | 3 of 15 | 629 MB |
| Qwen3-TTS, instant copy | none | none | 2.9 GB | 9 to 18 s | 4.4 s | 6.2 s | 11 of 15 | 2 MB |
| Qwen3-TTS, fine-tuned | 39 min | 8.0 GB | 3.4 GB | 13 s | 5.8 s | 9.8 s | 7 of 15 | 2.5 GB |
| F5-TTS, instant copy | none | none | 2.1 GB | 3 s | 6.0 s | 11.8 s | 13 of 15 | 2 MB |
| F5-TTS, fine-tuned | 10 min | 6.5 GB | 2.1 GB | 3 s | 6.0 s | 11.8 s | 13 of 15 | 1.4 GB |
| Chatterbox, instant copy | none | none | 4.1 GB | 3 s | 3.9 s | 6.4 s | 13 of 15 | 2 MB |
| Fish Speech 1.5, instant copy | none | none | 2.3 GB | 11 s | 7.0 s | 14.3 s | 11 of 15 | 2 MB |
| Fish Speech 1.5, fine-tuned | 10 min | 3.9 GB | 3.8 GB | 35 s | 20.0 s | 47.5 s | 7 of 15 | 1.3 GB |

The first line after choosing a voice takes 20 to 60 seconds longer, while the engine loads. Memory is what the engine reserved; Windows and other programs need some too. Other programs were using the card during the tests, so times are approximate.

## What each engine can do

| Engine | Version | Licence | Mood | Fine-tuning |
|---|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | 12Hz 0.6B Base | Apache 2.0 | From the reference clip. This size has no written mood instructions. | Official scripts, with corrections (below) |
| [F5-TTS](https://github.com/SWivid/F5-TTS) | v1 Base | Code MIT, model non-commercial | From the reference clip | Official command |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) | 0.1.7 | MIT | From the reference clip, with the README's expressive settings for moods other than normal | None published. Retired by its makers in August 2026. Adds an inaudible watermark. |
| [Fish Speech](https://github.com/fishaudio/fish-speech) | 1.5 (code v1.5.1) | Non-commercial | From the reference clip | Official LoRA steps |

Newer Fish models were not practical: S2 Pro needs 24 GB of graphics memory and Drama 3 needs 48 GB.

## Installation

`engines\setup.bat` needs uv and Git. It downloads Python 3.11 and the packages for each engine, and the first use downloads the model.

| Engine | Packages | Model |
|---|---|---|
| Qwen3-TTS | about 5 GB | 2.4 GB |
| F5-TTS | about 7 GB | 1.3 GB |
| Chatterbox | about 5 GB | 3.0 GB |
| Fish Speech | about 5 GB | 1.4 GB |

Engines share identical packages on disk where they can. To remove an engine, delete `.venv` and `vendor` in its folder. Except for Fish Speech, its model is in `.cache\huggingface\hub` in your user folder.

## Problems found

- **SpeechT5** often fails to stop. Lines that should take 3 to 6 seconds ran for up to 27 in every mood except normal, with wrong or repeated words. Two of the three normal lines had wrong words too.
- **Fish Speech, fine-tuned** got worse at slow moods. Five sleepy and disgusted lines ran for 28 to 47 seconds, up to the engine's limit. Its instant copy did not do this.
- **Qwen3-TTS, fine-tuned** misread two sleepy lines. Its official training script has three faults, all reported to its makers but not yet fixed. It stops on the 0.6B model, and it shifts the training targets twice, for the main network and again for the detail network. `engines/qwen3/finetune.py` applies the corrections proposed in the project's issue 371 and pull request 278. On the untouched model this lowered the starting loss from 10.4 to 2.7, which shows that the targets now line up. Training uses nearly all of the 8 GB: close other programs that use the graphics card.
- **Chatterbox** needs `setuptools` older than version 81, or its watermark library fails to load.
- **Fish Speech** needs `pyarrow` older than version 20. Its model is kept in a plain folder, because its download uses links that Windows may refuse.

## How moods work

SpeechT5 learns each mood. The other engines have no trained mood setting: the app joins up to 12 seconds of clips from each mood into a reference, and the engine carries on in that manner. With eight or more clips in a mood, the app skips the fastest and slowest quarter, because engines copy long pauses and laughter. Clips over 12 seconds are not used as references.

## After listening

The owner first chose Chatterbox, then rejected it: no emotion, and too fast. Measurements of the public voice agree about the pace. These are letters spoken per second, from 20 real clips and 3 generated lines per mood:

| | Normal | Angry | Amused | Sleepy | Disgusted |
|---|---|---|---|---|---|
| Real person | 13.1 | 12.0 | 9.2 | 6.9 | 7.8 |
| F5-TTS, instant copy | 13.9 | 14.3 | 8.2 | 5.9 | 6.8 |
| F5-TTS, fine-tuned | 14.2 | 14.3 | 8.2 | 5.9 | 7.0 |
| Qwen3-TTS, instant copy | 14.9 | 14.0 | 10.4 | 11.8 | 12.0 |
| Qwen3-TTS, fine-tuned | 12.7 | 13.3 | 7.1 | 7.4 | 8.4 |
| Fish Speech, instant copy | 13.9 | 14.4 | 6.8 | 5.9 | 4.8 |
| Chatterbox, instant copy | 17.5 | 14.1 | 10.9 | 11.5 | 13.3 |

Tags were then added, so that one line can change mood and pace, draw out words, and pause. With F5-TTS, "sooooo stuuuuupid" took about 40% longer to say than the plain words. Fish Speech, instant copy, ran on for up to 47 seconds after some of the spelled-out sounds.
