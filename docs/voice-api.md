# Voice API

For programs that want to use trained voices: find out what a voice can do, check tagged text, and make speech. It works through the local website, Python or the command line, and gives the same answers in all three.

Everything stays on this computer. The website only answers programs running on it. These answers never include recordings, their words, file locations or other details of a voice's training.

API version **1.1**, tag grammar version **1.0**. The JSON schema is [voice-api.schema.json](voice-api.schema.json), also served at `/api/voices/schema`. New fields or a new meaning for existing tags change these versions.

## Website

Start it with `python voice.py web --no-browser`. It uses port 8000, or the next free port if that one is in use, and prints the address. Add `--port 8000` to stop with an error instead.

| Request | What it does |
|---|---|
| `GET /api/voices` | Lists voices with at least one trained version |
| `GET /api/voices/{id}/capabilities?version=2` | What that version can do. Without `version`, the newest |
| `POST /api/voices/{id}/validate` | Checks text without speaking. Loads no model and keeps nothing |
| `POST /api/voices/{id}/speech` | Makes the speech, and answers when it is ready |

`GET /api/voices`:

```json
{"schema_version": "1.1", "voices": [{"id": "0123456789abcdef0123456789abcdef", "name": "Test Robot", "versions": [1, 2]}]}
```

`GET /api/voices/0123456789abcdef0123456789abcdef/capabilities`:

```json
{
  "schema_version": "1.1",
  "grammar_version": "1.0",
  "voice_id": "0123456789abcdef0123456789abcdef",
  "version": 2,
  "engine": {"id": "qwen3-tuned", "title": "Qwen3-TTS 0.6B, fine-tuned", "installed": true},
  "moods": [{"label": "calm", "tag": "calm"}, {"label": "slow", "tag": "mood:slow"}],
  "pace": {"supported": false, "tags": {}},
  "sounds": ["hmm", "haha", "ugh", "sigh"],
  "elongation": ["long"],
  "pause": {"tag": "pause", "default_seconds": 0.7, "max_seconds": 10, "transition_gap_seconds": 0.2}
}
```

Write a mood's `tag`, not its `label`, between `<` and `>`. Send the `label` as `mood`.

`POST .../validate` and `POST .../speech` take the same body. Only `mood` and `text` are required.

```json
{"mood": "calm", "text": "Hello. <mood:slow>Is anyone there?</> <pause 1.5>", "version": 2, "strict": true, "transition_gap": 0.2}
```

A valid result lists the parts as they will be spoken:

```json
{
  "schema_version": "1.1", "grammar_version": "1.0", "voice_id": "0123456789abcdef0123456789abcdef", "version": 2,
  "strict": true, "valid": true, "problems": [],
  "segments": [
    {"text": "Hello.", "mood": "calm", "speed": 1.0, "silence_before": 0.0, "silence_after": 0.0, "explicit_pause": false},
    {"text": "Is anyone there?", "mood": "slow", "speed": 1.0, "silence_before": 0.2, "silence_after": 1.5, "explicit_pause": false}
  ]
}
```

Invalid text is still a normal answer (status 200), with every problem found. For `Hello. <calm>Oh`:

```json
{
  "schema_version": "1.1", "grammar_version": "1.0", "voice_id": "0123456789abcdef0123456789abcdef", "version": 2,
  "strict": true, "valid": false, "segments": [],
  "problems": [{"code": "unclosed_tag", "message": "Close this tag with </calm> or </>.", "start": 7, "end": 13}]
}
```

`start` and `end` count Unicode characters from 0 in the text you sent; `end` is the character after the last one. They are null when a problem is not about one place.

`POST .../speech` also takes `take`, a whole number from 1 (the default) to 9999. The same request and take always sound the same, and one take covers the whole line. Use another number for another variation.

`POST .../speech` answers with a `url` for the WAV on the same address. With text that is not valid it answers 422, with `error` and the same `problems`. An unknown voice or version gives 404, and a computer busy training gives 409.

## Python

```python
from funny_voice_trainer import TagError, VoiceService

service = VoiceService()
voice = service.voices()["voices"][0]["id"]
service.capabilities(voice)
result = service.validate(voice, "calm", "Hello. <haha>")
if result["valid"]:
    wav_path = service.speak_as(voice, "calm", "Hello. <haha>")
```

`speak_as` is strict and takes an ID. `speak` takes a name and is forgiving unless given `strict=True`. Both raise `TagError`, whose `problems` have the same fields as above.

## Command line

```
python voice.py voices
python voice.py capabilities --speaker "Test Robot" --model-version 2
python voice.py validate --speaker "Test Robot" --mood calm --text "Hello. <haha>"
python voice.py speak --speaker "Test Robot" --mood calm --text "Hello. <haha>" --strict
```

The first three print JSON. `validate` exits with 0 if the text is valid and 2 if not.

## Tag grammar

- A **tag** is `<name>`: a name of up to 61 characters that starts with a letter, with no space after `<`. Capitals and extra spaces do not matter.
- A **mood** tag names one label of the voice version, including any spaces and commas. `<angry sad>` is one label, never two moods. In strict mode a mood the version lacks is an error. In forgiving mode `normal` is used in its place, or if the voice has no `normal`, the line's own mood, or else its first one. `segments` in a validation shows the mood used; the Speak page and command line say what was replaced.
- A **pace** is `slow` or `fast`, on its own or with a mood: `<sad slow>`. Only some engines can change pace, and Qwen3-TTS cannot, so those tags are refused for its voices.
- `<mood:label>` always means that label. Use it for a label that is also a tag (`<mood:slow>`), that contains a pace word, or that does not start with a letter. Everything after the colon is the label, so put pace in a tag around it.
- A label containing a pace word works without the prefix, as in `<slow burn>`, unless the rest is also a mood. Then `<sad slow>` keeps its usual meaning, sad and slow.
- If a label itself starts with `mood:`, `<mood:odd>` means the label `odd` if there is one, and otherwise `mood:odd`.
- **Closing:** `</name>` or `</>` closes the last open mood or pace tag. `<sad slow>` can also be closed with `</sad>`. Tags can be inside each other, and the inner one wins.
- `<long>words</long>` has only words inside.
- `<pause>`, `<pause 1.5>` and sounds stand alone and are never closed.

### Forgiving and strict

Forgiving is what the Speak page and `speak` have always done. Strict is for text made by programs, and also refuses:

| Code | Example |
|---|---|
| `unavailable_mood` | `<scared>Hi</>` (forgiving: said as `normal`) |
| `unclosed_tag` | `<calm>Hi` (forgiving: closed at the end) |
| `mismatched_closing_tag` | `<calm>Hi</sad>` (forgiving: closes the last tag) |
| `orphan_closing_tag` | `Hi</calm>` (forgiving: ignored) |
| `unexpected_closing_tag` | `</pause>`, `</hmm>` (forgiving: ignored) |
| `unexpected_argument` | `<hmm loudly>` (forgiving: the extra words are ignored) |
| `conflicting_pace` | `<slow fast>` (forgiving: the last one counts) |
| `empty_tag` | `<calm></calm>` (forgiving: ignored) |
| `malformed_tag` | `<calm Hi`, `< calm>`, `<>` (forgiving: read aloud, except `<>`, which closes a tag) |

Strict also checks moods and pace that no words use. Both refuse `unsupported_pace`, `invalid_pause`, `pause_too_long`, `invalid_long`, `no_words` and `invalid_text`. A `<` before a space or a number, as in `2 < 3`, is ordinary text in both.

## Timing

- `<pause>` is 0.7 seconds. A number must be more than 0 and at most 10.
- Pauses work at the start, between words and at the end. They are exact to one sample.
- Pauses next to each other add up, to at most 10 seconds together. Tags and punctuation between them do not separate them; words do.
- Where mood or pace changes, there is a gap of 0.2 seconds. A pause there replaces the gap. Change the gap with `transition_gap` or `--transition-gap`, from 0 to 10.
- Neighbours with the same mood and pace are spoken as one phrase, with no gap.
- The engine's own sound is never trimmed, so any quiet it adds at the edges of a phrase stays.
