# Funny Voice Trainer

Local-first family voice training and speech generation with arbitrary speaker names and mood-labelled recordings. A shared Python backend will serve a CLI and simple Record / Train / Speak website.

## Development

Python 3.11 is the initial development target; adjust if the selected TTS stack requires it.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Implementation order

- [Master specification #1](../../issues/1)
- [Python library and CLI #2](../../issues/2)
- [Local TTS and fine-tuning #3](../../issues/3)
- [Website #4](../../issues/4)
- [RunPod integration #5](../../issues/5)

## Data

Use configurable data storage defaulting to `data/`, entirely ignored by Git. Store recordings, transcripts, datasets, checkpoints, models and generated speech there. Back up this directory before deleting the checkout. Only use recordings with speaker consent and parental permission for minors. Do not commit personal audio or model weights.

Local development and smoke tests precede optional RunPod training (US$2 experiment cap, explicit approval before spending or personal-data upload). No TTS technology is selected yet.

This is a scaffold; application commands and tests are to be implemented under the tickets.
