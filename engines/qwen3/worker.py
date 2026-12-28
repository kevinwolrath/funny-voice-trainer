"""Qwen3-TTS 0.6B Base: cloning with the official package and fine-tuning with the official scripts."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saving import pack_changes, run_training, unpack_changes  # noqa: E402
from worker_common import progress, reply, run, serve  # noqa: E402

BASE = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
SCRIPTS = Path(__file__).with_name("vendor") / "Qwen3-TTS" / "finetuning"
EPOCHS = 3  # The official example's setting.
loaded = (None, None)


def speak(request):
    global loaded
    import torch
    from qwen_tts import Qwen3TTSModel

    weights = Path(request["model"]) / "weights"
    source = str(weights) if weights.is_dir() else BASE
    if loaded[0] != source:
        progress("Loading the voice...")
        loaded = (None, None)
        torch.cuda.empty_cache()
        loaded = (source, Qwen3TTSModel.from_pretrained(
            source, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"))
        progress("Talking...")
    audio, rate = loaded[1].generate_voice_clone(
        text=request["text"], language="Auto", ref_audio=request["reference_audio"], ref_text=request["reference_text"])
    return audio[0], rate


def train(request):
    global loaded
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    loaded = (None, None)
    torch.cuda.empty_cache()
    base, work, clips = Path(snapshot_download(BASE)), Path(request["work"]), request["clips"]
    raw, coded = work / "raw.jsonl", work / "coded.jsonl"
    # The official scripts open these files without naming an encoding; run() switches Python to UTF-8.
    raw.write_text("".join(json.dumps(
        {"audio": c["audio"], "text": c["text"], "ref_audio": request["reference_audio"]}, ensure_ascii=False) + "\n" for c in clips),
        encoding="utf-8")
    progress("Preparing the recordings...")
    run([sys.executable, Path(__file__).with_name("finetune.py"), "prepare_data.py", "--input_jsonl", raw, "--output_jsonl", coded,
         "--tokenizer_model_path", base / "speech_tokenizer"])

    epochs = max(1, -(-(request.get("steps") or EPOCHS * len(clips)) // len(clips)))
    total, facts = epochs * len(clips), {"peak_gb": 0.0, "final_loss": None}
    target = Path(request["model"]) / "weights"

    def on_line(line):
        if match := re.search(r"Epoch (\d+) \| Step (\d+) \| Loss: ([\d.]+)", line):
            facts["final_loss"] = float(match[3])
            progress(f"Step {int(match[1]) * len(clips) + int(match[2])} of {total}, loss {float(match[3]):.3f}")
        if match := re.search(r"peak_gb=([\d.]+)", line):
            facts["peak_gb"] = float(match[1])

    def pack(saved):
        target.mkdir(exist_ok=True)
        pack_changes(base / "model.safetensors", work / "trained.safetensors", target / "changes.safetensors")
        return {"epochs": epochs, "learning_rate": 2e-5, "base_revision": base.name, **facts, **saved}

    progress("Loading the speech model...")
    saved = run_training([sys.executable, Path(__file__).with_name("finetune.py"), "sft_12hz.py", "--init_model_path", base,
         "--output_model_path", work / "trained", "--train_jsonl", coded, "--batch_size", 1, "--lr", "2e-5",
         "--num_epochs", epochs, "--speaker_name", "voice"],
        request, total, on_line, lambda saved: reply(saved=pack(saved)))

    progress("Saving the model...")
    if request.get("publish"):
        return pack(saved)
    write_weights(base, target, load_file(work / "trained.safetensors"))
    return {"epochs": epochs, "learning_rate": 2e-5, **facts, **saved}


def unpack(request):
    """Rebuild a voice trained on another computer, which sent only the differences from the original model."""
    from huggingface_hub import snapshot_download

    base, target = Path(snapshot_download(BASE, revision=request["base_revision"])), Path(request["model"]) / "weights"
    changes = target / "changes.safetensors"
    write_weights(base, target, unpack_changes(base / "model.safetensors", changes))
    changes.unlink()
    return {}


def write_weights(base, target, state):
    from safetensors.torch import save_file

    for source in base.rglob("*"):
        if source.is_file() and source != base / "model.safetensors":
            copy = target / source.relative_to(base)
            copy.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source.resolve(), copy)  # Shares disk space with the downloaded model.
            except OSError:
                shutil.copyfile(source, copy)
    save_file(state, target / "model.safetensors", metadata={"format": "pt"})


serve(speak, train, unpack)
