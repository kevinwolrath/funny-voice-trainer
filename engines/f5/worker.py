"""F5-TTS v1: cloning with the official API and fine-tuning with the official script."""

import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker_common import progress, run, serve  # noqa: E402

UPDATES = 1500
loaded = (None, None)


def speak(request):
    global loaded
    from f5_tts.api import F5TTS

    weights = Path(request["model"]) / "weights" / "model.safetensors"
    weights = str(weights) if weights.is_file() else ""
    if loaded[1] is None or loaded[0] != weights:
        progress("Loading the voice...")
        loaded = (None, None)
        loaded = (weights, F5TTS(ckpt_file=weights, use_ema=not weights))
        progress("Talking...")
    audio, rate, _ = loaded[1].infer(
        request["reference_audio"], request["reference_text"], request["text"],
        show_info=lambda *_: None, seed=request.get("seed", 0), speed=request.get("speed", 1.0),
    )
    return audio, rate


def train(request):
    global loaded
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file

    loaded = (None, None)
    torch.cuda.empty_cache()
    work = Path(request["work"])
    (work / "clips.csv").write_text(
        "audio_file|text\n" + "".join(f"{c['audio']}|{c['text'].replace('|', ' ')}\n" for c in request["clips"]), encoding="utf-8")
    progress("Preparing the recordings...")
    vocabulary = hf_hub_download("SWivid/F5-TTS", "F5TTS_v1_Base/vocab.txt")
    run([sys.executable, Path(__file__).with_name("finetune.py"), "prepare", vocabulary, work / "clips.csv", work / "set_pinyin"])

    seconds = sum(c["duration"] for c in request["clips"])
    frames = 1600  # About 17 seconds of sound per step, which fits in 8 GB.
    updates = request.get("steps") or UPDATES
    per_epoch = max(1, round(seconds * 24000 / 256 / frames))
    epochs = max(1, -(-updates // per_epoch))
    peak = [0.0]

    def on_line(line):
        if match := re.search(r"peak_gb=([\d.]+)", line):
            peak[0] = float(match[1])
        if match := re.search(r"update=\s*'?(\d+)", line):
            step = int(match[1])
            if step % 10 == 0:
                loss = re.search(r"loss=\s*'?([\d.]+)", line)
                progress(f"Step {step} of {epochs * per_epoch}" + (f", loss {float(loss[1]):.3f}" if loss else ""))

    progress("Loading the speech model...")
    # The official script joins this name to its own data folder; a relative path keeps recordings in ours.
    run([
        sys.executable, Path(__file__).with_name("finetune.py"), "train", work / "set",
        "--exp_name", "F5TTS_v1_Base", "--finetune", "--tokenizer", "pinyin", "--learning_rate", "1e-5",
        "--batch_size_per_gpu", frames, "--batch_size_type", "frame", "--max_samples", 16, "--epochs", epochs,
        "--num_warmup_updates", max(20, updates // 10), "--save_per_updates", 10**9, "--last_per_updates", 10**9,
        "--keep_last_n_checkpoints", 0, "--bnb_optimizer",
    ], on_line, env={"ACCELERATE_MIXED_PRECISION": "bf16", "WANDB_MODE": "disabled"})
    progress("Saving the model...")
    state = torch.load(work / "set" / "model_last.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    target = Path(request["model"]) / "weights"
    target.mkdir()
    # Half precision, which is how F5-TTS loads it on a graphics card anyway: half the size, the same speech.
    state = {k: (v.half() if v.is_floating_point() else v).contiguous().clone() for k, v in state.items()}
    save_file(state, target / "model.safetensors")
    shutil.rmtree(work / "set")
    return {"epochs": epochs, "steps": epochs * per_epoch, "peak_gb": peak[0], "learning_rate": 1e-5}


os.environ.setdefault("WANDB_MODE", "disabled")
serve(speak, train)
