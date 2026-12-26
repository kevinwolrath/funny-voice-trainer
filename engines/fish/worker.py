"""Fish Speech 1.5, the newest release that fits 8 GB: official inference engine and LoRA fine-tuning."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker_common import progress, run, serve  # noqa: E402

SOURCE = Path(__file__).with_name("vendor") / "fish-speech"
BASE = "fishaudio/fish-speech-1.5"
DECODER = "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
STEPS = 500
loaded = (None, None)

os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))


def download() -> Path:
    from huggingface_hub import snapshot_download

    # A plain folder, as in the official instructions: the shared cache needs links that Windows may refuse.
    return Path(snapshot_download(BASE, local_dir=SOURCE.with_name("fish-speech-1.5")))


def speak(request):
    global loaded
    import torch
    from fish_speech.inference_engine import TTSInferenceEngine
    from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
    from fish_speech.models.vqgan.inference import load_model
    from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
    base = download()
    weights = Path(request["model"]) / "weights"
    source = weights if weights.is_dir() else base
    if loaded[0] != source:
        progress("Loading the voice...")
        if loaded[1]:
            loaded[1].llama_queue.put(None)  # Ends the previous model's thread.
        loaded = (None, None)
        torch.cuda.empty_cache()
        queue = launch_thread_safe_queue(checkpoint_path=str(source), device="cuda", precision=torch.bfloat16, compile=False)
        decoder = load_model(config_name="firefly_gan_vq", checkpoint_path=str(base / DECODER), device="cuda")
        loaded = (source, TTSInferenceEngine(llama_queue=queue, decoder_model=decoder, precision=torch.bfloat16, compile=False))
        progress("Talking...")
    reference = ServeReferenceAudio(audio=Path(request["reference_audio"]).read_bytes(), text=request["reference_text"])
    for result in loaded[1].inference(ServeTTSRequest(text=request["text"], references=[reference], seed=request.get("seed", 0))):
        if result.code == "error":
            raise result.error
        if result.code == "final":
            return result.audio[1], result.audio[0]
    raise RuntimeError("Fish Speech returned no audio.")


def train(request):
    base, work = download(), Path(request["work"])
    steps = request.get("steps") or STEPS
    clips = work / "clips" / "voice"
    clips.mkdir(parents=True)
    for i, clip in enumerate(request["clips"]):
        shutil.copyfile(clip["audio"], clips / f"{i:05}.wav")
        (clips / f"{i:05}.lab").write_text(clip["text"], encoding="utf-8")
    options = {"cwd": SOURCE, "env": {"PYTHONPATH": str(SOURCE)}}
    progress("Preparing the recordings...")
    run([sys.executable, "tools/vqgan/extract_vq.py", clips.parent, "--num-workers", 1, "--batch-size", 8,
         "--checkpoint-path", base / DECODER], **options)
    run([sys.executable, "tools/llama/build_dataset.py", "--input", clips.parent, "--output", work / "protos",
         "--text-extension", ".lab", "--num-workers", 2], **options)

    facts = {"peak_gb": 0.0, "final_loss": None}

    def on_line(line):
        if match := re.search(r"(\d+)/\S+ \[.*?train/loss[^=]*=([\d.]+)", line):
            step = int(match[1])
            facts["final_loss"] = float(match[2])
            if step % 5 == 0:
                progress(f"Step {step} of {steps}, loss {float(match[2]):.3f}")
        if match := re.search(r"peak_gb=([\d.]+)", line):
            facts["peak_gb"] = float(match[1])

    progress("Loading the speech model...")
    path = lambda p: "'" + Path(p).as_posix() + "'"  # noqa: E731
    run([sys.executable, Path(__file__).with_name("finetune.py"), "--config-name", "text2semantic_finetune", "project=voice",
         "+lora@model.model.lora_config=r_8_alpha_16", f"paths.run_dir={path(work / 'results')}",
         f"pretrained_ckpt_path={path(base)}", f"train_dataset.proto_files=[{path(work / 'protos')}]",
         f"val_dataset.proto_files=[{path(work / 'protos')}]", "trainer.strategy.process_group_backend=gloo",
         f"trainer.max_steps={steps}", f"trainer.val_check_interval={steps}", "trainer.limit_val_batches=1",
         "max_length=1024", "data.batch_size=2", "data.num_workers=2", "callbacks.model_checkpoint.save_top_k=1"], on_line, **options)
    progress("Saving the model...")
    (checkpoint,) = (work / "results" / "checkpoints").glob("*.ckpt")
    target = Path(request["model"]) / "weights"
    run([sys.executable, "tools/llama/merge_lora.py", "--lora-config", "r_8_alpha_16", "--base-weight", base,
         "--lora-weight", checkpoint, "--output", target], **options)
    if not json.loads((target / "config.json").read_text(encoding="utf-8")):
        raise RuntimeError("The merged voice has no settings.")
    return {"steps": steps, "learning_rate": 1e-4, **facts}


serve(speak, train)
