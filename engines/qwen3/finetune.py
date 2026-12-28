"""Runs an official Qwen3-TTS fine-tuning script, adapted for Windows, 8 GB and the 0.6B model.

FlashAttention has no Windows package, so PyTorch's own attention is used, and the
optimiser keeps its state in 8 bits (bitsandbytes).
"""

import sys
from pathlib import Path

import torch
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saving import Saver, Stopped  # noqa: E402

CORRECTIONS = [
    # The script was written for the 1.7B model. In the 0.6B model, text embeddings are wider than the
    # network and pass through text_projection first, as in the package's own generation code.
    ("model.talker.model.text_embedding(input_text_ids) * text_embedding_mask",
     "model.talker.text_projection(model.talker.model.text_embedding(input_text_ids)) * text_embedding_mask"),
    # The script and the loss function each shift the targets, so the voice learns to skip ahead.
    # Known upstream, with the same fix proposed: github.com/QwenLM/Qwen3-TTS issue 371, pull request 278.
    ("inputs_embeds=input_embeddings[:, :-1, :]", "inputs_embeds=input_embeddings"),
    ("attention_mask=attention_mask[:, :-1]", "attention_mask=attention_mask"),
    ("labels=codec_0_labels[:, 1:]", "labels=codec_0_labels"),
    ("hidden_states[codec_mask[:, :-1]]", "hidden_states[:, :-1][codec_mask[:, 1:]]"),
    ("loss = outputs.loss + 0.3 * sub_talker_loss",
     "sub_talker_loss = torch.nn.functional.cross_entropy("
     "sub_talker_logits.flatten(0, 1).float(), talker_codec_ids[:, 1:].flatten())\n"
     "                loss = outputs.loss + 0.3 * sub_talker_loss"),
    # Saves only at the end of each pass, as a whole copy of the model. Saver does it more often, and on request.
    ("            if step % 10 == 0:",
     "            saver.step(epoch * len(train_dataloader) + step + 1, accelerator.unwrap_model(model))\n"
     "            if step % 10 == 0:"),
    ("        if accelerator.is_main_process:", "        if False:"),
]

scripts = Path(__file__).with_name("vendor") / "Qwen3-TTS" / "finetuning"
script = sys.argv[1]
if script == "sft_12hz.py":
    import accelerate
    import bitsandbytes

    # The script turns on a logger without the folder it needs, and never logs to it.
    accelerator = accelerate.Accelerator
    accelerate.Accelerator = lambda **kw: accelerator(**{**kw, "log_with": None})
    torch.optim.AdamW = bitsandbytes.optim.AdamW8bit
    original = Qwen3TTSModel.from_pretrained
    Qwen3TTSModel.from_pretrained = lambda *a, **kw: original(*a, **{**kw, "attn_implementation": "sdpa", "device_map": "cuda:0"})

sys.path.insert(0, str(scripts))
sys.argv = [str(scripts / script), *sys.argv[2:]]
source = (scripts / script).read_text(encoding="utf-8")
if script == "sft_12hz.py":
    for written, corrected in CORRECTIONS:
        if source.count(written) != 1:
            raise RuntimeError("The official script changed. Check whether it still needs these corrections.")
        source = source.replace(written, corrected)
names = {"__name__": "__main__", "__file__": sys.argv[0]}
if script == "sft_12hz.py":
    names["saver"] = Saver(lambda model: {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()})
try:
    exec(compile(source, sys.argv[0], "exec"), names)
    if "saver" in names:
        names["saver"].finish()
except Stopped:
    pass
print(f"peak_gb={torch.cuda.max_memory_reserved() / 1e9:.2f}", flush=True)
