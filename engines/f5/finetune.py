"""Starts F5-TTS's official data preparation and fine-tuning scripts with settings for Windows and 8 GB."""

import os
import sys
from importlib.resources import files
from pathlib import Path


def prepare(vocabulary: str, table: str, output: str) -> None:
    from f5_tts.train.datasets import prepare_csv_wavs

    prepare_csv_wavs.PRETRAINED_VOCAB_PATH = Path(vocabulary)
    prepare_csv_wavs.prepare_and_save_set(table, output, is_finetune=True, num_workers=4)


def train(folder: str, options: list[str]) -> None:
    import torch
    from f5_tts.model import Trainer
    from f5_tts.train import finetune_cli

    # The default of 16 loader processes would each load PyTorch on Windows.
    original = Trainer.train
    Trainer.train = lambda self, data, **kw: original(self, data, **{**kw, "num_workers": 2})
    data = Path(str(files("f5_tts").joinpath("../../data"))).resolve()
    for base in (data, data.with_name("ckpts")):  # Linux cannot follow a path through a missing folder.
        base.mkdir(exist_ok=True)
    sys.argv = ["finetune_cli", "--dataset_name", os.path.relpath(folder, data).replace("\\", "/"), *options]
    finetune_cli.main()
    print(f"peak_gb={torch.cuda.max_memory_reserved() / 1e9:.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*sys.argv[2:])
    else:
        train(sys.argv[2], sys.argv[3:])
