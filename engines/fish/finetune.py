"""Runs Fish Speech's unmodified training script and reports the graphics memory it used."""

import runpy
import sys

import torch

sys.argv = ["fish_speech/train.py", *sys.argv[1:]]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    print(f"peak_gb={torch.cuda.max_memory_reserved() / 1e9:.2f}", flush=True)
