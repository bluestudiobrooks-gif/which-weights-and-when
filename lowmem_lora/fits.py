"""Can this computer train it?  Answers in seconds, without the model and without using the GPU.

    python -m lowmem_lora.fits                          this computer, recordings of up to 10 seconds
    python -m lowmem_lora.fits --seconds 20 --memory 8  another length, or a computer of 8 GB
"""
from __future__ import annotations

import argparse
import os

from .limits import GIB, recommended_limits, set_limits

set_limits()

import torch

from .memory import simulate
from .network import architecture

POSITIONS_PER_SECOND = 6.25  # one patch of speech lasts 160 ms
TOKENS_PER_SECOND = 5  # in our recordings, in Spanish
MARGIN = 0.3  # GiB that PyTorch reserved beyond the simulated tensors, in a single step
LONGEST_RUN = 1.6  # the same after 480 steps


def available(memory=None) -> float:
    """GiB of GPU memory that training may use: on this computer, or on an Apple one with `memory` GB."""
    if memory is None and torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory / GIB
    if memory is None and torch.backends.mps.is_available():
        limit = float(os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"])
        return torch.mps.recommended_max_memory() / GIB * (limit or 1)
    if memory is None:
        raise SystemExit("PyTorch finds no GPU here. This program is meant for an Apple computer with an M1 or later.")
    return memory * 2 / 3 * recommended_limits(memory)[1]  # macOS recommends about two thirds of the memory


def needed(seconds: float) -> float:
    """GiB of tensors in the heaviest moment of `train.py --accumulate 2`, with a reference as long as the target."""
    speech, text = round(seconds * POSITIONS_PER_SECOND), round(seconds * TOKENS_PER_SECOND)
    return simulate(architecture(), text=text, speech=speech, reference=speech, earlier=1).peak / GIB


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=10, help="length of your longest recording")
    p.add_argument("--memory", type=float, help="GB of another computer, instead of this one")
    a = p.parse_args(argv)
    may_use, least = available(a.memory), needed(a.seconds)
    print(f"Training VoxCPM2 with recordings of up to {a.seconds:g} s")
    print(f"  GPU memory it needs    {least + MARGIN:.1f} GiB, and up to {least + LONGEST_RUN:.1f} in a long run")
    print(f"  GPU memory it may use  {may_use:.1f} GiB")
    if least + MARGIN > may_use:
        print("It does not fit. Try shorter recordings.")
    elif least + LONGEST_RUN < 0.9 * may_use:
        print("It fits.")
    else:
        print("It fits with little to spare. Close every other program, and begin with --stop-after 5.")
        print("Our runs were made on a computer with 16 GB. Nobody has reported one with less yet.")


if __name__ == "__main__":
    main()
