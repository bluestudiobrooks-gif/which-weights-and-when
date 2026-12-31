"""How the two limits of PyTorch's allocator for Apple GPUs change what a process holds.

    python experiments/allocator_limits.py MODEL_DIR results/allocator_limits.json [part ...]

    low     the low limit changes and the high one stays at 0.45
    high    the high limit goes down until a step fails: alone, as set by
            torch.mps.set_per_process_memory_fraction, or with the low one at half of it
    heaps   how much of what the process holds are heaps of PyTorch, from its debugging messages;
            the rest belongs to Apple's frameworks

Limits are fractions of the maximum recommended for the GPU.  The low one is read when PyTorch
starts, so each case is a new process.  It runs the final design (8 bits, layers recomputed)
on a typical utterance.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

DEFAULT = None  # the low limit of PyTorch, 1.4
CASES = [("low", low, 0.45) for low in (DEFAULT, 0.30, 0.25, 0.22, 0.20, 0.18, 0.15, 0.10)]
CASES += [("high", DEFAULT, high) for high in (0.40, 0.35, 0.30, 0.25)]
CASES += [("high", high / 2, high) for high in (0.35, 0.30, 0.25, 0.21)]
CASES += [("heaps", low, 0.45) for low in (0.25, 0.20)]
UNITS = dict(B=1, KB=2**10, KiB=2**10, MB=2**20, MiB=2**20, GB=2**30, GiB=2**30)
HEAP = re.compile(r"(Allocated|Released)[^#\n]* ?heap #\d+ of size ([\d.]+) (\w+).*?current allocated: ([\d.]+) (\w+)")


def attempt(model_dir, steps):
    """One process: load the network and train on one utterance."""
    from device import GIB, Device, Sampler, swap_used

    import torch
    from measure_memory import TYPICAL, measure

    from lowmem_lora.network import CheckpointReader, build, manage_layers, read_config

    device = Device()
    limits = device.description()
    unit = torch.mps.recommended_max_memory() / GIB
    result = dict(low=float(limits["low_watermark"]) * unit, high=float(limits["high_watermark"]) * unit, swap_before=swap_used())
    with Sampler(device) as peak:
        try:
            torch.manual_seed(7)
            net = build(read_config(model_dir), CheckpointReader(model_dir), device.name, storage="int8")
            manage_layers(net[0], recompute=True)
            net[0].train()
            device.clean()
            result.update(seconds=measure(net, device, **TYPICAL, steps=steps, count=False)["seconds"], finished=True)
        except RuntimeError as error:
            result.update(finished=False, error=str(error).splitlines()[0].split(" Use PYTORCH")[0])
    print(json.dumps(result | dict(reserved=peak.reserved)))


def heaps(messages):
    """Largest total of PyTorch's heaps, and of the rest, in GiB, from the debugging messages."""
    total = most = rest = 0.0
    for event, size, unit, device, device_unit in HEAP.findall(messages):
        total += float(size) * UNITS[unit] / 2**30 * (1 if event == "Allocated" else -1)
        most = max(most, total)
        rest = max(rest, float(device) * UNITS[device_unit] / 2**30 - total)
    return most, rest


def run(part, model_dir, low, high):
    environment = dict(os.environ)
    if low is DEFAULT:
        environment |= dict(WATERMARKS="fraction", FRACTION=str(high))
    else:
        environment |= dict(PYTORCH_MPS_HIGH_WATERMARK_RATIO=str(high), PYTORCH_MPS_LOW_WATERMARK_RATIO=str(low))
    if part == "heaps":
        environment["PYTORCH_DEBUG_MPS_ALLOCATOR"] = "10"  # tell when heaps and buffers are created and released
    command = [sys.executable, *(["-B"] if sys.dont_write_bytecode else []), __file__, "--attempt", model_dir, "3" if part == "low" else "1"]
    done = subprocess.run(command, env=environment, capture_output=True, text=True)
    lines = done.stdout.strip().splitlines()
    if done.returncode or not lines:
        return dict(finished=False, error=(done.stderr.strip().splitlines() or ["no output"])[-1])
    result = json.loads(lines[-1])
    if part == "heaps":
        result["heaps"], result["other"] = heaps(done.stderr)
    return result


def main():
    if len(sys.argv) < 3 or "--help" in sys.argv:
        sys.exit(__doc__)
    model_dir, out, *parts = sys.argv[1:]
    path = Path(out)
    results = json.loads(path.read_text()) if path.exists() else {}
    for part, low, high in CASES:
        name = f"low {1.4 if low is DEFAULT else low:g}, high {high:g}"
        if (parts and part not in parts) or name in results.get(part, {}):  # already measured
            continue
        case = run(part, model_dir, low, high)
        results.setdefault(part, {})[name] = case
        path.write_text(json.dumps(results, indent=1))
        print(part, name, {k: round(v, 2) if isinstance(v, float) else v for k, v in case.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--attempt"]:
        attempt(sys.argv[2], int(sys.argv[3]))
    else:
        main()
