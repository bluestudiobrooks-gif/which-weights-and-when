"""Train a LoRA on VoxCPM2 in less than 3 GB of GPU memory.

    python -m lowmem_lora.train MODEL_DIR cache.pt runs/first --steps 240 --accumulate 2 --lr 2e-4

`cache.pt` comes from `python -m lowmem_lora.frontend`.  The folder receives:

    lora_weights.safetensors, lora_config.json   last weights, in the format of the official package
    step0040.safetensors ...                     weights at each evaluation
    history.json                                 losses, gradient norm, learning rate, time and memory
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

# Apple GPUs, as fractions of the memory recommended for the GPU (11.84 GiB on a 16 GB Mac mini).
# Low: below the frozen weights, so that the allocator stops taking blocks of 1 GiB.
# High: fail with an error, instead of filling the swap, if the job outgrows its share.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.15")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.45")

import torch
from safetensors.torch import save_file

from .frontend import load_cache
from .network import BLOCKS, CheckpointReader, build, manage_layers, read_config
from .objective import losses


def reference_candidates(recording, recordings):
    """Training recordings of the same session that do not share audio with this one."""
    return [
        r
        for r in recordings
        if r.reference
        and not r.held_out
        and r.session == recording.session
        and r.id != recording.id
        and r.id not in recording.overlaps
    ]


@torch.no_grad()
def evaluate(model, recordings, marks, references=(0, 3), passes=3):
    """Held-out losses: (flow without reference, flow with reference, stop).

    Every call repeats the same random experiment: same noise, same times, same references.
    """
    model.eval()
    alone, guided, stops = [], [], []
    for r in recordings:
        if not r.held_out:
            continue
        candidates = reference_candidates(r, recordings)
        chosen = [None] + [candidates[i] for i in references if i < len(candidates)]
        for j, ref in enumerate(chosen):
            generator = torch.Generator().manual_seed(1000 + 10 * r.id + j)
            flow, stop = losses(
                model,
                [(r.features, None if ref is None else ref.features)],
                marks,
                patches=passes * len(r.features.latents),
                generator=generator,
            )
            (alone if ref is None else guided).append(float(flow))
            stops.append(float(stop))
    model.train()
    mean = lambda values: sum(values) / len(values) if values else float("nan")
    return mean(alone), mean(guided), mean(stops)


def schedule(steps):
    """Short linear warm-up, then a cosine that ends at 10% of the learning rate."""
    warmup = max(2, min(10, steps // 10))

    def factor(i):
        return min(1.0, (i + 1) / warmup) * (0.45 * (1 + math.cos(math.pi * min(1.0, i / steps))) + 0.1)

    return factor


def finish(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def empty_cache(device):
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def reserved_gib(device):
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if device == "cuda":
        return torch.cuda.memory_reserved() / 2**30
    return 0.0


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir")
    p.add_argument("cache")
    p.add_argument("out")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--accumulate", type=int, default=2, help="utterances per update, one after another")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--patches", type=int, default=128, help="diffusion examples drawn from each utterance")
    p.add_argument("--train", default=",".join(BLOCKS), help="blocks that receive a LoRA")
    p.add_argument("--storage", default="int8", choices=("int8", "int8-retained", "bf16"),
                   help="int8-retained uses the ordinary product: a little faster, and only sensible while layers are recomputed")
    p.add_argument("--no-recompute", action="store_true", help="keep every activation")
    p.add_argument("--cache-limit", type=float, default=4.2, help="empty the allocator's cache above this many GiB")
    p.add_argument("--reference-rate", type=float, default=0.5)
    p.add_argument("--evaluate-every", type=int, default=40)
    p.add_argument("--stop-after", type=int, help="stop early without changing the schedule")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    a.blocks = tuple(b for b in BLOCKS if b in a.train.split(","))
    return a


def load_model(a):
    model, trainable = build(
        read_config(a.model_dir),
        CheckpointReader(a.model_dir),
        a.device,
        storage=a.storage,
        rank=a.rank,
        alpha=a.rank,
        train_blocks=a.blocks,
    )
    manage_layers(model, recompute=not a.no_recompute)
    model.train()
    return model, trainable


def fit(model, trainable, marks, recordings, a) -> dict:
    """The training loop.  Writes to `a.out` and returns the history."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    training = [r for r in recordings if not r.held_out]
    optimizer = torch.optim.AdamW(trainable.values(), lr=a.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(a.steps))
    settings = {k: v for k, v in vars(a).items() if k not in ("model_dir", "cache", "out")}
    history = dict(settings=settings, trainable=sum(p.numel() for p in trainable.values()), train=[], evaluation=[])

    def save(name):
        save_file({k: p.detach().cpu().contiguous() for k, p in trainable.items()}, out / f"{name}.safetensors")

    def assess(step):
        alone, guided, stop = evaluate(model, recordings, marks)
        history["evaluation"].append(dict(step=step, flow=alone, flow_with_reference=guided, stop=stop))
        (out / "history.json").write_text(json.dumps(history, indent=1))
        print(f"   held-out, step {step}: {alone:.4f}, with a reference {guided:.4f}, stop {stop:.4f}", flush=True)

    assess(0)
    queue: list = []
    began = time.perf_counter()
    for step in range(1, a.steps + 1):
        flow_sum = stop_sum = 0.0
        for _ in range(a.accumulate):
            if not queue:
                queue = training[:]
                random.shuffle(queue)
            target, reference = queue.pop(), None
            if random.random() < a.reference_rate:
                candidates = reference_candidates(target, recordings)
                reference = random.choice(candidates) if candidates else None
            flow, stop = losses(
                model,
                [(target.features, None if reference is None else reference.features)],
                marks,
                patches=a.patches,
            )
            ((flow + stop) / a.accumulate).backward()
            finish(a.device)
            flow_sum += float(flow.detach()) / a.accumulate
            stop_sum += float(stop.detach()) / a.accumulate
        norm = float(torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0))
        rate = scheduler.get_last_lr()[0]
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        reserved = reserved_gib(a.device)
        history["train"].append(
            dict(step=step, flow=flow_sum, stop=stop_sum, gradient_norm=norm, lr=rate,
                 seconds=time.perf_counter() - began, reserved_gib=reserved)
        )
        if step <= 3 or step % 5 == 0:
            print(
                f"{step:4d}  loss {flow_sum:.4f}  stop {stop_sum:.4f}  norm {norm:.2f}  "
                f"{(time.perf_counter() - began) / step:.1f} s/step  {reserved:.1f} GiB",
                flush=True,
            )
        if reserved > a.cache_limit:
            empty_cache(a.device)
        last = step == a.steps or step == a.stop_after
        if step % a.evaluate_every == 0 or last:
            assess(step)
            save(f"step{step:04d}")
        if last:
            break
    save("lora_weights")
    config = dict(
        enable_lm="base_lm" in a.blocks or "residual_lm" in a.blocks,
        enable_dit="feat_decoder" in a.blocks,
        enable_proj=False,
        r=a.rank,
        alpha=a.rank,
        dropout=0.0,
    )
    (out / "lora_config.json").write_text(json.dumps(dict(lora_config=config, trained_blocks=a.blocks), indent=1))
    return history


def main(argv=None) -> None:
    a = parse_arguments(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    marks, recordings = load_cache(a.cache)
    began = time.perf_counter()
    model, trainable = load_model(a)
    count = sum(p.numel() for p in trainable.values())
    print(f"{count:,} trainable parameters in {', '.join(a.blocks)}; loaded in {time.perf_counter() - began:.0f} s", flush=True)
    torch.manual_seed(a.seed)  # the same draws whatever the number of blocks that are trained
    fit(model, trainable, marks, recordings, a)


if __name__ == "__main__":
    main()
