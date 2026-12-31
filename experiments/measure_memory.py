"""Measure on a real device what `lowmem_lora.memory.simulate` predicts.

    python experiments/measure_memory.py MODEL_DIR results/memory_recommended_limits.json [part ...]

Inputs are random numbers with the shapes of a typical utterance: no recording is needed.
Parts (all by default):

    quarter    every way of storing and retaining, on a network with 1/4 of the layers
    allocator  the complete network, with several ways of handling the allocator
    retained   the complete network with the expanded copies retained and layers recomputed
    full       the complete network with activations stored
    scaling    length, diffusion batch and utterances per batch
    blocks     training only some of the blocks
    bf16       the complete network without 8-bit storage

The limits of the allocator come from device.py.  The paper repeats some parts with others:

    PYTORCH_MPS_LOW_WATERMARK_RATIO=0.04 ... results/memory_quarter.json quarter
    PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25 ... results/memory_training_run_limits.json allocator scaling retained blocks
    WATERMARKS=default ...                   results/memory_default_limits.json allocator
Results are written after every case, so an interrupted run keeps what it measured.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

from device import GIB, Device, Sampler, footprint, swap_used  # sets the allocator limits first

import torch

from lowmem_lora.memory import random_utterance, simulate, training_step, watch
from lowmem_lora.network import BLOCKS, CheckpointReader, build, manage_layers, read_config
from lowmem_lora.quant import COMPUTE_DTYPE, SCRATCH

PARTS = ("quarter", "allocator", "scaling", "retained", "full", "blocks", "bf16")
TYPICAL = dict(text=42, speech=51, reference=51)


def measure(net, device, *, text, speech, reference, batch=1, patches=128, steps=3, count=True, empty=False):
    """Time and memory of `steps` training steps, then one more step counted tensor by tensor."""
    model, trainable = net
    width = model.config.lm_config.hidden_size
    items = [
        (random_utterance(speech, text, width), random_utterance(reference, text, width) if reference else None)
        for _ in range(batch)
    ]
    marks = torch.randn(4, width).mul_(0.02).to(COMPUTE_DTYPE)
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-4, weight_decay=0.01)

    def step(meter=None):
        training_step(model, trainable, optimizer, items, marks, patches=patches, meter=meter)
        device.finish()
        if empty:
            device.empty()

    step()
    device.clean()
    result = dict(between_steps=device.live() / GIB, swap_before=swap_used(), seconds_all=[], after_step=[])
    with Sampler(device) as peak:
        for _ in range(steps):
            began = time.perf_counter()
            step()
            result["seconds_all"].append(time.perf_counter() - began)
            result["after_step"].append(device.reserved() / GIB)
    result.update(
        seconds=statistics.median(result["seconds_all"]),
        reserved=max(peak.reserved, *result["after_step"]),
        footprint=max(peak.footprint, footprint()),
        swap=swap_used(),
    )
    if count:
        device.clean()
        with watch(model, trainable, optimizer, device=device.name, poll=device.live) as meter:
            step(meter)
        result.update(
            live=meter.polled_peak / GIB,
            counted=meter.peak / GIB,
            counted_at={k: v if k == "where" else v / GIB for k, v in meter.at_peak.items()},
            operators=meter.events,
            backward_operators=sum(w.startswith("backward") for w, *_ in meter.timeline),
        )
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    device.clean()
    return result


def shallow(config, divide):
    """The same network with fewer layers."""
    config = config.model_copy(deep=True)
    config.lm_config.num_hidden_layers //= divide
    config.residual_lm_num_layers //= divide
    config.dit_config.num_layers //= divide
    return config


def main():
    if len(sys.argv) < 3 or "--help" in sys.argv:
        sys.exit(__doc__)
    model_dir, out, *parts = sys.argv[1:]
    parts = parts or list(PARTS)
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise SystemExit(f"unknown part: {', '.join(sorted(unknown))}")
    device = Device()
    official = read_config(model_dir)
    read = CheckpointReader(model_dir)
    path = Path(out)
    results = json.loads(path.read_text()) if path.exists() else {}
    results["machine"] = device.description()

    def load(config, **options):
        SCRATCH.clear()
        device.clean()
        began = time.perf_counter()
        torch.manual_seed(7)
        with Sampler(device) as peak:
            net = build(config, read, device.name, **options)
            net[0].train()
            device.finish()
        name = ", ".join(f"{k}={v if isinstance(v, str) else '+'.join(v)}" for k, v in options.items())
        results.setdefault("loading", {})[f"{config.lm_config.num_hidden_layers} layers, {name}"] = dict(
            seconds=time.perf_counter() - began,
            live=device.live() / GIB,
            peak_reserved=peak.reserved,
            peak_footprint=peak.footprint,
        )
        print(f"loaded {name} in {time.perf_counter() - began:.1f} s, {device.live() / GIB:.2f} GiB live", flush=True)
        return net

    def record(part, name, net, config, *, recompute=True, wait=False, storage="int8", blocks=BLOCKS, **options):
        manage_layers(net[0], recompute=recompute, wait=wait)
        shape = {**TYPICAL, **{k: v for k, v in options.items() if k in ("text", "speech", "reference", "batch", "patches")}}
        how = {k: v for k, v in options.items() if k in ("steps", "count", "empty")}
        predicted = simulate(config, storage=storage, recompute=recompute, train_blocks=blocks, **shape).peak / GIB
        case = dict(
            settings=dict(storage=storage, recompute=recompute, wait_per_layer=wait, blocks=list(blocks), **shape, **how),
            predicted=predicted,
        )
        try:
            case.update(measure(net, device, **shape, **how))
            print(
                f"{part:9s} {name:34s} predicted {predicted:.2f}  live {case.get('live', 0):.2f}  "
                f"reserved {case['reserved']:.2f}  footprint {case['footprint']:.2f}  {case['seconds']:.2f} s",
                flush=True,
            )
        except RuntimeError as error:
            case["failed"] = str(error).splitlines()[0]
            print(f"{part:9s} {name:34s} predicted {predicted:.2f}  FAILED: {case['failed']}", flush=True)
            for p in net[1].values():
                p.grad = None
            device.clean()
        results.setdefault(part, {})[name] = case
        path.write_text(json.dumps(results, indent=1))

    if "quarter" in parts:
        config = shallow(official, 4)
        for storage in ("bf16", "int8-retained", "int8"):
            net = load(config, storage=storage)
            for recompute in (False, True):
                name = f"{storage}, {'recompute' if recompute else 'store'}"
                record("quarter", name, net, config, storage=storage, recompute=recompute)
            del net
    full = load(official, storage="int8") if {"full", "allocator", "scaling"} & set(parts) else None
    if "allocator" in parts:
        limits = f"watermarks {results['machine']['low_watermark']}/{results['machine']['high_watermark']}"
        record("allocator", f"{limits}, keep the cache", full, official, steps=4)
        record("allocator", f"{limits}, empty it every step", full, official, steps=4, empty=True)
        record("allocator", f"{limits}, wait at every layer", full, official, steps=4, wait=True)
    if "scaling" in parts:
        for total in (64, 128, 256, 512):
            text = total * 3 // 10
            speech = (total - text - 4) // 2
            record("scaling", f"length {total}", full, official, steps=2, empty=True,
                   text=text, speech=speech, reference=total - text - 4 - speech)
        for patches in (32, 256, 512):
            record("scaling", f"patches {patches}", full, official, steps=2, empty=True, patches=patches)
        for batch in (2, 4):
            record("scaling", f"batch {batch}", full, official, steps=2, empty=True, batch=batch)
    if "full" in parts:
        record("full", "int8, store", full, official, recompute=False, steps=2, empty=True)
    full = None
    if "retained" in parts:
        net = load(official, storage="int8-retained")
        record("retained", "int8-retained, recompute", net, official, storage="int8-retained", empty=True)
        del net
    if "blocks" in parts:
        for blocks in (("residual_lm", "feat_decoder"), ("feat_decoder",)):
            net = load(official, storage="int8", train_blocks=blocks)
            record("blocks", " + ".join(blocks), net, official, blocks=blocks, empty=True)
            del net
    if "bf16" in parts:
        net = load(official, storage="bf16")
        record("bf16", "bf16, recompute", net, official, storage="bf16", steps=2, empty=True)
        del net


if __name__ == "__main__":
    main()
