"""Do the memory savings change the gradient?

    python experiments/check_exactness.py MODEL_DIR results/exactness.json [cache.pt]

The gradient of every LoRA matrix is computed with the same input and the same random
draws, and compared between

    repeat               the same settings twice: is the device deterministic?
    recompute vs store   same arithmetic, different memory plan
    int8 vs bf16         the frozen weights are slightly different
    ... vs float32       on networks with 1/4 and 1/2 of the layers, which fit in float32
    other draws          the same recordings with other noise: how much a gradient varies anyway

B starts at zero, and then the gradient of A is zero too; here B is filled with small
random numbers so that both have one.  Without `cache.pt` the inputs are random numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

from device import Device  # sets the allocator limits first

import torch

from lowmem_lora.frontend import load_cache
from lowmem_lora.memory import random_utterance
from lowmem_lora.network import BLOCKS, CheckpointReader, build, in_float32, manage_layers, read_config
from lowmem_lora.objective import losses
from lowmem_lora.quant import COMPUTE_DTYPE, SCRATCH
from measure_memory import shallow

B_SPREAD = 1e-3


def gradients(net, device, examples, marks, *, recompute, patches=64, draw=100):
    """Sum of the gradients over the examples, on the CPU, and the losses."""
    model, trainable = net
    manage_layers(model, recompute=recompute)
    model.train()
    values = []
    for i, example in enumerate(examples):
        torch.manual_seed(draw + i)
        flow, stop = losses(model, [example], marks, patches=patches)
        (flow + stop).backward()
        device.finish()
        values.append([float(flow.detach()), float(stop.detach())])
    result = {k: p.grad.detach().float().cpu() for k, p in trainable.items()}
    for p in trainable.values():
        p.grad = None
    device.clean()
    return result, values


def compare(ours, reference):
    """Relative distance and cosine between two gradients, in total and by block."""
    (g, losses_g), (r, losses_r) = ours, reference

    def distance(keys):
        dot = sum(float((g[k].double() * r[k].double()).sum()) for k in keys)
        gg = sum(float(g[k].double().square().sum()) for k in keys)
        rr = sum(float(r[k].double().square().sum()) for k in keys)
        dd = sum(float((g[k].double() - r[k].double()).square().sum()) for k in keys)
        return dict(relative_distance=(dd / rr) ** 0.5, cosine=dot / (gg * rr) ** 0.5)

    by_matrix = sorted(distance([k])["relative_distance"] for k in g)
    return dict(
        distance(list(g)),
        identical=all(torch.equal(g[k], r[k]) for k in g),
        largest_difference=max(float((g[k] - r[k]).abs().max()) for k in g),
        median_matrix=by_matrix[len(by_matrix) // 2],
        worst_matrix=by_matrix[-1],
        by_block={b: distance([k for k in g if k.startswith(b)]) for b in BLOCKS},
        losses=losses_g,
        reference_losses=losses_r,
    )


def main():
    if len(sys.argv) < 3 or "--help" in sys.argv:
        sys.exit(__doc__)
    model_dir, out, *cache = sys.argv[1:]
    device, config, read = Device(), read_config(model_dir), CheckpointReader(model_dir)
    if cache:
        marks, recordings = load_cache(cache[0])
        chosen = [r for r in recordings if not r.held_out and r.reference][:4]
        examples = [(r.features, chosen[i - 1].features if i % 2 else None) for i, r in enumerate(chosen)]
    else:
        torch.manual_seed(1)
        width = config.lm_config.hidden_size
        marks = torch.randn(4, width).mul_(0.02).to(COMPUTE_DTYPE)
        examples = [(random_utterance(51, 42, width), random_utterance(51, 42, width) if i % 2 else None) for i in range(4)]

    def load(which, storage):
        SCRATCH.clear()
        device.clean()
        torch.manual_seed(7)
        net = build(which, read, device.name, storage=storage)
        generator = torch.Generator().manual_seed(8)
        with torch.no_grad():
            for name, p in net[1].items():
                if name.endswith("lora_B"):
                    p.copy_(torch.randn(p.shape, generator=generator) * B_SPREAD)
        return net

    results = dict(machine=device.description(), inputs="recordings" if cache else "random numbers")

    def record(name, ours, reference):
        results[name] = compare(ours, reference)
        Path(out).write_text(json.dumps(results, indent=1))
        r = results[name]
        print(f"{name:40s} distance {r['relative_distance']:.2e}  cosine {r['cosine']:.6f}  identical {r['identical']}", flush=True)

    for part in (4, 2):
        smaller = shallow(config, part)
        net = load(smaller, "bf16")
        in_float32(net[0])
        reference = gradients(net, device, examples, marks, recompute=True)
        del net
        for storage in ("bf16", "int8"):
            net = load(smaller, storage)
            record(f"1/{part} of the layers, {storage} vs float32", gradients(net, device, examples, marks, recompute=True), reference)
            del net

    net = load(config, "int8")
    kept = gradients(net, device, examples, marks, recompute=False)
    record("int8, repeat", gradients(net, device, examples, marks, recompute=False), kept)
    ours = gradients(net, device, examples, marks, recompute=True)
    record("int8, recompute vs store", ours, kept)
    record("int8, other draws", gradients(net, device, examples, marks, recompute=True, draw=200), ours)
    del net, kept
    net = load(config, "bf16")
    record("int8 vs bf16", ours, gradients(net, device, examples, marks, recompute=True))


if __name__ == "__main__":
    main()
