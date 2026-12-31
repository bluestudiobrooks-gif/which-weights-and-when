"""How far the 8-bit weights are from the released ones, matrix by matrix.

    python experiments/quantization_error.py MODEL_DIR results/quantization.json

Reads one matrix at a time and needs no GPU.  For every matrix that the paper keeps in
8 bits it gives |W - W'| / |W| (Frobenius norms), where W' is what the products use, and
checks the bound of Appendix A on every weight.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lowmem_lora.network import BLOCKS, CheckpointReader, architecture, build, shapes_only
from lowmem_lora.quant import GROUP, FrozenLinear, expand, quantize

U = 2.0**-8  # largest relative error of rounding to bfloat16


def main():
    if len(sys.argv) < 3 or "--help" in sys.argv:
        sys.exit(__doc__)
    model_dir, out = sys.argv[1:]
    read = CheckpointReader(model_dir)
    skeleton, _ = build(architecture(), shapes_only, "meta")
    rows, over, weights, zero_groups, squared, total = [], 0, 0, 0, 0.0, 0.0
    for block in BLOCKS:
        for name, module in getattr(skeleton, block).named_modules():
            if not isinstance(module, FrozenLinear) or module.storage != "int8":
                continue
            full = f"{block}.{name}"
            w = read(f"{full}.weight", module.q).float()
            q, scale = quantize(w)
            difference = (w - expand(q, scale).float()).abs()
            step = w.view(len(w), -1, GROUP).abs().amax(-1) / 127
            step = step.repeat_interleave(GROUP, dim=1)
            bound = step / 2 + (2 * U + U * U) * q.float().abs() * step
            over += int((difference > bound * (1 + 1e-6)).sum())
            zero_groups += int((step == 0).sum()) // GROUP
            weights += w.numel()
            a, b = float(difference.double().square().sum()), float(w.double().square().sum())
            squared, total = squared + a, total + b
            rows.append(dict(matrix=full, relative_error=(a / b) ** 0.5))
    errors = [r["relative_error"] for r in rows]
    result = dict(
        about="Relative Frobenius error of the matrices kept in 8 bits.",
        group=GROUP,
        matrices=len(rows),
        weights=weights,
        median=statistics.median(errors),
        largest=max(errors),
        largest_in=max(rows, key=lambda r: r["relative_error"])["matrix"],
        smallest=min(errors),
        all_together=(squared / total) ** 0.5,
        weights_over_the_bound=over,
        groups_of_zeros=zero_groups,
        by_block={b: statistics.median(r["relative_error"] for r in rows if r["matrix"].startswith(b)) for b in BLOCKS},
    )
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
