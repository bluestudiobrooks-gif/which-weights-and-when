"""Two details of PyTorch on Apple GPUs that the paper relies on, checked with small tensors.

    python experiments/small_checks.py results/small_checks.json

saved      What does the backward pass of a product with a frozen matrix keep?  Its input is
           not needed, but on an Apple GPU `linear` keeps it anyway.
repeated   Is the gradient of an indexing operation the same every time, when an index
           appears more than once?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

DRAWS, REPETITIONS = 5, 40
OPERATIONS = {"x[index]": lambda x, i: x[i], "x.index_select(0, index)": lambda x, i: x.index_select(0, i)}


def saved(device):
    x = torch.randn(4, 8, device=device, requires_grad=True)
    frozen = torch.randn(3, 8, device=device)
    result = {}
    for name, y in (("linear(x, w)", F.linear(x, frozen)), ("x @ w.T", x @ frozen.T)):
        node = y.grad_fn
        kept = [getattr(node, a) for a in dir(node) if a.startswith("_saved")]
        shapes = [tuple(k.shape) for k in kept if torch.is_tensor(k)]
        result[name] = dict(node=type(node).__name__, keeps_input=(4, 8) in shapes, keeps_weight=(3, 8) in shapes or (8, 3) in shapes)
    return result


def repeated(device, operation):
    """How often a repetition of the same backward pass gives other bits than the first one."""
    different = 0
    for seed in range(DRAWS):
        torch.manual_seed(seed)
        values = torch.randn(160, 2048, dtype=torch.bfloat16)
        gradient = torch.randn(128, 2048, dtype=torch.bfloat16).to(device)
        index = torch.randint(0, 160, (128,)).to(device)
        first = None
        for _ in range(REPETITIONS):
            x = values.clone().to(device).requires_grad_(True)
            operation(x, index).backward(gradient)
            result = x.grad.cpu()
            if first is None:
                first = result
            different += not torch.equal(first, result)
    return dict(repetitions=DRAWS * (REPETITIONS - 1), different=different)


def main():
    if len(sys.argv) < 2 or "--help" in sys.argv:
        sys.exit(__doc__)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    results = dict(
        torch=torch.__version__,
        saved={d: saved(d) for d in devices},
        repeated={d: {name: repeated(d, f) for name, f in OPERATIONS.items()} for d in devices},
    )
    Path(sys.argv[1]).write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
