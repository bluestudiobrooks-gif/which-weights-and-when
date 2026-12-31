"""Frozen linear layers stored in 8 bits, with an optional trainable low-rank update.

Storage.  Each row of a weight matrix W is cut into groups of GROUP consecutive
values.  A group keeps one scale s = max|w| / 127, in bfloat16, and the integers
q = round(w / s).  That is 1 + 2/GROUP bytes per weight instead of 2.

Use.  A matrix is expanded to bfloat16 only while it is being multiplied, into a
buffer shared by every layer whose matrix has the same shape.  Two facts make
the sharing safe:

* The backward pass of y = x W^T with respect to x needs W, but neither x nor y.
  `_FrozenMatMul` therefore keeps references to (q, s) and expands them again.
  With ordinary operators, autograd would keep the expanded copy of every matrix
  alive until the backward pass, and storing weights in 8 bits would save nothing
  while training (`storage="int8-retained"` reproduces that behaviour).
* A device stream runs kernels in the order in which they were issued, so a later
  expansion cannot overwrite a matrix that an earlier product is still reading.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

GROUP = 64
COMPUTE_DTYPE = torch.bfloat16
STORAGE_MODES = ("int8", "int8-retained", "bf16")


def quantize(weight: torch.Tensor, group: int = GROUP) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (q, scale): int8 values of the same shape and one bfloat16 scale per group."""
    rows, cols = weight.shape
    grouped = weight.float().view(rows, -1, group)
    scale = grouped.abs().amax(-1).clamp_min(1e-8) / 127
    q = torch.round(grouped / scale[..., None]).clamp(-127, 127).to(torch.int8)
    return q.view(rows, cols), scale.to(COMPUTE_DTYPE)


@torch.no_grad()
def expand(q: torch.Tensor, scale: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Rebuild the bfloat16 matrix, in `out` if given."""
    if out is None:
        out = torch.empty(q.shape, dtype=COMPUTE_DTYPE, device=q.device)
    out.copy_(q)
    out.view(q.shape[0], scale.shape[1], -1).mul_(scale[..., None])
    return out


class ScratchPool:
    """One expansion buffer per matrix shape and device."""

    def __init__(self) -> None:
        self.buffers: dict[tuple, torch.Tensor] = {}

    def expand(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        key = (*q.shape, q.device)
        if key not in self.buffers:
            self.buffers[key] = torch.empty(q.shape, dtype=COMPUTE_DTYPE, device=q.device)
        return expand(q, scale, self.buffers[key])

    def bytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers.values())

    def clear(self) -> None:
        self.buffers.clear()


SCRATCH = ScratchPool()


class _FrozenMatMul(torch.autograd.Function):
    """y = x W^T for a frozen W held as (q, scale).  Saves no tensor for the backward pass."""

    @staticmethod
    def forward(ctx, x, q, scale):
        ctx.q, ctx.scale = q, scale
        return torch.matmul(x, SCRATCH.expand(q, scale).t())

    @staticmethod
    def backward(ctx, grad):
        return torch.matmul(grad, SCRATCH.expand(ctx.q, ctx.scale)), None, None


class FrozenLinear(nn.Module):
    """A linear layer whose weight never changes, plus an optional trainable update.

    output = x W^T + b + (alpha / rank) (x A^T) B^T

    A and B are kept in float32, because the optimizer's steps are too small for
    bfloat16, and are cast to the type of x when they are used.
    """

    def __init__(self, weight, bias=None, *, rank=0, alpha=32.0, storage="int8", device="cpu"):
        super().__init__()
        if storage not in STORAGE_MODES:
            raise ValueError(f"storage must be one of {STORAGE_MODES}, not {storage!r}")
        rows, cols = weight.shape
        self.storage = storage if cols % GROUP == 0 else "bf16"
        self.rank = rank
        self.strength = alpha / rank if rank else 0.0
        if self.storage == "bf16":
            self.register_buffer("weight", weight.to(COMPUTE_DTYPE).to(device), persistent=False)
        else:
            q, scale = quantize(weight)
            self.register_buffer("q", q.to(device), persistent=False)
            self.register_buffer("scale", scale.to(device), persistent=False)
        self.register_buffer(
            "bias", None if bias is None else bias.to(COMPUTE_DTYPE).to(device), persistent=False
        )
        if rank:
            a = torch.empty(rank, cols, device=weight.device if weight.is_meta else "cpu")
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.lora_A = nn.Parameter(a.to(device))
            self.lora_B = nn.Parameter(torch.zeros(rows, rank, device=device))

    def forward(self, x):
        if self.storage == "bf16":
            y = F.linear(x, self.weight)
        elif self.storage == "int8-retained":
            y = F.linear(x, expand(self.q, self.scale))
        elif x.requires_grad:
            y = _FrozenMatMul.apply(x, self.q, self.scale)
        else:
            y = torch.matmul(x, SCRATCH.expand(self.q, self.scale).t())
        if self.bias is not None:
            y = y + self.bias
        if self.rank and self.strength:
            low = F.linear(x, self.lora_A.to(x.dtype))
            y = y + F.linear(low, self.lora_B.to(x.dtype)) * self.strength
        return y

    def frozen_bytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers())
