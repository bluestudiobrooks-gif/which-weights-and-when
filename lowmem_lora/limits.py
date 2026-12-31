"""Settings of the two allocators, chosen before PyTorch starts.

The limits of PyTorch's allocator on Apple GPUs are fractions of the memory that macOS recommends
for the GPU, which you can read with `torch.mps.recommended_max_memory()`.

low    Below the size of the frozen weights, so that the allocator stops taking blocks of 1 GiB.
high   Fail with an error, instead of filling the swap, if the job outgrows its share.
"""
import os
import sys

GIB = 2**30


def physical_memory() -> float:
    """Memory of this computer in GiB."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GIB


def recommended_limits(memory: float) -> tuple[float, float]:
    """(low, high) for a computer with `memory` GiB.

    Those of 16 GB were measured there.  Those of 8 GB were tried on a computer of 16 GB, with
    the same limits in bytes that they give on one of 8.
    """
    return (0.25, 0.80) if memory < 12 else (0.15, 0.45)


def set_limits() -> None:
    """Set the two limits, unless they are already in the environment.  Other systems do not use them."""
    if sys.platform != "darwin":
        return
    low, high = recommended_limits(physical_memory())
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", str(low))
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", str(high))


def return_freed_memory() -> None:
    """Start Python again, asking the allocator of macOS to give back each large block when it is freed.

    By default it keeps them for later: more than 1 GiB after reading a recording and decoding a
    take on the CPU.  The variable is only read when a program starts, so call this first of all.
    Apple does not document it.  We measured its effect on macOS 27; where a system does not know
    it, the program uses more memory and nothing else changes.
    """
    if sys.platform == "darwin" and "MallocLargeCache" not in os.environ:
        os.environ["MallocLargeCache"] = "0"
        os.execv(sys.executable, sys.orig_argv)
