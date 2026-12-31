"""Figures that macOS and the Apple GPU allocator give about this process.

Importing this module sets the limits of the allocator, so it must come before torch.
The environment variable WATERMARKS chooses them:

    (not set)  low 0.15 and high 0.45, the limits recommended in the paper
    default    those of PyTorch: low 1.4 and high 1.7
    fraction   only the high one, with torch.mps.set_per_process_memory_fraction(FRACTION),
               where FRACTION is another environment variable (0.5 if it is not set)

The variables of PyTorch, PYTORCH_MPS_{LOW,HIGH}_WATERMARK_RATIO, take precedence over the first.
"""
from __future__ import annotations

import ctypes
import gc
import os
import platform
import threading
import time

LIMITS = os.environ.get("WATERMARKS", "recommended")
if LIMITS == "recommended":
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.15")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.45")
elif LIMITS not in ("default", "fraction"):
    raise SystemExit(f"WATERMARKS={LIMITS} is not one of: default, fraction")

import torch

FRACTION = os.environ.get("FRACTION", "0.5")
if LIMITS == "fraction" and torch.backends.mps.is_available():
    torch.mps.set_per_process_memory_fraction(float(FRACTION))

GIB = 2**30
_libc = ctypes.CDLL(None)


def footprint() -> float:
    """GiB that macOS charges to this process (what Activity Monitor shows)."""
    info = (ctypes.c_uint64 * 12)()
    return info[9] / GIB if _libc.proc_pid_rusage(os.getpid(), 0, info) == 0 else float("nan")


def swap_used() -> float:
    """GiB of swap in use in the whole machine."""
    usage, size = (ctypes.c_uint64 * 4)(), ctypes.c_size_t(32)
    ok = _libc.sysctlbyname(b"vm.swapusage", usage, ctypes.byref(size), None, 0) == 0
    return usage[2] / GIB if ok else float("nan")


class Device:
    """Live bytes (tensors), reserved bytes (allocator) and ways to clean up."""

    def __init__(self):
        cpu = os.environ.get("DEVICE") == "cpu" or not torch.backends.mps.is_available()
        self.name = "cpu" if cpu else "mps"

    def live(self):
        return torch.mps.current_allocated_memory() if self.name == "mps" else 0

    def reserved(self):
        return torch.mps.driver_allocated_memory() if self.name == "mps" else 0

    def finish(self):
        if self.name == "mps":
            torch.mps.synchronize()

    def empty(self):
        if self.name == "mps":
            torch.mps.empty_cache()

    def clean(self):
        self.finish()
        gc.collect()
        self.empty()

    def description(self):
        apple = self.name == "mps"
        return dict(
            torch=torch.__version__,
            system=platform.platform(),
            device=self.name,
            recommended_max=torch.mps.recommended_max_memory() / GIB if apple else None,
            low_watermark=os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO", "1.4"),
            high_watermark=FRACTION if LIMITS == "fraction" else os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.7"),
        )


class Sampler(threading.Thread):
    """Peaks of reserved memory and of the process footprint while a block of code runs."""

    def __init__(self, device: Device, period: float = 0.005):
        super().__init__(daemon=True)
        self.device, self.period, self.done = device, period, threading.Event()
        self.reserved = self.footprint = 0.0

    def run(self):
        while not self.done.is_set():
            self.reserved = max(self.reserved, self.device.reserved() / GIB)
            self.footprint = max(self.footprint, footprint())
            time.sleep(self.period)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.join()
