"""Look shared by every figure.  Figures are SVG with real text."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib-lowmem"))

import matplotlib as mpl

mpl.use("svg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
GIB = 2**30
WIDTH = 6.5  # inches: the text width of the paper

INK, GREY, FAINT, GRID = "#1f2430", "#5c616b", "#9aa0ab", "#e4e6eb"
# One colour per role of memory, in the order in which they are stacked.
ROLES = {
    "frozen": ("Frozen weights", "#257de0"),
    "learned": ("LoRA, gradients and AdamW", "#f2a600"),
    "scratch": ("Expansion buffers", "#00b894"),
    "kept": ("Kept for the backward pass", "#f47230"),
    "working": ("Layer at work", "#6a4ce2"),
}
# One colour per design, with a second cue (line style) for the ones that store activations.
DESIGNS = {
    "int8-retained, store": ("8 bits, copies retained, store", "#f47230", (0, (1, 1.6))),
    "bf16, store": ("bf16, store", "#5c616b", (0, (5, 2))),
    "int8, store": ("8 bits, store", "#00b894", (0, (5, 2))),
    "bf16, recompute": ("bf16, recompute", "#5c616b", "-"),
    "int8, recompute": ("8 bits, recompute", "#257de0", "-"),
}
BLOCK_COLOURS = {"base_lm": "#257de0", "residual_lm": "#00b894", "feat_decoder": "#f2a600"}
BLOCK_NAMES = {"base_lm": "Language model", "residual_lm": "Residual model", "feat_decoder": "Diffusion decoder"}

mpl.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 7.6,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 6,
        "axes.labelsize": 7.6,
        "axes.labelcolor": GREY,
        "axes.edgecolor": "#b9bdc7",
        "axes.linewidth": 0.6,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.major.size": 2.4,
        "ytick.major.size": 0,
        "xtick.major.width": 0.5,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 7.4,
        "lines.linewidth": 1.5,
        "figure.facecolor": "white",
        "svg.fonttype": "none",
        "svg.hashsalt": "lowmem",
    }
)


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def available(name):
    return (RESULTS / f"{name}.json").exists()


def save(figure, name):
    path = HERE / f"{name}.svg"
    figure.savefig(path, metadata={"Date": None})
    text = path.read_text(encoding="utf-8")  # a hundredth of a point is precise enough for print
    text = re.sub(r"(?<![#\w.])-?\d+\.\d{3,}", lambda m: f"{float(m.group()):.2f}".rstrip("0").rstrip("."), text)
    path.write_text(text, encoding="utf-8")
    preview = os.environ.get("PREVIEW")
    if preview:
        figure.savefig(Path(preview) / f"{name}.png", dpi=170)
    plt.close(figure)
    print(name)
