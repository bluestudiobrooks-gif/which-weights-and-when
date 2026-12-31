"""Draw the figures of the paper from the files in results/.

    python figures/make_figures.py [name ...]

Set PREVIEW=folder to get PNG copies too.
"""
from __future__ import annotations

import sys

import numpy as np
from matplotlib.patches import Rectangle

from style import *


def role_bytes(row_or_table):
    """Merge the simulator's kinds into the five roles that are drawn."""
    t = row_or_table
    return {
        "frozen": np.asarray(t["frozen"]) / GIB,
        "learned": (np.asarray(t["trainable"]) + np.asarray(t["gradients"]) + np.asarray(t["optimizer"])) / GIB,
        "scratch": np.asarray(t["scratch"]) / GIB,
        "kept": np.asarray(t["kept"]) / GIB,
        "working": np.asarray(t["working"]) / GIB,
    }


def plan():
    """What is in memory, and what is being used, from the preparation of the data to the update."""
    data = load("memory_simulated")
    census, table = data["census"], data["timeline"]["int8, recompute"]
    where = table["where"]
    once = census["computed once"]
    million = lambda n: f"{n / 1e6:,.0f} M" if n >= 1e7 else f"{n / 1e6:.1f} M"

    # Horizontal axis: a stretch for the preparation, then the operators of one training step.
    left, begin, end = 0.0, 21.0, 100.0
    x = begin + (end - begin) * np.arange(len(where) + 1) / len(where)

    def stretch(phase, block):
        inside = [i for i, w in enumerate(where) if w.startswith(f"{phase}:{block}")]
        return x[inside[0]], x[inside[-1] + 1]

    blocks = ("base_lm", "residual_lm", "feat_decoder")
    use = {b: [stretch("forward", b), stretch("backward", b)] for b in blocks}
    update = x[next(i for i, w in enumerate(where) if w == "update")]
    backward = x[next(i for i, w in enumerate(where) if w.startswith("backward"))]
    everywhere = [(use["base_lm"][0][0], use["feat_decoder"][0][1]), (use["feat_decoder"][1][0], use["base_lm"][1][1])]
    params = {b: census[b]["in_8_bits"] + census[b]["in_bf16"] for b in (*blocks, "projections")}
    lora = sum(census[b]["trainable"] for b in blocks)
    size = {b: census[b]["frozen_bytes"] / GIB for b in params}
    series = {k: np.asarray(table[k]) / GIB for k in ("gradients", "kept", "working", "scratch")}
    F, L, S, K, W = (ROLES[r][1] for r in ("frozen", "learned", "scratch", "kept", "working"))
    rows = [
        # name, detail, bytes, colour, resident stretch, stretches in use (or a series)
        ("Audio codec", f"{million(once['codec'])}, on the CPU", None, FAINT, None, [(left, 17)]),
        ("Local encoder", f"{million(once['local_encoder'])}, on the CPU", None, FAINT, None, [(left, 17)]),
        ("Text embedding", f"{million(once['text_embedding'])}, on the CPU", None, FAINT, None, [(left, 17)]),
        ("Language model", f"{million(params['base_lm'])}, 8 bits", size["base_lm"], F, (begin, end), use["base_lm"]),
        ("Residual model", f"{million(params['residual_lm'])}, 8 bits", size["residual_lm"], F, (begin, end), use["residual_lm"]),
        ("Diffusion decoder", f"{million(params['feat_decoder'])}, 8 bits", size["feat_decoder"], F, (begin, end), use["feat_decoder"]),
        ("Projections", f"{million(params['projections'])}, bf16", size["projections"], F, (begin, end), [(use["base_lm"][0][1] - 0.5, use["base_lm"][0][1] + 0.7), (use["residual_lm"][0][1] - 0.5, use["residual_lm"][0][1] + 0.7), (use["residual_lm"][1][0] - 1.2, use["residual_lm"][1][0]), (use["base_lm"][1][0] - 1.2, use["base_lm"][1][0])]),
        ("Expansion buffers", "matrix in use, bf16", float(series["scratch"].max()), S, (begin, end), everywhere),
        ("LoRA", f"{million(lora)}, float32", 4 * lora / GIB, L, (begin, end), everywhere + [(update, end)]),
        ("AdamW moments", "float32", 8 * lora / GIB, L, (begin, end), [(update, end)]),
        ("Gradients", "float32", float(series["gradients"].max()), L, None, "gradients"),
        ("Layer inputs", "bf16", float(series["kept"].max()), K, None, "kept"),
        ("Layer at work", "bf16", float(series["working"].max()), W, None, "working"),
    ]
    figure, axis = plt.subplots(figsize=(WIDTH, 3.55))
    figure.subplots_adjust(left=0.285, right=0.92, top=0.895, bottom=0.03)
    axis.grid(False)
    axis.set_xlim(left, end)
    axis.set_ylim(len(rows) - 0.4, -0.6)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.spines["bottom"].set_visible(False)
    half = 0.33
    for y, (name, detail, amount, colour, resident, used) in enumerate(rows):
        axis.text(-44.5, y, name, va="center", fontsize=7.6, fontweight="bold", clip_on=False)
        axis.text(-1.2, y, detail, va="center", ha="right", fontsize=7, color=GREY, clip_on=False)
        if resident:
            axis.add_patch(Rectangle((resident[0], y - half), resident[1] - resident[0], 2 * half, color=colour, alpha=0.2, linewidth=0))
        if isinstance(used, str):
            values = series[used] / series[used].max()
            middle = (x[:-1] + x[1:]) / 2
            axis.fill_between(middle, y + half, y + half - 2 * half * values, color=colour, linewidth=0)
            axis.plot([begin, end], [y + half] * 2, color=colour, linewidth=0.5)
        else:
            for a, b in used:
                axis.add_patch(Rectangle((a, y - half), b - a, 2 * half, color=colour, linewidth=0))
        axis.text(end + 11, y, f"{amount:.2f} GiB" if amount else "0", va="center", ha="right", fontsize=7.2, clip_on=False)
    axis.text(end + 11, -0.88, "GPU\nmemory", ha="right", va="bottom", fontsize=7.2, clip_on=False, linespacing=1.05)
    for y, opacity, text in ((9.2, 1, "in use"), (10.2, 0.2, "waiting")):
        axis.add_patch(Rectangle((left, y - half), 4.6, 2 * half, color=F, alpha=opacity, linewidth=0))
        axis.text(left + 6, y, text, va="center", fontsize=7.2)
    for a, b, text in ((left, 17, "Once, before\ntraining"), (begin, backward, "Forward pass"), (backward, update, "Backward pass, layers recomputed"), (update, end, "Update")):
        axis.plot([a + 0.3, b - 0.3], [-0.72] * 2, color=GREY, linewidth=0.8, clip_on=False)
        axis.text((a + b) / 2 if text != "Update" else b, -0.88, text, ha="center" if text != "Update" else "right", va="bottom", fontsize=7.2, color=INK, clip_on=False, linespacing=1.05)
    for value in (backward, update):
        axis.plot([value] * 2, [-0.72, len(rows) - 0.5], color=INK, linewidth=0.5, linestyle=(0, (2, 2)))
    save(figure, "plan")


def timeline():
    """Live memory along one training step, for the six designs."""
    data = load("memory_simulated")
    rows = [("store", "Activations stored"), ("recompute", "Activations recomputed")]
    columns = [("bf16", "Weights in bf16"), ("int8-retained", "8 bits, expanded copies retained"), ("int8", "8 bits, expanded copies dropped")]
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.75), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.995, top=0.875, bottom=0.085, hspace=0.3, wspace=0.06)
    for i, (retention, _) in enumerate(rows):
        for j, (storage, title) in enumerate(columns):
            axis = axes[i, j]
            table = data["timeline"][f"{storage}, {retention}"]
            layers = role_bytes(table)
            where = table["where"]
            x = np.linspace(0, 100, len(where))
            axis.stackplot(x, *layers.values(), colors=[ROLES[r][1] for r in layers], linewidth=0)
            total = sum(layers.values())
            peak = data["designs"][f"{storage}, {retention}"]["peak"] / GIB
            top = int(np.argmax(total))
            axis.annotate(
                f"{peak:.2f}", (x[top], total[top]), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold",
            )
            for phase in ("backward", "update"):
                start = next(k for k, w in enumerate(where) if w.startswith(phase))
                axis.axvline(x[start], color=INK, linewidth=0.5, linestyle=(0, (2, 2)))
            if i == 0:
                axis.set_title(title)
            axis.set_ylim(0, 8.4)
            axis.set_xlim(0, 100)
            axis.set_xticks([])
            axis.spines["bottom"].set_visible(True)
            starts = [0] + [x[next(k for k, w in enumerate(where) if w.startswith(p))] for p in ("backward", "update")] + [100]
            for name, a, b in zip(("forward", "backward", "update"), starts, starts[1:]):
                axis.text((a + b) / 2 if name != "update" else 100, -0.28, name, ha="center" if name != "update" else "right", va="top", fontsize=7, color=GREY)
        axes[i, 0].set_ylabel(f"{rows[i][1]}\nLive memory (GiB)")
    handles = [Rectangle((0, 0), 1, 1, color=c) for _, c in ROLES.values()]
    figure.legend(handles, [n for n, _ in ROLES.values()], loc="upper left", bbox_to_anchor=(0.066, 1.0), ncol=5, handlelength=0.9, handleheight=0.9, columnspacing=1.3, handletextpad=0.5)
    save(figure, "timeline")


def scaling():
    """Peak live memory against the three sizes that the user chooses."""
    data = load("memory_simulated")
    measured = load("memory_recommended_limits").get("scaling", {}) if available("memory_recommended_limits") else {}
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), sharey=True)
    figure.subplots_adjust(left=0.065, right=0.995, top=0.79, bottom=0.17, wspace=0.07)
    panels = [
        ("length", "length", "Sequence length (positions)"),
        ("patches", "patches", "Diffusion examples per utterance"),
        ("batch", "batch", "Utterances in one batch"),
    ]
    for axis, (key, prefix, label) in zip(axes, panels):
        for design, (name, colour, dash) in DESIGNS.items():
            points = {int(k): v / GIB for k, v in data[key][design].items()}
            axis.plot(list(points), list(points.values()), color=colour, linestyle=dash, linewidth=2 if design == "int8, recompute" else 1.4, label=name)
        dots = {int(k.split()[1]): v["live"] for k, v in measured.items() if k.startswith(prefix) and "live" in v}
        if dots:
            axis.plot(list(dots), list(dots.values()), "o", markersize=4.6, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.1, label="8 bits, recompute: measured", zorder=5)
        ticks = [int(k) for k in data[key]["int8, recompute"]]
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks, [str(t) for t in ticks])
        axis.minorticks_off()
        axis.set_xlabel(label)
        axis.set_ylim(0, 16)
        axis.set_yticks([0, 4, 8, 12, 16])
        axis.spines["bottom"].set_visible(True)
    axes[0].set_ylabel("Peak live memory (GiB)")
    top = [data["batch"][d]["16"] / GIB for d in DESIGNS if d.endswith("store")]
    axes[2].text(16.6, 11.4, f"at 16: {min(top):.0f}\nto {max(top):.0f} GiB", ha="right", va="top", fontsize=7, color=GREY)
    handles, names = axes[0].get_legend_handles_labels()
    for axis in axes[1:]:
        for h, n in zip(*axis.get_legend_handles_labels()):
            if n not in names:
                handles.append(h)
                names.append(n)
    figure.legend(handles, names, loc="upper left", bbox_to_anchor=(0.055, 1.01), ncol=3, columnspacing=1.6, handlelength=2.4)
    save(figure, "scaling")


def measured():
    """Predicted and measured memory of the complete network, for the designs that were run."""
    data, default = load("memory_recommended_limits"), load("memory_default_limits")
    final = lambda table: next(v for k, v in table["allocator"].items() if k.endswith("empty it every step"))
    rows = [
        ("bf16, recompute", data["bf16"]["bf16, recompute"]),
        ("8 bits, store", data["full"]["int8, store"]),
        ("8 bits, copies retained, recompute", data["retained"]["int8-retained, recompute"]),
        ("8 bits, recompute (default limits)", final(default)),
        ("8 bits, recompute", final(data)),
        ("8 bits, recompute, two blocks adapted", data["blocks"]["residual_lm + feat_decoder"]),
    ]
    marks = [
        ("predicted", "Predicted", dict(marker="o", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.2, markersize=7.4)),
        ("live", "Live", dict(marker="o", color="#257de0", markersize=4.2)),
        ("reserved", "Reserved", dict(marker="s", color="#f47230", markersize=4.6)),
        ("footprint", "Whole process", dict(marker="D", color="#5c616b", markersize=4.2)),
    ]
    figure, axis = plt.subplots(figsize=(WIDTH, 2.15))
    figure.subplots_adjust(left=0.31, right=0.985, top=0.89, bottom=0.17)
    axis.grid(True, axis="x")
    axis.grid(False, axis="y")
    for y, (name, case) in enumerate(rows):
        axis.plot([case["predicted"], case["footprint"]], [y, y], color=GRID, linewidth=2.4, zorder=1, solid_capstyle="round")
        for key, label, style in marks:
            axis.plot([case[key]], [y], linestyle="none", label=label if y == 0 else None, zorder=3, **style)
    axis.set_yticks(range(len(rows)), [name for name, _ in rows])
    axis.tick_params(axis="y", labelcolor=INK)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlim(0, None)
    axis.set_xlabel("Peak during the training step (GiB)")
    axis.spines["bottom"].set_visible(True)
    figure.legend(loc="upper left", bbox_to_anchor=(0.3, 1.03), ncol=4, handletextpad=0.3, columnspacing=1.6)
    save(figure, "measured")


def blocks():
    """What is lost when the adapters of some blocks are switched off."""
    data = load("case_study")
    table = data["switching"]
    single = [("base_lm", "Language model"), ("residual_lm", "Residual model"), ("feat_decoder", "Diffusion decoder")]
    rows = [
        *single,
        ("base_lm + residual_lm", "Language + residual"),
        ("base_lm + feat_decoder", "Language + decoder"),
        ("residual_lm + feat_decoder", "Residual + decoder"),
        ("base_lm + residual_lm + feat_decoder", "All three"),
    ]
    runs = [("first", "First run", "#f2a600", -0.16), ("second", "Second run", "#257de0", 0.16)]
    figure, axis = plt.subplots(figsize=(WIDTH, 2.3))
    figure.subplots_adjust(left=0.2, right=0.7, top=0.9, bottom=0.165)
    axis.grid(True, axis="x")
    axis.grid(False, axis="y")
    axis.axvline(0, color=INK, linewidth=0.7)
    for column, (run, name, colour, shift) in enumerate(runs):
        for y, (key, _) in enumerate(rows):
            case = table[run][key]["without_reference"]
            mean, margin = 100 * case["change"], 100 * case["two_standard_errors"]
            axis.plot([mean - margin, mean + margin], [y + shift] * 2, color=colour, linewidth=1.5, solid_capstyle="butt")
            axis.plot([mean], [y + shift], "o", color=colour, markersize=5, markeredgecolor="white", markeredgewidth=0.6, label=name if y == 0 else None)
            text = f"{mean:.1f} ± {margin:.1f}".replace("-", "\u2212")
            axis.text(1.17 + 0.25 * column, y, text, transform=axis.get_yaxis_transform(), ha="center", va="center", fontsize=7.4, clip_on=False)
        axis.text(1.17 + 0.25 * column, -0.78, name, transform=axis.get_yaxis_transform(), ha="center", va="bottom", fontsize=7.4, fontweight="bold", clip_on=False)
        axis.plot([1.17 - (0.085 if column == 0 else 0.105) + 0.25 * column], [-1.0], "o", color=colour, markersize=5, transform=axis.get_yaxis_transform(), clip_on=False)
    axis.set_yticks(range(len(rows)), [name for _, name in rows])
    axis.tick_params(axis="y", labelcolor=INK)
    for y in (2.5, 5.5):
        axis.plot([-0.0, 1.52], [y, y], transform=axis.get_yaxis_transform(), color=GRID, linewidth=0.5, clip_on=False)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlabel("Change of the held-out flow loss (%)")
    axis.spines["bottom"].set_visible(True)
    save(figure, "blocks")


def training():
    """Held-out loss along the two training runs, relative to the released model."""
    data = load("case_study")["runs"]
    change = lambda table: ([r["step"] for r in table], [100 * (r["flow"] / table[0]["flow"] - 1) for r in table])
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.35]))
    figure.subplots_adjust(left=0.075, right=0.795, top=0.89, bottom=0.18, wspace=0.62)
    first = [("three blocks", data["first"]["held_out"], "#257de0", "-")]
    if available("two_blocks_run"):
        first.append(("two blocks", load("two_blocks_run")["held_out"], "#00b894", (0, (5, 2))))
    second = [
        ("first two sessions", data["second"]["held_out_first_sessions"], "#5c616b", (0, (5, 2))),
        ("all sessions", data["second"]["held_out_all"], "#257de0", "-"),
        ("third session", data["second"]["held_out_third_session"], "#f47230", (0, (1, 1.6))),
    ]
    for axis, title, series in ((axes[0], "First run", first), (axes[1], "Second run", second)):
        axis.axhline(0, color=INK, linewidth=0.7)
        ends = []
        for name, table, colour, dash in series:
            x, y = change(table)
            axis.plot(x, y, color=colour, linestyle=dash, linewidth=1.7, marker="o", markersize=3.4, markeredgecolor="white", markeredgewidth=0.5)
            ends.append([y[-1], name, x[-1]])
        ends.sort(reverse=True)
        height = None
        for value, name, x in ends:
            place = value if height is None else min(value, height - 0.75)  # keep the labels apart
            axis.annotate(f"{name}, {value:.1f}%".replace("-", "\u2212"), (x, place), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.2, annotation_clip=False)
            height = place
        axis.set_title(title)
        axis.set_xlabel("Updates")
        axis.set_xlim(0, series[0][1][-1]["step"])
        axis.set_xticks([r["step"] for r in series[0][1]][:: 1 if len(series[0][1]) < 8 else 2])
        axis.spines["bottom"].set_visible(True)
    axes[0].set_ylabel("Change of the loss (%)")
    save(figure, "training")


FIGURES = dict(plan=plan, timeline=timeline, measured=measured, scaling=scaling, blocks=blocks, training=training)

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        try:
            FIGURES[name]()
        except FileNotFoundError as missing:
            print(f"{name}: skipped, there is no {missing.filename}")
