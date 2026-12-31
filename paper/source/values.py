"""Names used inside {{...}} in the text.  Every number comes from a file in results/."""
from __future__ import annotations

import json
from pathlib import Path

TITLE = "Which Weights, and When: Adapting a 2.3-Billion-Parameter Speech Model on a 16 GB Mac mini"
AUTHOR = "Jorge Luis Peña Sánchez"
AFFILIATION = "Independent Machine Learning Researcher, Blue Studio Lab"
ORCID = "0009-0006-8660-2097"
DATE = "December 2026"
PAPER_DOI, SOFTWARE_DOI = "10.5281/zenodo.25821147", "10.5281/zenodo.25821179"
REPOSITORY = "https://github.com/bluestudiobrooks-gif/which-weights-and-when"
LEAN_COMPILED = False  # becomes True only after `lake build` succeeds in lean/

_RESULTS = Path(__file__).resolve().parents[2] / "results"


def _load(name):
    path = _RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


simulated, case, weights = _load("memory_simulated"), _load("case_study"), _load("quantization")
# The same measurements with three pairs of limits of the allocator: ours (0.15 and 0.45), those
# of the training runs (0.25 and 0.45) and those of PyTorch (1.4 and 1.7).
at_best, at_runs, at_default = (_load(f"memory_{n}_limits") for n in ("recommended", "training_run", "default"))
small, limits, subset, details = (_load(n) for n in ("memory_quarter", "allocator_limits", "two_blocks_run", "small_checks"))
# The same comparison of gradients with recordings of the case study and with random numbers.
exact, exact_random = _load("exactness_recordings"), _load("exactness")
GIB, MIB = 2**30, 2**20
census, designs, conversion = simulated["census"], simulated["designs"], simulated["conversion"]
BLOCKS = ("base_lm", "residual_lm", "feat_decoder")
PARTS = (*BLOCKS, "projections")


# -- formatting ----------------------------------------------------------------------
def link(address):
    return f'<a href="{address}">{address.removeprefix("https://")}</a>'


def n(value, digits=0):
    """1234567.8 -> 1,234,568"""
    return f"{value:,.{digits}f}".replace("-", "−")


def signed(value, digits=1):
    return ("+" if value > 0 else "") + n(value, digits)


def millions(value, digits=1):
    return f"{value / 1e6:,.{digits}f} M"


def gib(value, digits=2):
    return f"{value / GIB:.{digits}f}"


def percent(part, whole=1.0, digits=1):
    return f"{100 * part / whole:.{digits}f}"


def span(values, digits=2):
    values = list(values)
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


# -- census --------------------------------------------------------------------------
once = census["computed once"]
codec = once["codec"]
once_in_model = sum(v for k, v in once.items() if k != "codec")
on_device = sum(census[b]["in_8_bits"] + census[b]["in_bf16"] for b in PARTS)
total = once_in_model + on_device
in_8_bits = sum(census[b]["in_8_bits"] for b in PARTS)
matrices = sum(census[b]["matrices_in_8_bits"] for b in PARTS)
adapted = sum(census[b]["adapted_matrices"] for b in BLOCKS)
lora = sum(census[b]["trainable"] for b in BLOCKS)
frozen = sum(census[b]["frozen_bytes"] for b in PARTS) + census["rotary tables"]["frozen_bytes"]
buffers = census["expansion buffers"]
scratch = sum(buffers.values())
largest = census["largest matrix"]


def parameters(part):
    return census[part]["in_8_bits"] + census[part]["in_bf16"]


# -- simulated memory ----------------------------------------------------------------
def peak(design, digits=2):
    return gib(designs[design]["peak"], digits)


def at_peak(design, *kinds):
    return sum(designs[design]["at_peak"][k] for k in kinds)


def sweep(table, design, size, digits=2):
    return gib(simulated[table][design][str(size)], digits)


formula = simulated["formula"]
formula_errors = [100 * (v["total"] / v["replay"] - 1) for v in formula.values()]


def blocks_peak(blocks, design="int8, recompute", digits=2):
    return gib(simulated["blocks"][blocks][design]["peak"], digits)


ALL, TWO = " + ".join(BLOCKS), "residual_lm + feat_decoder"


def accumulated_peak(design="int8, recompute"):
    """Peak from the second utterance of an update on, when the gradients of all layers are alive."""
    first, later = designs[design]["peak"], simulated["accumulated"][design]["peak"]
    if not 0 < later - first <= 4 * lora:
        raise KeyError("accumulated: the text says that the peak grows by the size of the gradients at most")
    return gib(later)


# -- case study ----------------------------------------------------------------------
first, second = case["runs"]["first"], case["runs"]["second"]


def held_out(run, table, key="flow"):
    rows = case["runs"][run][table]
    return rows[0][key], rows[-1][key]


def gain(run, table, key="flow", digits=1):
    before, after = held_out(run, table, key)
    return f"{100 * (1 - after / before):.{digits}f}"


def switched(run, blocks, reference=False, digits=1):
    row = case["switching"][run][blocks]["with_reference" if reference else "without_reference"]
    return f"{signed(100 * row['change'], digits)} ± {100 * row['two_standard_errors']:.{digits}f}"


def share(run, blocks=TWO, reference=False):
    key = "with_reference" if reference else "without_reference"
    table = case["switching"][run]
    return f"{100 * table[blocks][key]['change'] / table[ALL][key]['change']:.0f}"

# -- pieces of text and tables that depend on the measurements -----------------------
from build_helpers import table  # noqa: E402

DESIGN_NAMES = {
    "bf16, store": ("bf16", "store"),
    "int8-retained, store": ("8 bits, copies retained", "store"),
    "int8, store": ("8 bits, copies dropped", "store"),
    "bf16, recompute": ("bf16", "recompute"),
    "int8-retained, recompute": ("8 bits, copies retained", "recompute"),
    "int8, recompute": ("8 bits, copies dropped", "recompute"),
}
PARTS_OF = {"int8, store": "full", "bf16, recompute": "bf16", "int8-retained, recompute": "retained"}


def final(data=None, policy="empty it every step"):
    """The final design (8 bits, recompute) on the complete network, under some limits."""
    return next(v for k, v in (data or at_best)["allocator"].items() if k.endswith(policy))


def _complete(design):
    """Measurement of a design on the complete network, or None if it was not run."""
    if design == "int8, recompute":
        return final()
    return at_best[PARTS_OF[design]][design] if design in PARTS_OF else None


def _cases():
    """Every case measured with the recommended limits, and the six of the smaller network."""
    parts = [at_best, small]
    return [c for d in parts for p, t in d.items() if p not in ("machine", "loading") for c in t.values() if "live" in c]


def designs_table():
    rows = []
    for policy, title in (("store", "Activations stored"), ("recompute", "Activations recomputed")):
        rows.append(title)
        for design, (storage, p) in DESIGN_NAMES.items():
            if p != policy:
                continue
            try:
                m = _complete(design)
                cells = [n(m["live"], 2), n(m["reserved"], 2), n(m["footprint"], 2), n(m["seconds"], 1)] if m else ["—"] * 4
            except KeyError:
                cells = ["<mark>?</mark>"] * 4
            name = f"<b>{storage}</b>" if design == "int8, recompute" else storage
            rows.append([name, peak(design), *cells])
    return table(
        "designs",
        "Peak memory (GiB) of a training step of the complete network for one utterance, and time of the step.",
        ["Frozen weights", "Predicted", "Live", "Reserved", "Process", "Seconds"],
        rows,
        notes="— Not run: the prediction is above the limit of the allocator or too close to it. {@tab:quarter} measures the six designs on a smaller network.",
    )


def quarter_table():
    rows = []
    for design, (storage, policy) in DESIGN_NAMES.items():
        m = small.get("quarter", {}).get(design)
        cells = [n(m["predicted"], 3), n(m["live"], 3), n(m["reserved"], 2), n(m["seconds"], 2)] if m else ["<mark>?</mark>"] * 4
        rows.append([storage, policy, *cells])
    return table(
        "quarter",
        "The six designs on a network with one quarter of the layers (7, 2 and 3). Memory in GiB.",
        ["Frozen weights", "Activations", "Predicted", "Live", "Reserved", "Seconds"],
        rows,
    )


def lean_status():
    if LEAN_COMPILED:
        return "All of them have been checked by Lean."
    return (
        "The Lean files have not been compiled yet, because the computer used here had no Lean installation; "
        "until they are, the proofs to rely on are the ones in this paper."
    )


def claims_table():
    checked = "Lean" if LEAN_COMPILED else "Lean draft"
    return table(
        "claims",
        "Evidence behind each statement.",
        ["Statement", "Evidence", "Where"],
        [
            [f"{n(lora)} trained numbers; 8-bit storage takes 33/64 of bf16", f"Proof; {checked}", "{@sec:proofs}"],
            ["Largest error of a stored weight", f"Proof; {checked}; checked on every weight", "{@sec:proofs}"],
            ["Loading needs at most the final size plus one matrix", f"Proof, for the plan; {checked}", "{@sec:proofs}"],
            ["The bound of {@eq:simple} on the peak, given the sizes of each layer", f"Proof, for the plan; {checked}", "{@sec:proofs}"],
            ["Recomputing gives the same gradient as storing", f"Proof, if a layer is a function; {checked}; measured on the GPU", "{@sec:proofs}, {@tab:exact}"],
            ["The learned update has rank 32 at most, and starts at zero", f"Proof; {checked}", "{@sec:proofs}"],
            ["Bytes of each layer; peak of each design", "Replay without data", "{@sec:model}"],
            ["Live, reserved and process memory; time", "Measurement, one computer", "{@sec:measured}"],
            ["Loss, similarity and listening", "Measurement, one voice", "{@sec:voice}"],
        ],
        kind="small",
    )


def lean_table():
    return table(
        "lean",
        "Contents of the Lean files.",
        ["Name", "Statement", "File"],
        [
            ["<code>trainable_total</code>", f"36 layers of one kind and 12 of the other have {n(lora)} trained numbers", "Plan"],
            ["<code>storage_ratio</code>", "8-bit storage takes 33/64 of the bytes of bf16", "Plan"],
            ["<code>loading_le</code>", "Loading needs at most the final size plus the largest matrix", "Plan"],
            ["<code>backward_le</code>, <code>forward_le</code>", "The bound of {@eq:simple} for the backward pass, and a smaller one for a forward pass without earlier gradients", "Plan"],
            ["<code>recompute_eq_store</code>", "Recomputing and storing return the same gradients", "Plan"],
            ["<code>rank_update_le</code>, <code>zero_update</code>", "Rank of the update; the network when B = 0", "Numbers"],
            ["<code>frozen_pullback</code>", "{@eq:pullback}: the backward pass of a frozen layer needs only its weight", "Numbers"],
            ["<code>quant_error</code>, <code>code_range</code>, <code>stored_error</code>", "Error of a stored weight, without and with rounding; no value is clipped", "Numbers"],
        ],
        kind="small",
    )


def attempts_table():
    a = case["attempts"]
    return table(
        "attempts",
        "The first four attempts, in order. GiB held on the GPU as noted during the runs; swap is that of the whole machine.",
        ["Design", "On the GPU", "Swap", "What happened", "Level"],
        [
            ["bf16, store", "more than 7", n(a[0]["swap_gib"], 1), "Stopped by hand after 5 minutes without finishing a step", "Stored, retained"],
            ["8 bits, copies retained, store", span(a[1]["reserved_gib"], 1), n(a[1]["swap_gib"], 1), f"{span(a[1]['seconds_per_step'], 1)} seconds per step; no memory saved", "Retained"],
            ["8 bits, copies dropped, store", n(a[2]["reserved_gib"], 1), "—", f"Error: above the limit of {n(a[2]['limit_gib'], 2)} GiB", "Retained, reserved"],
            ["8 bits, copies dropped, recompute", span(a[3]["reserved_gib"], 1), n(a[3]["swap_gib"], 1), f"{span(a[3]['seconds_per_step'], 1)} seconds per step; used from then on", "—"],
        ],
        kind="small",
    )


def census_table():
    rows = [
        ["Audio codec", n(codec), "—", "0"],
        ["Local encoder and its projection", n(once["local_encoder"] + once["encoder_projection"]), "—", "0"],
        ["Text embeddings", n(once["text_embedding"]), "—", "0"],
    ]
    names = dict(base_lm="Language model, 28 layers", residual_lm="Residual model, 8 layers", feat_decoder="Diffusion decoder, 12 layers")
    for block, name in names.items():
        c = census[block]
        rows.append([name, n(c["in_8_bits"]), "8 bits", n(c["frozen_bytes"] - 2 * c["in_bf16"])])
    norms = sum(census[block]["in_bf16"] for block in names)
    rows += [
        ["Norms and biases of the three blocks", n(norms), "bf16", n(2 * norms)],
        ["Projections between blocks", n(parameters("projections")), "bf16", n(census["projections"]["frozen_bytes"])],
        ["Tables of rotary positions", "—", "bf16", n(census["rotary tables"]["frozen_bytes"])],
        ["<b>Frozen</b>", n(total + codec), "", n(frozen)],
        ["Expansion buffers", "—", "bf16", n(scratch)],
        ["LoRA", n(lora), "32 bits", n(4 * lora)],
        ["Moments of AdamW", n(2 * lora), "32 bits", n(8 * lora)],
    ]
    return table("census", "Exact sizes of what is in GPU memory during the whole training step.", ["Part", "Parameters", "Format", "Bytes on the GPU"], rows, kind="small")


def voice_table():
    def row(name, f):
        return [name, f(first, "first"), f(second, "second")]

    d = lambda key: (lambda r, _: n(r["data"][key]))
    return table(
        "voice",
        "The two training runs. Both start from the released model.",
        ["", "First run", "Second run"],
        [
            row("Speech for training (minutes)", lambda r, _: n(r["data"]["speech_seconds"] / 60, 1)),
            row("Recording sessions", d("sessions")),
            row("Utterances, and pairs of them joined", lambda r, _: f"{r['data']['pieces']} + {r['data']['joined_pairs']}"),
            row("Held-out utterances", d("held_out")),
            row("Updates × utterances per update", lambda r, _: f"{r['steps']} × {r['utterances_per_step']}"),
            row("Training time (minutes)", lambda r, _: n(r["minutes"])),
            row("Reserved on the GPU (GiB)", lambda r, _: n(r["reserved_gib"], 2 if r is second else 1)),
            row("Held-out flow loss, released → adapted", lambda r, k: "{:.4f} → {:.4f}".format(*held_out(k, "held_out" if k == "first" else "held_out_all"))),
            row("The same with a reference recording", lambda r, k: "{:.4f} → {:.4f}".format(*held_out(k, "held_out" if k == "first" else "held_out_all", "flow_with_reference"))),
            row("Held-out stop loss, released → adapted", lambda r, k: "{:.3f} → {:.3f}".format(*held_out(k, "held_out" if k == "first" else "held_out_all", "stop"))),
        ],
        kind="small",
        align="lrr",
    )


# -- sentences about the measurements ----------------------------------------------
def limit_gib(ratio, digits=2):
    return n(ratio * at_best["machine"]["recommended_max"], digits)


def recommended():
    return f", {limit_gib(1)} GiB on this computer,"


def swap_range():
    every = [c["swap_before"] for d in (at_best, at_runs, at_default, small, limits) for p, t in d.items() if p not in ("machine", "loading") for c in t.values()]
    return f"{min(every):.1f} and {max(every):.1f}"


def _gaps(of=lambda c: c["live"] - c["predicted"]):
    """How far above the prediction the live memory was, in every case measured."""
    return [of(c) for c in _cases()]


def abstract_measured():
    return (
        f"on the GPU, live memory was {span(_gaps())} GiB higher in {len(_gaps())} cases. In test steps the driver reserved {n(final()['reserved'], 2)} GiB, "
        f"against {n(final(at_default)['reserved'], 2)} GiB with the default limits of its allocator."
    )


def length_measured():
    rows = at_best["scaling"]
    return f"{n(rows['length 64']['live'], 2)} to {n(rows['length 512']['live'], 2)}"


def retained_measured():
    ordinary, ours = at_best["retained"]["int8-retained, recompute"], final()
    return (
        f"With recomputation, ordinary products are also faster, {n(ordinary['seconds'], 1)} against {n(ours['seconds'], 1)} seconds per step on the GPU, "
        "because our function expands every matrix once more."
    )


def default_limits():
    return f"The defaults, 1.4 and 1.7, are {limit_gib(1.4, 1)} and {limit_gib(1.7, 1)} GiB on this computer. That is more than all its memory, so neither of them acts."


def designs_text():
    gaps, shares = _gaps(), _gaps(lambda c: 100 * (c["live"] / c["predicted"] - 1))
    counted = [100 * (c["counted"] / c["predicted"] - 1) for c in _cases() if c["settings"]["recompute"]]
    stored, recomputed = at_best["full"]["int8, store"], at_best["bf16"]["bf16, recompute"]
    if not (stored["predicted"] < recomputed["predicted"] and stored["live"] > recomputed["live"]):
        raise KeyError("designs: the text says that these two designs change places")
    ordinary = [100 * (small["quarter"][k]["counted"] / small["quarter"][k]["predicted"] - 1) for k in ("bf16, store", "int8-retained, store")]
    return (
        f"{{@tab:designs}} compares the designs on the complete network. Live memory is above the prediction in the {len(gaps)} cases that we measured, "
        f"{{@tab:quarter}} and {{@fig:scaling}} included, by {span(gaps)} GiB ({min(shares):.0f}% to {max(shares):.0f}%). That is enough to swap the order of two designs, bf16 with recomputation and 8 bits with stored activations. "
        "The replay had not forgotten any tensor: counted one by one on the GPU, "
        f"they add up to the predicted peak within {max(abs(c) for c in counted):.1f}% when layers are recomputed. The rest comes from the way in which the allocator counts: "
        f"it can serve a request with a free buffer up to 32 MiB larger, and then the whole buffer is live. There is one exception. With ordinary products and stored activations, the GPU retains {min(ordinary):.0f}% "
        "more than the replay says, because PyTorch implements the linear product there as a single operation whose derivative keeps the input even when "
        "the weight is frozen; a test with small tensors, in the repository, shows it. Our function does not keep it."
    )


def eight_bits_text():
    wide, ours = at_best["bf16"]["bf16, recompute"], final()
    return (
        f"With recomputation, 16-bit weights fit as well: the step reserves {n(wide['reserved'], 2)} GiB and takes {n(wide['seconds'], 1)} seconds instead of {n(ours['seconds'], 1)}. "
        f"What 8 bits buy is {n(wide['reserved'] - ours['reserved'], 1)} GiB for the other programs that share the memory."
    )


def measured_caption():
    return "All the rows but the fourth use our limits for the allocator (0.15 and 0.45). The fifth is the final design."


def allocator_text():
    ours, default, runs = final(), final(at_default), final(at_runs)
    loaded = at_runs["loading"]["28 layers, storage=int8"]["peak_reserved"]
    keep, wait = final(policy="keep the cache"), final(policy="wait at every layer")
    between = [c["after_step"][-1] for c in (keep, ours, wait)]
    low = [c["reserved"] for c in limits["low"].values() if c["low"] < loaded]
    if not (between[1] < between[0] <= between[2] and max(low) - min(low) < 0.005):
        raise KeyError("allocator: the text says that only emptying the cache lowers what is held between steps")
    works = {k: [c for c in limits["high"].values() if (c["low"] > 10) == k and c["finished"]] for k in (True, False)}
    fails = {k: [c for c in limits["high"].values() if (c["low"] > 10) == k and not c["finished"]] for k in (True, False)}
    return (
        f"Reserved memory depends on the limits of the allocator. With its defaults, the final design reserves {n(default['reserved'], 2)} GiB, "
        f"{n(default['reserved'] - default['live'], 1)} more than its tensors need, and with the limits of our training runs it reserves the same. "
        f"The network holds {n(loaded, 2)} GiB of blocks once it is loaded; if the low limit is above that figure, the first request of the step adds a block of 1 GiB. "
        f"With any low limit below it, the allocator takes no such block and the step reserves {n(low[0], 2)} GiB ({{@tab:limits}}), without taking longer. "
        f"Emptying the cache after every step lowers what is held between steps to {n(between[1], 2)} GiB, but not the peak; waiting for the GPU at every layer lowers neither. "
        f"The high limit is a guard, not a way to use less memory: when it is the only one that is lowered, the step fails at {n(max(c['high'] for c in fails[True]), 2)} GiB, "
        f"and when both are lowered it still runs at {n(min(c['high'] for c in works[False]), 2)}."
    )


def limits_table():
    def row(c):
        low = "default" if c["low"] > 10 else n(c["low"], 2)
        return [low, n(c["high"], 2), n(c["reserved"], 2) if c["finished"] else "—", n(c["seconds"], 1) if c["finished"] else "out of memory"]

    order = lambda c: (-c["high"], -c["low"])
    return table(
        "limits",
        "Memory reserved by the final design with different limits of the allocator. All in GiB.",
        ["Low limit", "High limit", "Reserved", "Seconds per step"],
        [
            "Only the low limit changes", *[row(c) for c in sorted(limits["low"].values(), key=order)],
            "Only the high limit is lowered", *[row(c) for c in sorted(limits["high"].values(), key=order) if c["low"] > 10],
            "Both are lowered, the low one to half of the high one", *[row(c) for c in sorted(limits["high"].values(), key=order) if c["low"] < 10],
        ],
        kind="small",
        align="rrrr",
    )


def heap_text():
    a, full = case["attempts"][2], at_best["full"]["int8, store"]
    return (
        f"This is what stopped our third attempt. We had lowered only the high limit, to {n(a['limit_gib'], 2)} GiB, with <code>torch.mps.set_per_process_memory_fraction</code>, "
        f"which leaves the low one at its default. The allocator saw no pressure and kept taking heaps of 1 GiB until they added up to {n(a['reserved_gib'], 1)} GiB, over the limit; "
        f"the next buffer, of {n(a['refused_mib'])} MiB, was refused, although the tensors of a typical step need {peak('int8, store')} GiB. With a low limit of 0.15, a step of the same design "
        f"runs with {n(full['reserved'], 2)} GiB reserved."
    )


def scaling_text():
    table = at_best["scaling"]
    rows, short, long = table.values(), table["length 64"], table["length 512"]
    return (
        f"The measurements are {n(min(c['live'] - c['predicted'] for c in rows), 2)} to {n(max(c['live'] - c['predicted'] for c in rows), 2)} GiB above the replay, and less regular: "
        f"from 64 to 512 positions live memory grew by {n(long['live'] - short['live'], 2)} GiB, not {n(long['predicted'] - short['predicted'], 2)}. "
        f"The memory reserved is at most {n(max(c['reserved'] - c['live'] for c in rows), 2)} GiB above the live peak."
    )


COMPARISONS = {
    "int8, repeat": ("The same step twice", "complete"),
    "int8, recompute vs store": ("Recomputed and stored activations", "complete"),
    "int8 vs bf16": ("8 bits and bf16", "complete"),
    "int8, other draws": ("Other positions, times and noise", "complete"),
    "1/2 of the layers, int8 vs float32": ("8 bits and 32 bits", "half"),
    "1/2 of the layers, bf16 vs float32": ("bf16 and 32 bits", "half"),
    "1/4 of the layers, int8 vs float32": ("8 bits and 32 bits", "one quarter"),
    "1/4 of the layers, bf16 vs float32": ("bf16 and 32 bits", "one quarter"),
}


def _distance(name, digits=1, source=None):
    return percent((source or exact)[name]["relative_distance"], 1, digits)


def exactness_table():
    rows = []
    for key, (name, network) in COMPARISONS.items():
        c = exact[key]
        cells = ["0, identical", "1", "0"] if c["identical"] else [_distance(key), f"{c['cosine']:.4f}", _distance_of_worst(c)]
        rows.append([name, network, *cells])
    return table(
        "exact",
        "Relative distance between two gradients of the trained matrices, summed over four recordings of the case study. Except in the fourth row, both use the same random draws.",
        ["Comparison", "Network", "Distance (%)", "Cosine", "Worst matrix (%)"],
        rows,
        kind="small",
    )


def _distance_of_worst(comparison):
    return percent(comparison["worst_matrix"], 1, 0)


def _by_block(name, block, digits=1):
    return percent(exact[name]["by_block"][block]["relative_distance"], 1, digits)


def exactness_text():
    for results in (exact, exact_random):
        if not (results["int8, repeat"]["identical"] and results["int8, recompute vs store"]["identical"]):
            raise KeyError("exactness: the text assumes identical gradients")
    return (
        "To answer, we gave the matrices $B$ small random values, with a standard deviation of 0.001, so that every trained matrix has a gradient. We then compared gradients computed from the same four recordings, with $K = 64$ and the same random draws. "
        "Two identical steps give identical gradients on this GPU, bit by bit, and so do a step that stores its activations and one that recomputes them: "
        "the hypothesis of the proof in {@sec:proofs} holds here.<sup><a href=\"#note:index\">e</a></sup>"
    )


def arithmetic_text():
    reduced = [flow for k, c in exact.items() if "of the layers" in k for flow, _ in c["losses"]]
    return (
        "What does change the gradient is the arithmetic ({@tab:exact}). "
        f"In the complete network the gradient with 8-bit weights is at a relative distance of {_distance('int8 vs bf16')}% from the one with bf16 weights. "
        f"For comparison, drawing other positions, times and noise for the same recordings moves it by {_distance('int8, other draws', 0)}%. "
        f"The language model depends less on those draws: there the two figures are {_by_block('int8 vs bf16', 'base_lm')}% and {_by_block('int8, other draws', 'base_lm')}%. "
        f"In networks with a quarter and a half of the layers, which fit in 32 bits, the gradient is {_distance('1/4 of the layers, int8 vs float32')}% and {_distance('1/2 of the layers, int8 vs float32')}% away from the 32-bit one with 8 bits, "
        f"and {_distance('1/4 of the layers, bf16 vs float32')}% and {_distance('1/2 of the layers, bf16 vs float32')}% with bf16. "
        f"A network with layers removed no longer models speech (its flow loss is between {n(min(reduced), 1)} and {n(max(reduced), 1)}), so these figures need not hold for the complete one. "
        "With random numbers in place of recordings, which is what readers can repeat, the two identities also hold, but the arithmetic matters more: "
        f"8 bits and bf16 are {_distance('int8 vs bf16', 0, exact_random)}% apart, and other draws only move the gradient by {_distance('int8, other draws', 1, exact_random)}%. We have not studied why."
    )


def index_note():
    old, new = (details["repeated"]["mps"][k] for k in ("x[index]", "x.index_select(0, index)"))
    if new["different"]:
        raise KeyError("small checks: the text says that index_select always gives the same bits")
    return (
        f"in a small test, {old['different']} of {old['repetitions']} repetitions gave other bits, "
        "and none did with <code>index_select</code>."
    )


def blocks_text():
    two, one, ours = at_best["blocks"][TWO], at_best["blocks"]["feat_decoder"], final()
    return (
        f"The GPU agrees: {n(two['live'], 2)} GiB of live memory, {n(two['reserved'], 2)} reserved and {n(two['seconds'], 1)} seconds per step, "
        f"against {n(ours['live'], 2)}, {n(ours['reserved'], 2)} and {n(ours['seconds'], 1)}. Training only the decoder takes {n(one['live'], 2)} GiB and {n(one['seconds'], 1)} seconds."
    )


def subset_text():
    start, end = subset["held_out"][0], subset["held_out"][-1]
    return (
        "Switching adapters off is not the same as never training them, so we also repeated the first run training only those two blocks, with the same data, initial values and noise. "
        f"The flow loss ended {percent(start['flow'] - end['flow'], start['flow'])}% below the released model, against {gain('first', 'held_out')}% with the three blocks. "
        f"The run made {subset['steps']} updates in {n(subset['minutes'])} minutes. It reserved up to {n(subset['peak_reserved'], 2)} GiB and its process took {n(subset['peak_footprint'], 2)}, more than the {n(at_best['blocks'][TWO]['reserved'], 2)} and {n(at_best['blocks'][TWO]['footprint'], 2)} of the short measurement: "
        "a real run has utterances of many lengths, accumulates gradients and stops to evaluate, and we have not separated those effects."
    )


def stop_text():
    """The stop loss reaches its lowest value before the end of both runs."""
    parts = []
    for run, name in (("first", "held_out"), ("second", "held_out_all")):
        rows = case["runs"][run][name]
        best = min(rows, key=lambda r: r["stop"])
        if best is rows[-1]:
            raise KeyError("stop loss: the text says that it was lowest before the end")
        parts.append((best["step"], n(best["stop"], 3), n(rows[-1]["stop"], 3)))
    (a, b, c), (d, e, f) = parts
    return f"it was lowest after {a} and {d} updates and then rose, from {b} to {c} in the first run and from {e} to {f} in the second, which may be overfitting"


def training_caption():
    return "In the two-block run only the residual model and the decoder have adapters; everything else is as in the first."


def gpu_minutes():
    return "All the measurements take about half an hour on the computer described here, and the run with two blocks about twenty minutes."
