"""Everything the paper computes without a GPU: the census of weights and the simulated memory.

    python experiments/simulate_memory.py results/memory_simulated.json

No checkpoint is needed: tensors have shapes and no data.  Takes a few minutes on a CPU.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from lowmem_lora.memory import KINDS, LiveBytes, plan_bytes, simulate
from lowmem_lora.network import BLOCKS, architecture, build, shapes_only
from lowmem_lora.quant import quantize

TYPICAL = dict(text=42, speech=51, reference=51)
DESIGNS = {
    "bf16, store": dict(storage="bf16", recompute=False),
    "bf16, recompute": dict(storage="bf16", recompute=True),
    "int8-retained, store": dict(storage="int8-retained", recompute=False),
    "int8-retained, recompute": dict(storage="int8-retained", recompute=True),
    "int8, store": dict(storage="int8", recompute=False),
    "int8, recompute": dict(storage="int8", recompute=True),
}


def of_length(total: int) -> dict:
    """An utterance of `total` positions: 30% text, the rest shared by speech and reference."""
    text = total * 3 // 10
    speech = (total - text - 4) // 2
    return dict(text=text, speech=speech, reference=total - text - 4 - speech)


def size(tensor) -> int:
    return tensor.numel() * tensor.element_size()


def census(config) -> dict:
    """Parameters and bytes of every component, by the way it is kept while training."""
    from voxcpm.modules.audiovae import AudioVAEV2
    from voxcpm.modules.locenc import VoxCPMLocEnc

    lm, enc = config.lm_config, config.encoder_config
    encoder = lm.model_copy(
        update=dict(
            vocab_size=0, hidden_size=enc.hidden_dim, intermediate_size=enc.ffn_dim,
            num_attention_heads=enc.num_heads, num_hidden_layers=enc.num_layers, kv_channels=enc.kv_channels,
        )
    )
    with torch.device("meta"):
        front = dict(
            codec=AudioVAEV2(config=config.audio_vae_config),
            local_encoder=VoxCPMLocEnc(encoder, input_dim=config.feat_dim),
            encoder_projection=nn.Linear(enc.hidden_dim, lm.hidden_size),
            text_embedding=nn.Embedding(lm.vocab_size, lm.hidden_size),
        )
    table = {"computed once": {k: sum(p.numel() for p in m.parameters()) for k, m in front.items()}}
    model, trainable = build(config, shapes_only, "meta", storage="int8")
    for block in (*BLOCKS, "projections"):
        inside = lambda name: (name.split(".")[0] == block) if block != "projections" else name.split(".")[0] not in BLOCKS
        weights = {n: p for n, p in model.named_parameters() if inside(n) and n not in trainable}
        stored = {n: b for n, b in model.named_buffers() if inside(n) and "rope_emb" not in n}
        eight = sum(b.numel() for n, b in stored.items() if n.endswith(".q"))
        table[block] = dict(
            in_8_bits=eight,
            in_bf16=sum(p.numel() for p in weights.values())
            + sum(b.numel() for n, b in stored.items() if n.endswith((".weight", ".bias"))),
            frozen_bytes=sum(size(p) for p in weights.values()) + sum(size(b) for b in stored.values()),
            matrices_in_8_bits=sum(n.endswith(".q") for n in stored),
            trainable=sum(p.numel() for n, p in trainable.items() if inside(n)),
            adapted_matrices=sum(n.endswith("lora_A") for n in trainable if inside(n)),
        )
    table["rotary tables"] = dict(frozen_bytes=sum(size(b) for n, b in model.named_buffers() if "rope_emb" in n))
    table["largest matrix"] = max(m.q.numel() for m in model.modules() if hasattr(m, "q"))
    table["expansion buffers"] = {
        f"{r}x{c}": 2 * r * c for r, c in sorted({m.q.shape for m in model.modules() if hasattr(m, "q")}, reverse=True)
    }
    return table


def conversion(config) -> dict:
    """Bytes alive while the largest matrix is converted to 8 bits, the matrix as it is read included."""
    model, _ = build(config, shapes_only, "meta", storage="int8")
    rows, cols = max((m.q.shape for m in model.modules() if hasattr(m, "q")), key=lambda shape: shape[0] * shape[1])
    with torch.no_grad(), LiveBytes("meta") as meter:
        weight = torch.empty(rows, cols, dtype=torch.bfloat16, device="meta")
        kept = quantize(weight)
    return dict(as_read=size(weight), stored=sum(size(t) for t in kept), peak=meter.peak)


def summary(meter) -> dict:
    return dict(peak=meter.peak, at_peak=meter.at_peak)


def curve(meter, points: int = 480) -> dict:
    """The timeline cut into `points` stretches; of each one, the moment with most bytes alive."""
    rows = meter.timeline
    cuts = [i * len(rows) // points for i in range(points + 1)]
    chosen = [max(rows[a:b], key=lambda r: sum(r[1:])) for a, b in zip(cuts, cuts[1:]) if b > a]
    return dict(where=[r[0] for r in chosen], operators=len(rows), **{k: [r[1 + i] for r in chosen] for i, k in enumerate(KINDS)})


def main():
    if len(sys.argv) < 2 or "--help" in sys.argv:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    config = architecture()
    results = dict(typical=TYPICAL, census=census(config), conversion=conversion(config), designs={}, timeline={}, length={}, patches={}, batch={}, blocks={}, accumulated={}, formula={})

    def save():
        out.write_text(json.dumps(results, indent=1))

    for name, design in DESIGNS.items():
        meter = simulate(config, **design, **TYPICAL)
        results["designs"][name] = summary(meter)
        results["timeline"][name] = curve(meter)
        save()
        print(f"{name:26s} {meter.peak / 2**30:.3f} GiB, {len(meter.timeline)} operators", flush=True)
    for name, design in DESIGNS.items():
        if name == "int8-retained, recompute":
            continue
        results["length"][name] = {n: simulate(config, **design, **of_length(n)).peak for n in (64, 128, 256, 512)}
        results["patches"][name] = {
            k: simulate(config, **design, **TYPICAL, patches=k).peak for k in (16, 32, 64, 128, 256, 512, 1024)
        }
        results["batch"][name] = {b: simulate(config, **design, **TYPICAL, batch=b).peak for b in (1, 2, 4, 8, 16)}
        save()
        print(f"{name:26s} scaling done", flush=True)
    for blocks in (BLOCKS, ("residual_lm", "feat_decoder"), ("feat_decoder",), ("residual_lm",)):
        results["blocks"][" + ".join(blocks)] = {
            name: summary(simulate(config, **DESIGNS[name], **TYPICAL, train_blocks=blocks))
            for name in ("int8, store", "int8, recompute")
        }
    # From the second utterance of an update on, the gradients of every layer are alive from the start.
    for name in ("int8, store", "int8, recompute"):
        results["accumulated"][name] = summary(simulate(config, **DESIGNS[name], **TYPICAL, earlier=1))
    cases = [("typical", {})]
    cases += [(f"length {n}", of_length(n)) for n in (64, 128, 256, 512)]
    cases += [(f"patches {k}", dict(patches=k)) for k in (16, 32, 64, 256, 512, 1024)]
    cases += [(f"batch {b}", dict(batch=b)) for b in (2, 4, 8, 16)]
    for name, options in cases:
        shape = {**TYPICAL, **options}
        plan = plan_bytes(config, **shape)
        replay = simulate(config, **DESIGNS["int8, recompute"], **shape).peak
        results["formula"][name] = dict(plan, replay=replay)
        print(f"{name:14s} formula {plan['total'] / 2**30:.3f}  replay {replay / 2**30:.3f}  {100 * (plan['total'] / replay - 1):+.2f} %", flush=True)
    save()


if __name__ == "__main__":
    main()
