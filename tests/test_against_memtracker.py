"""The counter of this repository against the one that comes with PyTorch."""
import pytest
import torch

from lowmem_lora.memory import attention_as_trained, blank_utterance, simulate, training_step
from lowmem_lora.network import build, manage_layers, shapes_only
from lowmem_lora.quant import SCRATCH

tracker = pytest.importorskip("torch.distributed._tools.mem_tracker")  # internal module: it may move


@pytest.mark.parametrize(
    "storage, recompute", [("int8", True), ("int8", False), ("int8-retained", False), ("bf16", False)]
)
def test_same_peak_as_memtracker(official, storage, recompute):
    SCRATCH.clear()
    model, trainable = build(official, shapes_only, "meta", storage=storage)
    manage_layers(model, recompute=recompute)
    # MemTracker expects every parameter to receive a gradient: show it the frozen ones as buffers.
    for module in model.modules():
        for name, p in list(module._parameters.items()):
            if p is not None and not p.requires_grad:
                del module._parameters[name]
                module.register_buffer(name, p.data, persistent=False)
    model.train()
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-4)
    batch = [(blank_utterance(40, 60, 2048), blank_utterance(40, 60, 2048))]
    marks = torch.empty(4, 2048, dtype=torch.bfloat16, device="meta")
    with attention_as_trained():
        training_step(model, trainable, optimizer, batch, marks, patches=128)
        theirs = tracker.MemTracker()
        theirs.track_external(model, optimizer, *SCRATCH.buffers.values())
        with theirs:
            training_step(model, trainable, optimizer, batch, marks, patches=128)
    peak = sum(v["Total"] for v in theirs.get_tracker_snapshot("peak").values())
    ours = simulate(official, text=60, speech=40, reference=40, storage=storage, recompute=recompute).peak
    assert peak == pytest.approx(ours, rel=1e-3)
