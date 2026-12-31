"""How much memory a training step needs, counted tensor by tensor and without running it.

`LiveBytes` watches every tensor that PyTorch's operators create and destroy, and
keeps a running total of the bytes that are alive.  On the "meta" device tensors have
shapes and no data, so a whole training step of the 2.3-billion-parameter model can be
replayed in a few seconds and a few megabytes: that is `simulate`.  On a real device
the same counter can be compared with the figures of the allocator.
"""
from __future__ import annotations

import weakref
from collections import Counter
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map_only

from .network import BLOCKS, build, manage_layers, shapes_only
from .objective import Utterance, losses
from .quant import COMPUTE_DTYPE, SCRATCH

KINDS = ("frozen", "scratch", "trainable", "gradients", "optimizer", "kept", "working")


class LiveBytes(TorchDispatchMode):
    """Running total of live bytes on one device type, split by the role of each tensor."""

    def __init__(self, device: str = "meta", poll=None):
        super().__init__()
        self.device, self.poll = device, poll
        self.bytes, self.kind = {}, {}
        self.live = Counter()
        self.total = self.peak = self.polled_peak = self.events = 0
        self.at_peak: dict = {}
        self.where = ""
        self.timeline: list[tuple] = []

    # -- bookkeeping -----------------------------------------------------------------
    def adopt(self, tensor, kind: str) -> None:
        """Start following a tensor, or change the role of one already followed."""
        if tensor is None or tensor.device.type != self.device:
            return
        storage = tensor.untyped_storage()
        key = storage._cdata
        if key in self.bytes:
            self.live[self.kind[key]] -= self.bytes[key]
        else:
            self.bytes[key] = storage.nbytes()
            self.total += self.bytes[key]
            weakref.finalize(storage, self._freed, key).atexit = False
        self.kind[key] = kind
        self.live[kind] += self.bytes[key]

    def _freed(self, key) -> None:
        size = self.bytes.pop(key, None)
        if size is not None:
            self.live[self.kind.pop(key)] -= size
            self.total -= size

    def keep(self) -> None:
        """Whatever the operators have left alive so far is being held for later."""
        for key, kind in self.kind.items():
            if kind == "working":
                self.kind[key] = "kept"
                self.live["working"] -= self.bytes[key]
                self.live["kept"] += self.bytes[key]

    # -- operator hook ---------------------------------------------------------------
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        tree_map_only(torch.Tensor, self._saw, result)
        self.events += 1
        if self.total > self.peak:
            self.peak = self.total
            self.at_peak = dict(where=self.where, **{k: self.live[k] for k in KINDS})
        if self.poll is not None:
            self.polled_peak = max(self.polled_peak, self.poll())
        self.timeline.append((self.where, *(self.live[k] for k in KINDS)))
        return result

    def _saw(self, tensor):
        if tensor.device.type == self.device and tensor.untyped_storage()._cdata not in self.bytes:
            self.adopt(tensor, "working")


@contextmanager
def watch(model, trainable, optimizer=None, device="meta", poll=None):
    """Follow a training step of `model`, labelling what each live tensor is for."""
    meter = LiveBytes(device, poll)
    for tensor in (*model.parameters(), *model.buffers()):
        meter.adopt(tensor, "frozen")
    for p in trainable.values():
        meter.adopt(p, "trainable")
        meter.adopt(p.grad, "gradients")
    for buffer in SCRATCH.buffers.values():
        meter.adopt(buffer, "scratch")
    if optimizer is not None:
        for state in optimizer.state.values():
            for value in state.values():
                if torch.is_tensor(value):
                    meter.adopt(value, "optimizer")
    handles = [p.register_post_accumulate_grad_hook(lambda p: meter.adopt(p.grad, "gradients")) for p in trainable.values()]

    def enter(name):
        def hook(*_):
            meter.where = f"{meter.phase}:{name}"
        return hook

    def leave(*_):
        if meter.phase == "forward":
            meter.keep()
        for buffer in SCRATCH.buffers.values():
            if meter.kind.get(buffer.untyped_storage()._cdata) != "scratch":
                meter.adopt(buffer, "scratch")

    def on_first_module(name):
        # The first submodule that runs in a layer tells which layer is being recomputed.
        def hook(*_):
            if meter.phase == "backward":
                meter.where = f"backward:{name}"
        return hook

    meter.phase = "forward"
    for name, layer in model.transformer_layers():
        handles.append(layer.register_forward_pre_hook(enter(name)))
        handles.append(layer.register_forward_hook(leave))
        handles.append(layer.input_layernorm.register_forward_pre_hook(on_first_module(name)))
    try:
        with meter:
            yield meter
    finally:
        for handle in handles:
            handle.remove()


def attention_as_trained():
    """On Apple GPUs PyTorch 2.9 trains with the plain attention formula, which keeps the full table."""
    return sdpa_kernel(SDPBackend.MATH)


def training_step(model, trainable, optimizer, batch, marks, *, patches, meter=None):
    """Forward, backward and update for one batch.  Returns the two losses."""
    flow, stop = losses(model, batch, marks, patches=patches)
    if meter is not None:
        meter.keep()
        meter.phase = meter.where = "backward"
    (flow + stop).backward()
    if meter is not None:
        meter.phase = meter.where = "update"
    if optimizer is not None:
        torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return flow.detach(), stop.detach()


def blank_utterance(speech: int, text: int, width: int, device: str = "meta") -> Utterance:
    """An utterance with shapes and no data."""
    return Utterance(
        latents=torch.empty(speech, 4, 64, device=device),
        speech=torch.empty(speech, width, dtype=COMPUTE_DTYPE, device=device),
        text=torch.empty(text, width, dtype=COMPUTE_DTYPE, device=device),
    )


def random_utterance(speech: int, text: int, width: int) -> Utterance:
    """An utterance of random numbers: enough to measure memory and time on a real device."""
    return Utterance(
        latents=torch.randn(speech, 4, 64),
        speech=(torch.randn(speech, width) * 0.02).to(COMPUTE_DTYPE),
        text=(torch.randn(text, width) * 0.02).to(COMPUTE_DTYPE),
    )


def simulate(
    config,
    *,
    text=60,
    speech=40,
    reference=40,
    batch=1,
    patches=128,
    storage="int8",
    recompute=True,
    rank=32,
    train_blocks=BLOCKS,
    earlier=0,
):
    """Replay one training step on the meta device.  Returns the `LiveBytes` meter.

    `earlier` utterances of the same update have already left their gradients when the step begins.
    """
    SCRATCH.clear()
    model, trainable = build(
        config, shapes_only, "meta", storage=storage, rank=rank, alpha=rank, train_blocks=train_blocks
    )
    manage_layers(model, recompute=recompute)
    model.train()
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-4, weight_decay=0.01)
    width = config.lm_config.hidden_size
    items = [
        (blank_utterance(speech, text, width), blank_utterance(reference, text, width) if reference else None)
    ] * batch
    marks = torch.empty(4, width, dtype=COMPUTE_DTYPE, device="meta")
    with attention_as_trained():
        # One step to create the optimizer state and the expansion buffers, then the one we count.
        training_step(model, trainable, optimizer, items, marks, patches=patches)
        for _ in range(earlier):
            training_step(model, trainable, None, items, marks, patches=patches)
        with watch(model, trainable, optimizer) as meter:
            training_step(model, trainable, optimizer, items, marks, patches=patches, meter=meter)
    SCRATCH.clear()
    return meter


# Bytes that one layer of VoxCPM2 needs while it is recomputed and differentiated, on top of its
# input.  The replay gives these polynomials exactly (tests/test_memory.py):
#   language model   B (131,336 L + 64 L^2) + 819,208     L positions, B sequences
#   diffusion        1,024,408 K + 557,064                K examples of 11 positions
# The constant terms are the layer's LoRA matrices cast to bfloat16; 64 L^2 is the pair of
# 16-head attention tables in bfloat16.
LM_PER_POSITION, LM_PER_PAIR, LM_LORA = 131_336, 64, 819_208
DIT_PER_EXAMPLE, DIT_LORA = 1_024_408, 557_064


def plan_bytes(config, *, text, speech, reference, batch=1, patches=128, storage="int8") -> dict:
    """Closed form of the peak with recomputation, for the official network and rank 32.

    Going back, layer l needs: everything permanent, the gradients of the layers after it,
    the inputs of the layers up to it, and its own working set.  The peak is the largest sum.
    """
    lm, dit = config.lm_config, config.dit_config
    length = text + speech + 2 + (reference + 2 if reference else 0)
    length += -length % 16
    examples = patches * batch
    model, trainable = build(config, shapes_only, "meta", storage=storage)
    owned = {id(p) for p in trainable.values()}
    size = lambda x: x.numel() * x.element_size()
    frozen = sum(size(x) for x in (*model.parameters(), *model.buffers()) if id(x) not in owned)
    learned = sum(size(p) for p in trainable.values())
    shapes = {m.q.shape for m in model.modules() if hasattr(m, "q")} if storage == "int8" else set()
    scratch = sum(2 * rows * cols for rows, cols in shapes)

    layers = []  # (input bytes, working bytes, gradient bytes) in the order in which they run
    for block, count in (("base_lm", lm.num_hidden_layers), ("residual_lm", config.residual_lm_num_layers)):
        gradient = sum(size(p) for k, p in trainable.items() if k.startswith(block)) // count
        working = batch * (LM_PER_POSITION * length + LM_PER_PAIR * length**2) + LM_LORA
        layers += [(2 * batch * length * lm.hidden_size, working, gradient)] * count
    gradient = sum(size(p) for k, p in trainable.items() if k.startswith("feat_decoder")) // dit.num_layers
    layers += [(2 * examples * 11 * dit.hidden_dim, DIT_PER_EXAMPLE * examples + DIT_LORA, gradient)] * dit.num_layers

    inputs = [sum(x for x, _, _ in layers[: i + 1]) for i in range(len(layers))]
    later = [sum(g for _, _, g in layers[i + 1 :]) for i in range(len(layers))]
    moving = max(inputs[i] + later[i] + layers[i][1] for i in range(len(layers)))
    permanent = frozen + scratch + 3 * learned  # weights, expansion buffers, LoRA and AdamW's two moments
    return dict(
        frozen=frozen, scratch=scratch, learned=learned, moments=2 * learned, moving=moving,
        total=permanent + moving, stored_inputs=inputs[-1],
    )
