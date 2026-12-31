import pytest
import torch

from lowmem_lora.memory import LiveBytes, random_utterance, simulate, watch
from lowmem_lora.network import BLOCKS, CheckpointReader, build, manage_layers, read_config
from lowmem_lora.objective import losses
from lowmem_lora.quant import COMPUTE_DTYPE

WIDTH = 128


def network(folder, *, recompute, storage="int8", blocks=BLOCKS):
    torch.manual_seed(7)
    model, trainable = build(
        read_config(folder), CheckpointReader(folder), "cpu", storage=storage, rank=8, alpha=8, train_blocks=blocks
    )
    with torch.no_grad():
        for name, p in trainable.items():
            if name.endswith("lora_B"):
                p.normal_(std=0.01)
    manage_layers(model, recompute=recompute)
    return model.train(), trainable


def batch(n=1):
    torch.manual_seed(3)
    items = [(random_utterance(6 + i, 9, WIDTH), random_utterance(5, 9, WIDTH)) for i in range(n)]
    return items, torch.randn(4, WIDTH).to(COMPUTE_DTYPE)


def gradients(model, trainable, calls):
    torch.manual_seed(11)
    total = 0.0
    for items, marks in calls:
        flow, stop = losses(model, items, marks, patches=16)
        loss = (flow + stop) * len(items) / sum(len(i) for i, _ in calls)
        loss.backward()
        total += float(loss.detach())
    grads = {k: p.grad.clone() for k, p in trainable.items()}
    for p in trainable.values():
        p.grad = None
    return total, grads


def test_recomputing_gives_exactly_the_same_gradients(mini):
    call = [batch()]
    stored = gradients(*network(mini, recompute=False), call)
    recomputed = gradients(*network(mini, recompute=True), call)
    assert stored[0] == recomputed[0]
    assert all(torch.equal(stored[1][k], recomputed[1][k]) for k in stored[1])


def test_expanding_again_gives_exactly_the_same_gradients_as_keeping_the_copy(mini):
    call = [batch()]
    ours = gradients(*network(mini, recompute=False, storage="int8"), call)
    kept = gradients(*network(mini, recompute=False, storage="int8-retained"), call)
    assert ours[0] == kept[0]
    assert all(torch.equal(ours[1][k], kept[1][k]) for k in ours[1])


def test_accumulating_equals_a_batch_up_to_rounding(mini):
    items, marks = batch(3)
    net = network(mini, recompute=True)
    together = gradients(*net, [(items, marks)])
    one_by_one = gradients(*net, [([item], marks) for item in items])
    assert together[0] == pytest.approx(one_by_one[0], rel=2e-2)
    a, b = (torch.cat([g.flatten() for g in run[1].values()]) for run in (together, one_by_one))
    assert float(torch.nn.functional.cosine_similarity(a, b, dim=0)) > 0.99


def test_untrained_blocks_receive_no_parameters(mini):
    _, trainable = network(mini, recompute=True, blocks=("residual_lm", "feat_decoder"))
    assert {k.split(".")[0] for k in trainable} == {"residual_lm", "feat_decoder"}
