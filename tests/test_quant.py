import torch
import torch.nn.functional as F

from lowmem_lora.quant import GROUP, SCRATCH, FrozenLinear, expand, quantize


def matrix(rows=96, cols=192, seed=0):
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * 0.03


def test_integers_reach_but_never_pass_127():
    q, _ = quantize(matrix())
    peaks = q.view(96, -1, GROUP).abs().amax(-1)
    assert int(peaks.min()) == int(peaks.max()) == 127


def test_rounding_error_is_at_most_half_a_step():
    w = matrix().double()
    grouped = w.view(96, -1, GROUP)
    step = grouped.abs().amax(-1, keepdim=True) / 127
    error = (grouped - step * torch.round(grouped / step)).abs()
    assert bool((error <= step / 2 + 1e-15).all())


def test_stored_error_respects_the_bound_with_bfloat16_rounding():
    """|w - w'| <= s/2 + (2u + u^2)|q|s + (float32 slack), with u = 2^-8 the unit roundoff of bfloat16."""
    w, u = matrix(), 2.0**-8
    q, scale = quantize(w)
    grouped = w.view(96, -1, GROUP).double()
    step = grouped.abs().amax(-1, keepdim=True) / 127
    error = (grouped - expand(q, scale).view(96, -1, GROUP).double()).abs()
    bound = step / 2 + (2 * u + u * u) * q.view(96, -1, GROUP).double().abs() * step
    assert bool((error <= bound * (1 + 1e-5)).all())


def test_storage_is_one_byte_and_one_thirty_second_per_weight():
    layer = FrozenLinear(matrix(128, 256), storage="int8")
    assert layer.frozen_bytes() == 128 * 256 * 33 // 32


def test_gradients_match_a_dense_layer_with_the_same_weights():
    w = matrix()
    layer = FrozenLinear(w, rank=8, alpha=8, storage="int8")
    torch.nn.init.normal_(layer.lora_B, std=0.01)
    dense = expand(layer.q, layer.scale).clone()
    x = torch.randn(2, 7, 192, dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    g = torch.randn_like(y)
    y.backward(g)
    x2 = x.detach().clone().requires_grad_()
    a, b = (p.detach().clone().requires_grad_() for p in (layer.lora_A, layer.lora_B))
    y2 = F.linear(x2, dense) + F.linear(F.linear(x2, a.to(x.dtype)), b.to(x.dtype))
    y2.backward(g)
    for one, two in ((y, y2), (x.grad, x2.grad), (layer.lora_A.grad, a.grad), (layer.lora_B.grad, b.grad)):
        assert torch.equal(one, two)


def test_layers_of_equal_shape_share_one_buffer_without_interfering():
    SCRATCH.clear()
    first, second = (FrozenLinear(matrix(seed=s), storage="int8") for s in (1, 2))
    x = torch.randn(3, 192, dtype=torch.bfloat16, requires_grad=True)
    a, b = first(x), second(x)
    assert len(SCRATCH.buffers) == 1
    (a.sum() + 2 * b.sum()).backward()
    ones = torch.ones_like(a)
    expected = ones @ expand(first.q, first.scale) + 2 * (ones @ expand(second.q, second.scale))
    assert torch.allclose(x.grad, expected, rtol=0.02, atol=1e-3)


def test_update_starts_at_zero():
    w = matrix()
    x = torch.randn(4, 192, dtype=torch.bfloat16)
    assert torch.equal(FrozenLinear(w, rank=8)(x), FrozenLinear(w)(x))
