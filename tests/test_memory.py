import torch

from lowmem_lora.memory import LiveBytes, plan_bytes, simulate
from lowmem_lora.network import build, shapes_only
from lowmem_lora.quant import SCRATCH

GIB = 2**30


def test_trainable_parameters_of_the_official_network(official):
    _, trainable = build(official, shapes_only, "meta", rank=32)
    assert sum(p.numel() for p in trainable.values()) == 18_087_936
    assert len(trainable) == 2 * 4 * 48


def test_counter_follows_births_and_deaths():
    with LiveBytes("cpu") as meter:
        a = torch.ones(1000)
        b = a * 2
        assert meter.total == 8000
        del a
        assert meter.total == 4000
        view = b[:10]
        del b
        assert meter.total == 4000  # the view keeps the storage alive
        del view
    assert meter.total == 0 and meter.peak == 8000


def test_eight_bits_help_only_if_the_expanded_copy_is_not_retained(official):
    peak = {s: simulate(official, storage=s, recompute=False).peak for s in ("bf16", "int8", "int8-retained")}
    assert peak["int8"] < peak["bf16"] < peak["int8-retained"]


def test_gradients_of_earlier_utterances_add_their_size_to_the_peak(official):
    first, second = (simulate(official, earlier=k).peak for k in (0, 1))
    assert second - first == 4 * 18_087_936


def test_closed_form_matches_the_replay(official):
    for shape in (dict(text=42, speech=51, reference=51), dict(text=80, speech=90, reference=82, batch=2)):
        for storage in ("int8", "bf16"):
            replay = simulate(official, storage=storage, recompute=True, **shape).peak
            assert abs(plan_bytes(official, storage=storage, **shape)["total"] / replay - 1) < 0.02
    SCRATCH.clear()


def test_working_set_of_a_layer_is_the_stated_polynomial(official):
    from lowmem_lora import memory

    working = 1 + memory.KINDS.index("working")
    for total, patches, batch in ((64, 64, 1), (128, 128, 1), (256, 32, 1), (128, 16, 2)):
        text = total * 3 // 10
        speech = (total - text - 4) // 2
        meter = simulate(official, text=text, speech=speech, reference=total - text - 4 - speech,
                         patches=patches, batch=batch)
        seen = {}
        for row in meter.timeline:
            seen[row[0]] = max(seen.get(row[0], 0), row[working])
        lm = batch * (memory.LM_PER_POSITION * total + memory.LM_PER_PAIR * total**2) + memory.LM_LORA
        assert seen["backward:base_lm.5"] == lm
        dit = memory.DIT_PER_EXAMPLE * patches * batch + memory.DIT_LORA
        assert abs(seen["backward:feat_decoder.5"] - dit) <= 8
