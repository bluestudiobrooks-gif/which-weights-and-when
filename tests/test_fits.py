"""The short answer to "can this computer train it?" agrees with the published numbers."""
import json
from pathlib import Path

import pytest

from lowmem_lora import fits

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_memory_needed_is_the_simulated_one():
    published = json.loads((RESULTS / "memory_simulated.json").read_text())["accumulated"]["int8, recompute"]["peak"]
    assert fits.needed(8.2) == pytest.approx(published / 2**30, abs=0.01)


@pytest.mark.parametrize(
    "memory, needs, answer",
    [(16, 2.4, "It fits."), (8, 2.4, "It fits with little to spare."), (8, 4.5, "It does not fit.")],
)
def test_answer(monkeypatch, capsys, memory, needs, answer):
    monkeypatch.setattr(fits, "needed", lambda seconds: needs)
    fits.main(["--memory", str(memory)])
    assert answer in capsys.readouterr().out
