"""A miniature VoxCPM2 with random weights: same code paths, 1.5 million parameters."""
import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lowmem_lora.network import TrainableVoxCPM2, architecture  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def official():
    return architecture()


@pytest.fixture(scope="session")
def mini(tmp_path_factory):
    """Folder with the config.json and model.safetensors of the miniature."""
    from voxcpm.model.voxcpm2 import VoxCPMConfig

    config = copy.deepcopy(architecture().model_dump())
    lm = config["lm_config"]
    lm.update(hidden_size=128, intermediate_size=256, num_attention_heads=2, num_key_value_heads=1,
              num_hidden_layers=4, kv_channels=64)
    lm["rope_scaling"].update(long_factor=[1.0] * 32, short_factor=[1.0] * 32)
    config.update(residual_lm_num_layers=2, scalar_quantization_latent_dim=64)
    config["dit_config"].update(hidden_dim=64, ffn_dim=128, num_heads=1, num_layers=3, kv_channels=64)
    folder = tmp_path_factory.mktemp("mini")
    (folder / "config.json").write_text(json.dumps(config))
    with torch.device("meta"):
        shapes = TrainableVoxCPM2(VoxCPMConfig.model_validate(config))
    generator = torch.Generator().manual_seed(0)
    weights = {}
    for name, p in shapes.named_parameters():
        value = torch.randn(p.shape, generator=generator) / p.shape[-1] ** 0.5
        weights[name] = (torch.ones(p.shape) if "norm" in name else value).to(torch.bfloat16)
    save_file(weights, folder / "model.safetensors")
    return folder
