"""The part of VoxCPM2 that must be on the device while training, loaded one matrix at a time.

VoxCPM2 has 2.29 billion parameters in its main checkpoint.  Three pieces only turn
audio and text into the inputs of the language model: the audio codec, the local
encoder and the text embedding.  They stay frozen, so their outputs never change;
`frontend.py` computes them once and they are absent here.

What remains is built on the "meta" device, which allocates nothing, and is then
filled from the checkpoint one tensor at a time: read, quantize, send, forget.  At
no moment are two copies of the model in memory.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from voxcpm.model.voxcpm2 import VoxCPMConfig
from voxcpm.modules.layers.scalar_quantization_layer import ScalarQuantizationLayer
from voxcpm.modules.locdit.local_dit_v2 import VoxCPMLocDiT
from voxcpm.modules.minicpm4 import MiniCPMModel

from .quant import COMPUTE_DTYPE, FrozenLinear

BLOCKS = ("base_lm", "residual_lm", "feat_decoder")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class _Decoder(nn.Module):
    """Holds the diffusion transformer under the name it has in the checkpoint."""

    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator


class TrainableVoxCPM2(nn.Module):
    """Language model, residual model, diffusion decoder and the projections between them.

    Submodule names match the published checkpoint.
    """

    def __init__(self, config: VoxCPMConfig):
        super().__init__()
        lm, dit = config.lm_config, config.dit_config
        width, dit_width = lm.hidden_size, dit.hidden_dim
        self.config = config
        self.base_lm = MiniCPMModel(lm.model_copy(update=dict(vocab_size=0)))
        self.residual_lm = MiniCPMModel(
            lm.model_copy(
                update=dict(
                    vocab_size=0,
                    num_hidden_layers=config.residual_lm_num_layers,
                    no_rope=config.residual_lm_no_rope,
                )
            )
        )
        dit_config = lm.model_copy(
            update=dict(
                vocab_size=0,
                hidden_size=dit_width,
                intermediate_size=dit.ffn_dim,
                num_attention_heads=dit.num_heads,
                num_hidden_layers=dit.num_layers,
                kv_channels=dit.kv_channels,
            )
        )
        self.feat_decoder = _Decoder(VoxCPMLocDiT(dit_config, in_channels=config.feat_dim))
        self.fsq_layer = ScalarQuantizationLayer(
            width, width, config.scalar_quantization_latent_dim, config.scalar_quantization_scale
        )
        self.lm_to_dit_proj = nn.Linear(width, dit_width)
        self.res_to_dit_proj = nn.Linear(width, dit_width)
        self.fusion_concat_proj = nn.Linear(2 * width, width)
        self.stop_proj = nn.Linear(width, width)
        self.stop_actn = nn.SiLU()
        self.stop_head = nn.Linear(width, 2, bias=False)

    def transformer_layers(self, blocks=BLOCKS):
        """Yield (name, layer) for the 48 transformer layers, in the order in which they run."""
        stacks = {
            "base_lm": self.base_lm.layers,
            "residual_lm": self.residual_lm.layers,
            "feat_decoder": self.feat_decoder.estimator.decoder.layers,
        }
        for block in blocks:
            for i, layer in enumerate(stacks[block]):
                yield f"{block}.{i}", layer


def require_model(model_dir: str | Path, files=("config.json", "model.safetensors", "audiovae.pth")) -> None:
    """Stop with a clear message if the model is not there, or only a part of it."""
    missing = [f for f in files if not (Path(model_dir) / f).is_file()]
    if missing:
        raise SystemExit(
            f"{model_dir}: the model is not here, or its download was interrupted ({', '.join(missing)} missing). "
            "Go to the folder that contains it, or repeat the command that downloads it."
        )


def read_config(model_dir: str | Path) -> VoxCPMConfig:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return VoxCPMConfig.model_validate(config)


def architecture() -> VoxCPMConfig:
    """Configuration of the released VoxCPM2, copied from its repository (Apache-2.0)."""
    text = (Path(__file__).parent / "voxcpm2_config.json").read_text(encoding="utf-8")
    return VoxCPMConfig.model_validate(json.loads(text))


class CheckpointReader:
    """Reads tensors from the official safetensors file, one at a time."""

    def __init__(self, model_dir: str | Path):
        from safetensors import safe_open

        self.file = safe_open(str(Path(model_dir) / "model.safetensors"), "pt", device="cpu")

    def __call__(self, name: str, like: torch.Tensor) -> torch.Tensor:
        tensor = self.file.get_tensor(name)
        if tensor.shape != like.shape:
            raise ValueError(f"{name}: {tuple(tensor.shape)} in the file, {tuple(like.shape)} expected")
        return tensor


def shapes_only(name: str, like: torch.Tensor) -> torch.Tensor:
    """Stand-in for `CheckpointReader` that carries shapes and no data (memory simulator)."""
    return torch.empty(like.shape, dtype=COMPUTE_DTYPE, device="meta")


def rebuild_rotary_tables(model: nn.Module, positions: int, device: str, dtype=COMPUTE_DTYPE) -> None:
    """Fill the rotary tables of a network created on "meta", for the positions in use.

    The official code keeps 32,768 positions; a table that short costs 1 MB instead of 8.
    """
    for module in model.modules():
        if hasattr(module, "_set_cos_sin_cache"):
            steps = torch.arange(0, module.dim, 2, device="cpu").float()
            module.inv_freq = 1.0 / (module.base ** (steps / module.dim))
            module._set_cos_sin_cache(positions, "cpu", torch.float32)
            for key in ("inv_freq", "cos_cached", "sin_cached"):
                setattr(module, key, getattr(module, key).to(dtype).to(device))


def build(
    config: VoxCPMConfig,
    read,
    device: str,
    *,
    storage: str | dict = "int8",
    rank: int = 32,
    alpha: float = 32.0,
    train_blocks=BLOCKS,
    rope_positions: int = 4096,
) -> tuple[TrainableVoxCPM2, dict[str, nn.Parameter]]:
    """Create the network on `device`.  Returns it with its trainable parameters by name.

    storage  one of `quant.STORAGE_MODES`, or a dictionary with one for each block
    """
    with torch.device("meta"):
        model = TrainableVoxCPM2(config)
    trainable: dict[str, nn.Parameter] = {}
    for block in BLOCKS:
        root = getattr(model, block)
        for name, module in list(root.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            parent_name, _, leaf = name.rpartition(".")
            full = f"{block}.{name}"
            weight = read(f"{full}.weight", module.weight)
            bias = None if module.bias is None else read(f"{full}.bias", module.bias)
            layer = FrozenLinear(
                weight,
                bias,
                rank=rank if leaf in LORA_TARGETS and block in train_blocks else 0,
                alpha=alpha,
                storage=storage if isinstance(storage, str) else storage[block],
                device=device,
            )
            del weight, bias
            setattr(root.get_submodule(parent_name), leaf, layer)
            if layer.rank:
                trainable[f"{full}.lora_A"] = layer.lora_A
                trainable[f"{full}.lora_B"] = layer.lora_B
    # Everything that is not a quantized matrix: norms and the small projections, in bfloat16.
    for name, parameter in list(model.named_parameters()):
        if name in trainable:
            continue
        parent_name, _, leaf = name.rpartition(".")
        value = read(name, parameter).to(COMPUTE_DTYPE).to(device)
        setattr(model.get_submodule(parent_name), leaf, nn.Parameter(value, requires_grad=False))
    rebuild_rotary_tables(model, rope_positions, device)
    return model, trainable


def in_float32(model: TrainableVoxCPM2, positions: int = 4096) -> TrainableVoxCPM2:
    """Turn a network built with storage="bf16" into a float32 reference, twice as large."""
    device = str(model.stop_head.weight.device)
    model.float()
    rebuild_rotary_tables(model, positions, device, torch.float32)
    return model


def manage_layers(model: TrainableVoxCPM2, *, recompute: bool = True, wait: bool = False) -> None:
    """Decide what each transformer layer leaves in memory.  Can be called again to change it.

    recompute  Keep only the input of the layer; rebuild its interior on the way back.
    wait       Before each layer, wait until an Apple GPU has finished everything queued so far.
               PyTorch reuses a freed buffer at once, but it can return memory to the system
               only when no queued command refers to it.
    """
    wait = wait and model.stop_head.weight.device.type == "mps"
    for _, layer in model.transformer_layers():
        if not hasattr(layer, "interior"):
            layer.interior = layer.forward
        interior = layer.interior

        def run(*args, _interior=interior, **kwargs):
            if wait:
                torch.mps.synchronize()
            return _interior(*args, **kwargs)

        def forward(*args, _run=run, **kwargs):
            if recompute and torch.is_grad_enabled():
                return checkpoint(_run, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
            return _run(*args, **kwargs)

        layer.forward = forward
