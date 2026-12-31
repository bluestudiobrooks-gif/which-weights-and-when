"""Run the frozen front-end once and store what it produces.

    python -m lowmem_lora.frontend MODEL_DIR manifest.jsonl cache.pt

The audio codec, the local encoder with its projection and the text embedding hold 454
million parameters that never change.  They are used here, on the CPU, and are not needed
again: training reads their outputs from `cache.pt`.

Each line of the manifest describes one recording:

    {"id": 0, "audio": "clips/000.wav", "text": "What is said.", "session": "a",
     "held_out": false, "reference": true, "overlaps": []}

session    recordings made in the same conditions; a reference comes from the same session
held_out   never trained on, used for evaluation
reference  may be used as a voice reference (default true)
overlaps   ids of recordings that contain part of this one, excluded as its reference
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from .network import CheckpointReader, read_config, rebuild_rotary_tables
from .objective import Utterance
from .quant import COMPUTE_DTYPE

MARKS = (101, 102, 103, 104)


@dataclass
class Recording:
    id: int
    session: str
    held_out: bool
    reference: bool
    features: Utterance
    overlaps: list = field(default_factory=list)


class FrontEnd(nn.Module):
    """Codec, local encoder, its projection and the text embedding."""

    def __init__(self, model_dir):
        super().__init__()
        from transformers import LlamaTokenizerFast
        from voxcpm.model.utils import mask_multichar_chinese_tokens
        from voxcpm.modules.audiovae import AudioVAEV2
        from voxcpm.modules.locenc import VoxCPMLocEnc

        config = read_config(model_dir)
        encoder = config.lm_config.model_copy(
            update=dict(
                vocab_size=0,
                hidden_size=config.encoder_config.hidden_dim,
                intermediate_size=config.encoder_config.ffn_dim,
                num_attention_heads=config.encoder_config.num_heads,
                num_hidden_layers=config.encoder_config.num_layers,
                kv_channels=config.encoder_config.kv_channels,
            )
        )
        self.patch = config.patch_size
        self.tokenizer = mask_multichar_chinese_tokens(LlamaTokenizerFast.from_pretrained(model_dir))
        with torch.device("meta"):
            self.feat_encoder = VoxCPMLocEnc(encoder, input_dim=config.feat_dim)
            self.enc_to_lm_proj = nn.Linear(encoder.hidden_size, config.lm_config.hidden_size)
            self.embed_tokens = nn.Embedding(config.lm_config.vocab_size, config.lm_config.hidden_size)
        read = CheckpointReader(model_dir)
        for name, parameter in list(self.named_parameters()):
            stored = f"base_lm.{name}" if name.startswith("embed_tokens") else name
            parent, _, leaf = name.rpartition(".")
            value = read(stored, parameter).to(COMPUTE_DTYPE)
            setattr(self.get_submodule(parent), leaf, nn.Parameter(value, requires_grad=False))
        rebuild_rotary_tables(self, 64, "cpu")
        self.codec = AudioVAEV2(config=config.audio_vae_config)
        weights = torch.load(Path(model_dir) / "audiovae.pth", map_location="cpu", weights_only=True)
        self.codec.load_state_dict(weights.get("state_dict", weights))
        self.codec.float()
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, audio_path, text) -> Utterance:
        import librosa

        rate = self.codec.sample_rate
        audio, _ = librosa.load(audio_path, sr=rate, mono=True)
        audio = torch.from_numpy(audio)
        block = self.patch * self.codec.chunk_size
        audio = nn.functional.pad(audio, (0, -len(audio) % block))
        latents = self.codec.encode(audio[None, None], rate)[0].float()
        latents = latents.reshape(latents.shape[0], -1, self.patch).permute(1, 2, 0).contiguous()
        speech = self.enc_to_lm_proj(self.feat_encoder(latents[None].to(COMPUTE_DTYPE)))[0]
        return Utterance(latents, speech.clone(), self.embed_tokens(torch.tensor(self.tokenizer(text))))

    def marks(self) -> torch.Tensor:
        return self.embed_tokens(torch.tensor(MARKS)).clone()


def save_cache(path, marks, recordings) -> None:
    rows = [
        dict(vars(r), features=vars(r.features)) for r in recordings
    ]
    torch.save(dict(marks=marks, recordings=rows), path)


def load_cache(path):
    """Return (marks, recordings)."""
    stored = torch.load(path, map_location="cpu", weights_only=True)
    rows = [Recording(**{**row, "features": Utterance(**row["features"])}) for row in stored["recordings"]]
    return stored["marks"], rows


def main() -> None:
    if len(sys.argv) < 4 or "--help" in sys.argv:
        sys.exit(__doc__)
    model_dir, manifest, out = sys.argv[1:4]
    base = Path(manifest).parent
    rows = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    front_end = FrontEnd(model_dir)
    recordings = []
    for i, row in enumerate(rows):
        features = front_end(base / row["audio"], row["text"])
        recordings.append(
            Recording(
                id=row.get("id", i),
                session=str(row.get("session", "")),
                held_out=bool(row.get("held_out", False)),
                reference=bool(row.get("reference", True)),
                overlaps=list(row.get("overlaps", [])),
                features=features,
            )
        )
        print(f"{i + 1}/{len(rows)}  {len(features.latents)} patches, {len(features.text)} text tokens", flush=True)
    save_cache(out, front_end.marks(), recordings)


if __name__ == "__main__":
    main()
