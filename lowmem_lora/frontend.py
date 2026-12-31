"""Run the frozen front-end once and store what it produces.

    python -m lowmem_lora.frontend MODEL_DIR manifest.jsonl cache.pt

The audio codec, the local encoder with its projection and the text embedding hold 454
million parameters that never change.  They are used here, on the CPU, so that training does
not have to load them: it reads their outputs from `cache.pt`.

Each line of the manifest describes one recording:

    {"id": 0, "audio": "clips/000.wav", "text": "What is said.", "session": "a",
     "held_out": false, "reference": true, "overlaps": []}

audio      WAV, FLAC or MP3, of up to 30 seconds; on a Mac, also the .m4a files of Voice Memos
session    recordings made in the same conditions; a reference comes from the same session
held_out   never trained on, used for evaluation
reference  may be used as a voice reference (default true)
overlaps   ids of recordings that contain part of this one, excluded as its reference
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .limits import return_freed_memory

if __name__ == "__main__":
    return_freed_memory()

import torch
from torch import nn

from .network import CheckpointReader, read_config, rebuild_rotary_tables, require_model
from .objective import Utterance
from .quant import COMPUTE_DTYPE

MARKS = (101, 102, 103, 104)
LONGEST = 30  # seconds of a recording: the codec takes about 60 MB of memory for each one
CONVERTED_BY_MACOS = (".m4a", ".aac", ".caf", ".qta")


@dataclass
class Recording:
    id: int
    session: str
    held_out: bool
    reference: bool
    features: Utterance
    overlaps: list = field(default_factory=list)


def read_audio(path, rate):
    """Mono samples at `rate`.  What Voice Memos records (.m4a) is first converted by a tool of macOS."""
    import librosa

    if not Path(path).is_file():
        raise ValueError(f"{path}: there is no such file")
    try:
        with tempfile.TemporaryDirectory() as folder:
            readable = path
            if sys.platform == "darwin" and Path(path).suffix.lower() in CONVERTED_BY_MACOS:
                readable = Path(folder) / "converted.wav"
                command = ["afconvert", "-f", "WAVE", "-d", "LEF32", str(path), str(readable)]
                subprocess.run(command, check=True, capture_output=True)
            audio = librosa.load(readable, sr=rate, mono=True)[0]
    except Exception as problem:  # three libraries and a program, each with its own errors
        raise ValueError(f"{path}: it cannot be read as a recording") from problem
    seconds = len(audio) // rate
    if len(audio) == 0 or seconds > LONGEST:
        raise ValueError(f"{path}: it lasts {seconds} s. Use recordings of up to {LONGEST} seconds")
    return audio


def read_manifest(path) -> list[dict]:
    """The rows of a manifest.  Every line and every recording is checked before the work begins."""
    if not Path(path).is_file():
        raise SystemExit(f"{path}: there is no such file")
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").split("\n")
    except UnicodeDecodeError:
        raise SystemExit(f"{path}: save it again as plain text, with the encoding UTF-8") from None
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            read_audio(Path(path).parent / row["audio"], 16000)
            if not row["text"].strip():
                raise ValueError("the text is empty")
            if not isinstance(row.get("id", 0), int) or not isinstance(row.get("overlaps", []), list):
                raise ValueError('"id" is a whole number, and "overlaps" is a list of them')
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            form = '{"audio": "clips/000.wav", "text": "What is said."}'
            raise SystemExit(f"{path}, line {number}: each line is one object, like {form}") from None
        except ValueError as problem:
            raise SystemExit(f"{path}, line {number}: {problem}") from None
        rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: it has no lines")
    if all(row.get("held_out") for row in rows):
        raise SystemExit(f'{path}: no recording is left for training. Take "held_out" away from some of them')
    if not any(row.get("held_out") for row in rows):
        print('No recording has "held_out": true, so training cannot tell whether it improves on new sentences.')
    return rows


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
        weights = torch.load(Path(model_dir) / "audiovae.pth", map_location="cpu", weights_only=True, mmap=True)
        self.codec.load_state_dict(weights.get("state_dict", weights))
        self.codec.float()
        for module in self.codec.modules():  # keep each matrix once, not also as direction and size
            if hasattr(module, "weight_g"):
                nn.utils.remove_weight_norm(module)
        self.eval().requires_grad_(False)

    def latents(self, audio_path, pad="right") -> torch.Tensor:
        """Codec latents of a recording, (patches, 4, 64), with silence added to fill the last patch."""
        rate = self.codec.sample_rate
        audio = torch.from_numpy(read_audio(audio_path, rate))
        missing = -len(audio) % (self.patch * self.codec.chunk_size)
        audio = nn.functional.pad(audio, (0, missing) if pad == "right" else (missing, 0))
        latents = self.codec.encode(audio[None, None], rate)[0].float()
        return latents.reshape(latents.shape[0], -1, self.patch).permute(1, 2, 0).contiguous()

    def encode(self, latents) -> torch.Tensor:
        """What the language model receives for each patch, (patches, width)."""
        return self.enc_to_lm_proj(self.feat_encoder(latents[None].to(COMPUTE_DTYPE)))[0]

    @torch.no_grad()
    def forward(self, audio_path, text) -> Utterance:
        latents = self.latents(audio_path)
        return Utterance(latents, self.encode(latents).clone(), self.embed_tokens(torch.tensor(self.tokenizer(text))))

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
    require_model(model_dir)
    base, rows = Path(manifest).parent, read_manifest(manifest)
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
