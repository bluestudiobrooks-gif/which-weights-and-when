"""Sequence assembly and training objective of VoxCPM2.

One sequence is  [103 reference 104] text [101 speech 102].  Numbers are the special
tokens of the official model; the reference is optional.  Text positions carry text
embeddings and speech positions carry one encoded patch of 160 ms each.

The diffusion decoder is trained on `patches` positions drawn at random from each
utterance, not on every position: the size of its batch is a constant that we choose.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F



@dataclass
class Utterance:
    """Outputs of the frozen front-end for one recording, computed once (see frontend.py)."""

    latents: torch.Tensor  # (patches, 4, 64)  codec latents, float32
    speech: torch.Tensor  # (patches, 2048)   encoded patches, bfloat16
    text: torch.Tensor  # (tokens, 2048)    text embeddings, bfloat16


def assemble(target: Utterance, marks: torch.Tensor, reference: Utterance | None = None, multiple: int = 16):
    """Return (embeddings, is_speech, start, length) for one utterance.

    `marks` holds the embeddings of tokens 101 to 104.  Lengths are rounded up to a
    multiple of 16 so that few distinct shapes occur.
    """
    speech_start, speech_end, ref_start, ref_end = (marks[i : i + 1] for i in range(4))
    pieces, is_speech = [], []
    if reference is not None:
        pieces += [ref_start, reference.speech, ref_end]
        is_speech += [0] + [1] * len(reference.speech) + [0]
    start = len(is_speech) + len(target.text) + 1
    pieces += [target.text, speech_start, target.speech, speech_end]
    is_speech += [0] * (len(target.text) + 1) + [1] * len(target.speech) + [0]
    pad = -len(is_speech) % multiple
    embeddings = F.pad(torch.cat(pieces), (0, 0, 0, pad))
    return embeddings, torch.tensor(is_speech + [0] * pad), start, len(target.speech)


def shift_right(hidden: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.zeros_like(hidden[:, :1]), hidden[:, :-1]), dim=1)


def language_states(model, embeddings, is_speech):
    """Outputs of the two language models, each shifted one position to the right."""
    speech = is_speech[..., None].to(embeddings.device, embeddings.dtype)
    hidden, _ = model.base_lm(inputs_embeds=embeddings, is_causal=True)
    hidden = model.fsq_layer(hidden) * speech + hidden * (1 - speech)
    fused = model.fusion_concat_proj(torch.cat((hidden, speech * embeddings), dim=-1))
    residual, _ = model.residual_lm(inputs_embeds=fused, is_causal=True)
    return shift_right(hidden), shift_right(residual)


def _join(parts):
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def losses(model, batch, marks, *, patches=128, generator=None, drop_condition=0.1):
    """Return (flow-matching loss, stop loss), averaged over `batch`.

    `batch` is a list of (target, reference or None).  Sequences are padded on the
    right; attention is causal, so padding cannot change the positions before it and
    no mask is needed.  Random numbers are drawn utterance by utterance: a batch of B
    and B accumulated steps of one utterance see the same draws.

    With `generator`, positions are visited in order and the condition is never dropped:
    the held-out loss is then the same random experiment at every evaluation.
    """
    device, dtype = model.stop_head.weight.device, model.stop_head.weight.dtype
    sequences = [assemble(target, marks, reference) for target, reference in batch]
    longest = max(len(flags) for _, flags, _, _ in sequences)
    embeddings = torch.stack([F.pad(e, (0, 0, 0, longest - len(e))) for e, _, _, _ in sequences])
    is_speech = torch.stack([F.pad(f, (0, longest - len(f))) for _, f, _, _ in sequences])
    hidden, residual = language_states(model, embeddings.to(device, dtype), is_speech)

    conditions, noisies, previouses, times, velocities, stops = [], [], [], [], [], []
    for i, ((target, _), (_, _, start, length)) in enumerate(zip(batch, sequences)):
        here = (slice(i, i + 1), slice(start, start + length))
        condition = torch.cat(
            (model.lm_to_dit_proj(hidden[here]), model.res_to_dit_proj(residual[here])), dim=-1
        )[0]
        latents = target.latents
        before = torch.cat((torch.zeros_like(latents[:1]), latents[:-1]))
        if generator is None:
            index = torch.randint(0, length, (patches,))
        else:
            index = torch.arange(patches) % length
        # not condition[index]: where a position is drawn twice, PyTorch adds the two gradients on
        # an Apple GPU in an order that changes from run to run
        condition = condition.index_select(0, index.to(device))
        clean = latents[index.to(latents.device)].transpose(1, 2)
        previous = before[index.to(latents.device)].transpose(1, 2)
        time = torch.sigmoid(torch.randn(patches, generator=generator) - 0.4).to(latents.device)
        noise = torch.randn(clean.shape, generator=generator).to(latents.device)
        noisy = (1 - time)[:, None, None] * clean + time[:, None, None] * noise
        if generator is None:
            keep = torch.rand(patches) > drop_condition
            condition = condition * keep.to(device, dtype)[:, None]
        conditions.append(condition)
        noisies.append(noisy.to(device, dtype))
        previouses.append(previous.to(device, dtype))
        times.append(time.to(device, dtype))
        velocities.append((noise - clean).to(device))

        logits = model.stop_head(model.stop_actn(model.stop_proj(hidden[here])))[0].float()
        last = torch.zeros(length, dtype=torch.long)
        last[-1] = 1
        stops.append(F.cross_entropy(logits, last.to(device)))

    predicted = model.feat_decoder.estimator(
        _join(noisies),
        _join(conditions),
        _join(times),
        _join(previouses),
        dt=torch.zeros(patches * len(batch), device=device, dtype=dtype),
    )
    flow = ((predicted.float() - _join(velocities)) ** 2).mean()
    return flow, stops[0] if len(stops) == 1 else torch.stack(stops).mean()
