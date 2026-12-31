"""Say new sentences with the adapted voice, in about the memory that training takes.

    python -m lowmem_lora.speak VoxCPM2 runs/first "What you want to hear." takes
    python -m lowmem_lora.speak VoxCPM2 runs/first script.txt takes --takes 8
    python -m lowmem_lora.speak VoxCPM2 none script.txt takes --reference my_voice.m4a

The last one needs no training: the released model imitates the voice of one recording.

A .txt file is read one passage per line, best of one to three sentences.  Every passage is
said several times, each time a little differently, and every take is saved on its own:
takes/01-3.wav is the third take of the first passage.  Listen to them and keep the best one of
each passage.  Repeat the command to get more: they are always different, and the ones that
exist are never replaced.  Every run prints its seed.  The same command with --seed and that
number makes the same takes.

    --reference CLIP.wav                       imitate the voice and the sound of a recording
    --after CLIP.wav --after-text "Its words"  go on from a recording, with its rhythm

The language models are those of training, in 8 bits.  The diffusion decoder runs nine times for
each patch of speech, so it stays in 16 bits: it takes 0.2 GiB more and a third less time.  The
local encoder is needed again, because it reads each patch that has just been generated.  The
codec stays on the CPU and turns every take into sound a few seconds at a time, and the text
embedding is read from the checkpoint file as it is needed.
"""
from __future__ import annotations

import argparse
import copy
import errno
import json
import random
import re
import time
from pathlib import Path

from .limits import return_freed_memory, set_limits

set_limits()
if __name__ == "__main__":
    return_freed_memory()

import torch
from safetensors.torch import load_file

from .frontend import FrontEnd, read_audio
from .network import BLOCKS, CheckpointReader, build, read_config, require_model

TOKENS_TO_PATCHES = 6  # a take is cut at 6 patches (0.96 s) per token of text, plus 10
STORAGE = {"base_lm": "int8", "residual_lm": "int8", "feat_decoder": "bf16"}
DECODED_TOGETHER = 40  # frames of the codec, 1.6 s of sound
POSITIONS = 4096  # that `build` prepares for the prompt and the speech together
PLAIN_TEXT, OTHER_DOCUMENTS = (".txt", ".md"), (".rtf", ".doc", ".docx", ".odt", ".pages", ".pdf", ".srt")


@torch.inference_mode()
def generate(model, encode, prompt, is_speech, previous, seeds, longest, *, guidance=2.0, steps=10):
    """Continue `prompt` with speech, once per seed.  Returns [(latents, finished), ...].

    prompt     (positions, width) embeddings, with ones in `is_speech` where they are speech
    previous   (4, 64) latents of the last patch of the prompt, or zeros
    encode     turns new latents into the embedding of the next position
    longest    number of patches at which a take is cut if the model has not decided to stop

    The takes share the prompt and nothing else: each has its own random numbers.
    """
    n, weight = len(seeds), model.stop_head.weight
    device, dtype = weight.device, weight.dtype
    models = (model.base_lm, model.residual_lm)
    for lm in models:
        lm.setup_cache(n, -(-(len(prompt) + longest) // 64) * 64, device, dtype)

    # The prompt goes once through both language models and fills their caches.
    prompt = prompt[None].to(device, dtype)
    speech = is_speech[None, :, None].to(device, dtype)
    hidden, cache = model.base_lm(inputs_embeds=prompt, is_causal=True)
    model.base_lm.kv_cache.fill_caches(cache)
    hidden = model.fsq_layer(hidden) * speech + hidden * (1 - speech)
    residual, cache = model.residual_lm(
        inputs_embeds=model.fusion_concat_proj(torch.cat((hidden, speech * prompt), dim=-1)), is_causal=True
    )
    model.residual_lm.kv_cache.fill_caches(cache)
    del cache
    hidden, residual = (h[:, -1].expand(n, -1) for h in (hidden, residual))
    previous = previous.T[None].expand(n, -1, -1).to(device, torch.float32)

    # From noise (time 1) to speech (time 0), in steps that become smaller towards the end.
    times = torch.linspace(1, 0, steps + 1, dtype=torch.float64)
    times = (times + torch.cos(torch.pi / 2 * times) - 1 + times).tolist()
    still = max(1, int(len(times) * 0.04))  # the official sampler does not move in the first step
    noise = [torch.Generator().manual_seed(int(seed)) for seed in seeds]
    patches, length = [], [None] * n

    for i in range(longest):
        condition = torch.cat((model.lm_to_dit_proj(hidden), model.res_to_dit_proj(residual)), dim=-1)
        condition = torch.cat((condition, torch.zeros_like(condition)))  # with the text, and without it
        before = torch.cat((previous, previous)).to(dtype)
        x = torch.stack([torch.randn(previous.shape[1:], generator=g) for g in noise]).to(device)
        for now, after in list(zip(times, times[1:]))[still:]:
            velocity = model.feat_decoder.estimator(
                torch.cat((x, x)).to(dtype),
                condition,
                torch.full((2 * n,), now, device=device, dtype=dtype),
                before,
                torch.zeros(2 * n, device=device, dtype=dtype),
            ).float()
            given, free = velocity[:n], velocity[n:]
            a, b = given.flatten(1), free.flatten(1)
            scale = ((a * b).sum(1) / ((b * b).sum(1) + 1e-8))[:, None, None]
            x = x - (now - after) * (free * scale + guidance * (given - free * scale))
        previous = x
        patch = x.transpose(1, 2)
        patches.append(patch.cpu())

        stop = model.stop_head(model.stop_actn(model.stop_proj(hidden))).argmax(-1).tolist()
        length = [i + 1 if end is None and s and i > 2 else end for end, s in zip(length, stop)]
        if all(length) or i + 1 == longest:
            break
        new = encode(patch[:, None].to(dtype))[:, 0]
        hidden = model.fsq_layer(_step(model.base_lm, new))
        residual = _step(model.residual_lm, model.fusion_concat_proj(torch.cat((hidden, new), dim=-1)))

    for lm in models:
        lm.kv_cache = None
    patches = torch.stack(patches, dim=1)
    return [(take[:end], end is not None) for take, end in zip(patches, length)]


def _step(lm, x):
    """Advance a language model by one position."""
    return lm.forward_step(x, torch.tensor([lm.kv_cache.step()], device=x.device)).clone()


def load_lora(path):
    """Trained matrices by name, their rank and their alpha, from a file or from the folder that training wrote."""
    path = Path(path)
    folder, file = (path, path / "lora_weights.safetensors") if path.is_dir() else (path.parent, path)
    trained = load_file(file)
    rank = next((len(m) for name, m in trained.items() if name.endswith("lora_A")), 0)
    settings = folder / "lora_config.json"
    settings = json.loads(settings.read_text(encoding="utf-8")).get("lora_config", {}) if settings.is_file() else {}
    return trained, rank, settings.get("alpha", rank)


class Speaker:
    """The adapted model, ready to speak."""

    def __init__(self, model_dir, lora=None, device="mps", storage=STORAGE):
        trained, rank, alpha = ({}, 0, 0) if lora is None else load_lora(lora)
        blocks = tuple(b for b in BLOCKS if any(name.startswith(f"{b}.") for name in trained))
        self.model, slots = build(
            read_config(model_dir), CheckpointReader(model_dir), device,
            storage=storage, rank=rank, alpha=alpha, train_blocks=blocks, rope_positions=POSITIONS,
        )
        if slots.keys() != trained.keys():
            raise ValueError(f"{lora} does not hold a LoRA for this model")
        with torch.no_grad():
            for name, slot in slots.items():
                slot.copy_(trained[name])
        self.model.eval()
        self.front_end = FrontEnd(model_dir)  # on the CPU
        self.encoder = copy.deepcopy(self.front_end.feat_encoder).to(device)
        self.projection = copy.deepcopy(self.front_end.enc_to_lm_proj).to(device)
        self.sample_rate = self.front_end.codec.out_sample_rate
        self._recordings = {}

    def encode(self, latents):
        return self.projection(self.encoder(latents))

    @torch.inference_mode()
    def prepare(self, text, *, reference=None, after=None, after_text=""):
        """What the model reads before it speaks: (prompt, is_speech, recording that is continued, longest)."""
        front = self.front_end
        embed = lambda words: front.embed_tokens(torch.tensor(front.tokenizer(words)))
        speech_start, _, reference_start, reference_end = front.marks().split(1)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            raise ValueError("there is nothing to say")
        pieces, context = [], None
        if reference is not None:
            pieces += [reference_start, self._latents(reference, "right"), reference_end]
        if after is None:
            pieces += [embed(text), speech_start]
        else:
            context = self._latents(after, "left")
            pieces += [embed(_join(after_text.strip(), text)), speech_start, context]
        longest = TOKENS_TO_PATCHES * len(front.tokenizer(text)) + 10
        if sum(map(len, pieces)) + longest > POSITIONS:
            raise ValueError("it is too long: write one to three sentences per passage, and use short recordings")
        is_speech = torch.cat([torch.full((len(p),), float(p.ndim == 3)) for p in pieces])
        prompt = torch.cat([front.encode(p) if p.ndim == 3 else p for p in pieces])
        return prompt, is_speech, context, longest

    @torch.inference_mode()
    def say(self, text, seeds=(1,), *, reference=None, after=None, after_text="", **options):
        """Return [(audio, finished), ...], one per seed: 48 kHz mono, and whether it ended by itself."""
        prompt, is_speech, context, longest = self.prepare(text, reference=reference, after=after, after_text=after_text)
        previous = torch.zeros(4, 64) if context is None else context[-1]
        takes = generate(self.model, self.encode, prompt, is_speech, previous, seeds, longest, **options)
        return [(self._sound(latents, context), finished) for latents, finished in takes]

    def _latents(self, recording, pad):
        """Each recording goes once through the codec."""
        key = (str(recording), pad)
        if key not in self._recordings:
            self._recordings[key] = self.front_end.latents(recording, pad=pad)
        return self._recordings[key]

    def _sound(self, latents, context):
        """Decode one take.  The codec hears the end of the recording first, and that part is dropped."""
        codec, skip = self.front_end.codec, 0
        if context is not None:
            context = context[-3:]
            latents, skip = torch.cat((context, latents)), len(context) * 4 * codec.decode_chunk_size
        with codec.streaming_decode() as decoder:  # exact: it remembers what each convolution needs
            frames = latents.reshape(-1, 64).T[None].split(DECODED_TOGETHER, dim=-1)
            return torch.cat([decoder.decode_chunk(f) for f in frames], dim=-1)[0, 0, skip:].numpy()


def _join(before, text):
    """With a space between them, except after Chinese or Japanese."""
    return before + ("" if re.search(r"[\u3000-\u9fff\uff00-\uffef]$", before) else " ") + text


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir")
    p.add_argument("lora", help='folder written by training, one of its .safetensors files, or "none"')
    p.add_argument("text", help="what to say, or a .txt file with one passage per line")
    p.add_argument("out", help="folder for the takes")
    p.add_argument("--takes", type=int, default=4, help="how many times each passage is said")
    p.add_argument("--together", type=int, default=4, help="takes generated at the same time")
    p.add_argument("--reference")
    p.add_argument("--after")
    p.add_argument("--after-text", default="")
    p.add_argument("--guidance", type=float, default=2.0, help="how closely the text and the voice are followed")
    p.add_argument("--steps", type=int, default=10, help="steps from noise to speech, of which the first is not used")
    p.add_argument("--seed", type=int, help="number that chooses the takes; a new one in every run if you do not give it")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    if a.after and not a.after_text:
        p.error("--after needs --after-text with the words of the recording")
    if min(a.takes, a.together) < 1 or a.steps < 2:
        p.error("--takes and --together start at 1, and --steps at 2")
    if a.seed is not None and not 0 <= a.seed < 2**32:
        p.error("--seed goes from 0 to 4294967295")
    if a.lora != "none" and not Path(a.lora).exists():
        p.error(f"{a.lora}: there is no trained voice here. Write none to speak without training")
    return a


def read_passages(text):
    """One passage per line of a text file, or the text itself."""
    name = text.lower()
    try:
        exists = bool(text.strip()) and Path(text).exists()
    except OSError as problem:
        if problem.errno != errno.ENAMETOOLONG:
            raise SystemExit(f"{text}: it cannot be opened ({problem.strerror})") from None
        name, exists = "", False  # longer than any name of a file: it is a sentence
    if exists and not (name.endswith(PLAIN_TEXT) and Path(text).is_file()):
        raise SystemExit(f"{text}: save it as plain text, with a name that ends in .txt")
    if exists:
        try:
            content = Path(text).read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            content = "\0"
        if "\0" in content or content.startswith("{\\rtf"):
            raise SystemExit(f"{text}: save it again as plain text, with the encoding UTF-8")
        text = content
    elif name.endswith(PLAIN_TEXT + OTHER_DOCUMENTS):
        raise SystemExit(f"{text}: there is no such file. If it is a sentence, end it with a full stop.")
    passages = [line.strip() for line in text.splitlines() if line.strip()]
    if not passages:
        raise SystemExit("there is nothing to say")
    return passages


def next_number(out, passage) -> int:
    """First free take number of a passage."""
    used = [int(f.stem.split("-")[1]) for f in Path(out).glob(f"{passage:02d}-*.wav") if f.stem.split("-")[1].isdigit()]
    return max(used, default=0) + 1


def main(argv=None) -> None:
    import soundfile

    a = parse_arguments(argv)
    passages, out = read_passages(a.text), Path(a.out)
    require_model(a.model_dir)
    try:
        for recording in filter(None, (a.reference, a.after)):
            read_audio(recording, 16000)
    except ValueError as problem:
        raise SystemExit(str(problem)) from None
    out.mkdir(parents=True, exist_ok=True)
    seed = random.randrange(10**6) if a.seed is None else a.seed
    began = time.perf_counter()
    speaker = Speaker(a.model_dir, None if a.lora == "none" else a.lora, a.device)
    print(f"ready in {time.perf_counter() - began:.0f} s, with --seed {seed}", flush=True)
    recordings = dict(reference=a.reference, after=a.after, after_text=a.after_text)
    for i, passage in enumerate(passages, 1):  # all of them, before the first one is said
        try:
            speaker.prepare(passage, **recordings)
        except ValueError as problem:
            raise SystemExit(f"passage {i}: {problem}") from None
    for i, passage in enumerate(passages, 1):
        began, seconds, first = time.perf_counter(), 0.0, next_number(out, i)
        for start in range(first, first + a.takes, a.together):
            numbers = range(start, min(start + a.together, first + a.takes))
            seeds = [seed + 1000 * (i - 1) + k - first for k in numbers]
            takes = speaker.say(passage, seeds, guidance=a.guidance, steps=a.steps, **recordings)
            for k, (audio, finished) in zip(numbers, takes):
                name = out / f"{i:02d}-{k}.wav"
                soundfile.write(name, audio, speaker.sample_rate)
                seconds += len(audio) / speaker.sample_rate
                if not finished:
                    print(f"   {name} was cut: the model did not decide to stop. Discard it.")
        print(
            f"passage {i} of {len(passages)}: takes {first} to {first + a.takes - 1}, "
            f"{seconds:.0f} s of audio in {time.perf_counter() - began:.0f} s", flush=True,
        )
    print(f"Listen to {out} and keep the best take of each passage.")


if __name__ == "__main__":
    main()
