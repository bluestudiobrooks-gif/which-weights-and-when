"""The algorithm that generates speech is that of the official package: in 32 bits it gives the same result."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile
import torch
from safetensors.torch import load_file, save_file

from lowmem_lora import limits, speak
from lowmem_lora.frontend import read_audio
from lowmem_lora.limits import recommended_limits
from lowmem_lora.network import BLOCKS, CheckpointReader, build, in_float32, read_config
from lowmem_lora.quant import FrozenLinear

SEEDS, LONGEST = (3, 8), 12


class NoCodec:
    """The official model only asks the codec for these numbers when it is created."""

    chunk_size, decode_chunk_size, sample_rate, out_sample_rate, latent_dim = 640, 1920, 16000, 48000, 64


@pytest.fixture(scope="module")
def official_mini(mini, tmp_path_factory):
    """The miniature inside the official class, in 32 bits, with random weights for the parts training lacks."""
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    config = json.loads((mini / "config.json").read_text())
    config["lm_config"]["vocab_size"] = 120
    config["encoder_config"].update(hidden_dim=64, ffn_dim=128, num_heads=1, num_layers=2, kv_channels=64)
    config.update(max_length=256, dtype="float32")

    def create(lora=None):
        settings = type(read_config(mini)).model_validate(config)
        torch.manual_seed(5)
        model = VoxCPM2Model(settings, SimpleNamespace(vocab={}), NoCodec(), lora, device="cpu").float()
        missing, unexpected = model.load_state_dict(load_file(mini / "model.safetensors"), strict=False)
        assert not unexpected
        return model.eval()

    return create


@pytest.fixture(scope="module")
def random_lora(mini, tmp_path_factory):
    """A LoRA in which every matrix is random, saved as training saves it."""
    _, trainable = build(read_config(mini), CheckpointReader(mini), "cpu", rank=4, alpha=4)
    generator = torch.Generator().manual_seed(1)
    folder = tmp_path_factory.mktemp("lora")
    save_file({k: torch.randn(p.shape, generator=generator) * 0.05 for k, p in trainable.items()}, folder / "lora_weights.safetensors")
    return folder


def ours(mini, lora=None):
    trained = {} if lora is None else speak.load_lora(lora)[0]
    model, slots = build(read_config(mini), CheckpointReader(mini), "cpu", storage="bf16", rank=4 if trained else 0,
                         alpha=4, train_blocks=BLOCKS if trained else ())
    with torch.no_grad():
        for name, slot in slots.items():
            slot.copy_(trained[name])
    return in_float32(model).eval()


def example(official, continued):
    """[103 reference 104] text [101], then the recording that is continued, if any."""
    generator = torch.Generator().manual_seed(2)
    reference, recording = (torch.randn(n, 4, 64, generator=generator) for n in (5, 4))
    tokens = [103] + [0] * 5 + [104, 7, 9, 11, 13, 101]
    latents = torch.zeros(len(tokens), 4, 64)
    latents[1:6] = reference
    is_speech = torch.tensor([0.0] + [1.0] * 5 + [0.0] * 6)
    if continued:
        tokens, latents = tokens + [0] * 4, torch.cat((latents, recording))
        is_speech = torch.cat((is_speech, torch.ones(4)))
    tokens = torch.tensor(tokens)
    with torch.no_grad():
        text = official.base_lm.embed_tokens(tokens)
        speech = official.enc_to_lm_proj(official.feat_encoder(latents[None]))[0]
    prompt = torch.where(is_speech[:, None] > 0, speech, text)
    return tokens, latents, is_speech, prompt


def official_take(official, tokens, latents, is_speech, seed, monkeypatch):
    """Run the official loop with the noise that `seed` gives here."""
    generator = torch.Generator().manual_seed(seed)
    draw = torch.randn
    monkeypatch.setattr(torch, "randn", lambda size, **_: draw(size[1:], generator=generator)[None])
    try:
        return official.inference(
            tokens[None], 1 - is_speech[None], latents[None], is_speech[None],
            min_len=2, max_len=LONGEST, inference_timesteps=10, cfg_value=2.0,
        )[1]
    finally:
        monkeypatch.setattr(torch, "randn", draw)


@pytest.mark.parametrize("continued", (False, True), ids=("from the start", "continuing a recording"))
@pytest.mark.parametrize("adapted", (False, True), ids=("released voice", "adapted voice"))
def test_same_speech_as_the_official_package(mini, official_mini, random_lora, monkeypatch, continued, adapted):
    from voxcpm.model.voxcpm2 import LoRAConfig

    lora = random_lora if adapted else None
    official = official_mini(LoRAConfig(enable_lm=True, enable_dit=True, r=4, alpha=4) if adapted else None)
    if adapted:
        official.load_lora_weights(str(random_lora))
    tokens, latents, is_speech, prompt = example(official, continued)
    encode = lambda x: official.enc_to_lm_proj(official.feat_encoder(x))
    takes = speak.generate(ours(mini, lora), encode, prompt, is_speech, latents[-1], SEEDS, LONGEST)
    for seed, (take, _) in zip(SEEDS, takes):
        expected = official_take(official, tokens, latents, is_speech, seed, monkeypatch)
        torch.testing.assert_close(take, expected, atol=1e-4, rtol=1e-4)  # and it ends at the same patch


def test_every_take_ends_where_the_official_package_ends_it(mini, official_mini, monkeypatch):
    """Together, although each one decides to stop at a different moment."""
    official, model = official_mini(), ours(mini)
    tokens, latents, is_speech, prompt = example(official, False)
    encode = lambda x: official.enc_to_lm_proj(official.feat_encoder(x))
    lengths = set()
    for k in range(4):
        head = torch.randn(model.stop_head.weight.shape, generator=torch.Generator().manual_seed(k))
        for m in (official, model):
            m.stop_head.weight.data.copy_(head)
        takes = speak.generate(model, encode, prompt, is_speech, latents[-1], (1, 2, 3), LONGEST)
        for seed, (take, finished) in zip((1, 2, 3), takes):
            expected = official_take(official, tokens, latents, is_speech, seed, monkeypatch)
            torch.testing.assert_close(take, expected, atol=1e-4, rtol=1e-4)
            assert finished or len(take) == LONGEST
            lengths.add((len(take), finished))
    assert {finished for _, finished in lengths} == {True, False} and len(lengths) > 2, lengths


class PlainFrontEnd:
    """A token is embedded as its number, and every patch of a recording as a negative one."""

    tokenizer = staticmethod(lambda words: [ord(c) for c in words])

    def marks(self):
        return torch.tensor([[101.0], [102.0], [103.0], [104.0]])

    def embed_tokens(self, tokens):
        return tokens.float()[:, None]

    def latents(self, recording, pad):
        return torch.full((2, 4, 64), {"left": -1.0, "right": -2.0}[pad])

    def encode(self, latents):
        return latents[:, 0, :1]


@pytest.fixture
def speaker():
    speaker = object.__new__(speak.Speaker)
    speaker.front_end, speaker._recordings = PlainFrontEnd(), {}
    return speaker


def test_what_the_model_reads_before_it_speaks(speaker):
    """In the order of the official package: [103 reference 104] words [101] recording that is continued."""
    words = lambda text: [ord(c) for c in text]
    prompt, is_speech, context, longest = speaker.prepare(" a \n b", reference="r.wav", after="c.wav", after_text="cd ")
    assert prompt[:, 0].tolist() == [103, -2, -2, 104, *words("cd a b"), 101, -1, -1]
    assert is_speech.tolist() == [0, 1, 1, 0, *[0] * 6, 0, 1, 1]
    assert len(context) == 2 and longest == 6 * 3 + 10
    prompt, is_speech, context, _ = speaker.prepare("a")
    assert prompt[:, 0].tolist() == [97, 101] and context is None and not is_speech.any()
    prompt, *_ = speaker.prepare("世界", after="c.wav", after_text="你好。")  # no space in Chinese
    assert prompt[:5, 0].tolist() == words("你好。世界")


def test_a_passage_that_is_too_long_or_empty_is_refused(speaker):
    speaker.prepare("a" * 580)
    for text in ("a" * 600, "  "):
        with pytest.raises(ValueError):
            speaker.prepare(text)


def test_rank_and_strength_come_with_the_weights(random_lora, tmp_path):
    assert speak.load_lora(random_lora)[1:] == (4, 4)
    for f in random_lora.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "lora_config.json").write_text(json.dumps({"lora_config": {"r": 4, "alpha": 8}}))
    assert speak.load_lora(tmp_path)[1:] == speak.load_lora(tmp_path / "lora_weights.safetensors")[1:] == (4, 8)


def test_passages_come_from_the_command_line_or_from_a_file(tmp_path):
    file = tmp_path / "my script.TXT"
    file.write_text("First passage.\n\n  Second one.  \n", encoding="utf-8-sig")
    assert speak.read_passages(str(file)) == ["First passage.", "Second one."]
    assert speak.read_passages("Only this.") == ["Only this."]


def test_a_sentence_may_end_like_a_file_if_no_file_has_so_long_a_name():
    sentence = "word " * 60 + "script.txt"
    assert speak.read_passages(sentence) == [sentence]


@pytest.mark.parametrize("name, content", [
    ("missing.txt", None), ("missing.rtf", None), ("script.rtf", b"{}"), ("script", b"Hello."), ("script.srt", b"1"),
    ("empty.txt", b" \n"), ("old mac.txt", "mañana".encode("mac_roman")), ("renamed.txt", b"{\\rtf1\\ansi Hello.}"),
    ("two bytes.txt", "Hello.".encode("utf-16-le")),
])
def test_a_file_that_cannot_be_read_is_never_said_aloud(tmp_path, name, content):
    if content is not None:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(SystemExit):
        speak.read_passages(str(tmp_path / name))


def test_takes_are_never_replaced(tmp_path):
    assert speak.next_number(tmp_path, 1) == 1
    for name in ("01-1.wav", "01-12.wav", "02-3.wav"):
        (tmp_path / name).touch()
    assert [speak.next_number(tmp_path, i) for i in (1, 2, 3)] == [13, 4, 1]


class Recorder:
    """Stands in for the model and writes down what it is asked to say."""

    sample_rate, asked = 48000, []

    def __init__(self, *_):
        self.asked.clear()

    def prepare(self, passage, **_):
        pass

    def say(self, passage, seeds, **_):
        self.asked.extend((passage, seed) for seed in seeds)
        return [(np.zeros(10), True) for _ in seeds]


def test_repeating_the_command_gives_other_takes_even_if_the_first_ones_were_deleted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(speak, "Speaker", Recorder)
    monkeypatch.setattr(speak, "require_model", lambda _: None)
    (tmp_path / "script.txt").write_text("One.\nTwo.")

    def run(*options):
        speak.main(["model", "none", str(tmp_path / "script.txt"), str(tmp_path / "takes"), "--takes", "3", "--together", "2", *options])
        return list(Recorder.asked), capsys.readouterr().out

    first, printed = run()
    assert len(set(first)) == 6 and len({seed for _, seed in first}) == 6
    for take in (tmp_path / "takes").iterdir():
        take.unlink()
    second, _ = run()
    assert not set(first) & set(second)
    seed = printed.split("--seed ")[1].split()[0]
    assert run("--seed", seed)[0] == first  # and they are added to those of the second run
    assert len(list((tmp_path / "takes").iterdir())) == 12


def test_a_file_that_cannot_be_opened_is_never_said_aloud(tmp_path):
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked/script.txt").write_text("Hello.")
    (tmp_path / "locked").chmod(0)
    try:
        if os.access(tmp_path / "locked/script.txt", os.R_OK):
            pytest.skip("this user can open everything")
        with pytest.raises(SystemExit, match="cannot be opened"):
            speak.read_passages(str(tmp_path / "locked/script.txt"))
    finally:
        (tmp_path / "locked").chmod(0o700)


@pytest.mark.parametrize("wrong", (["--steps", "1"], ["--takes", "0"], ["--after", "a.wav"], ["--seed", "-1"], ["--seed", str(2**64)]))
def test_options_without_sense_are_refused(wrong):
    with pytest.raises(SystemExit):
        speak.parse_arguments(["model", "none", "Hello.", "takes", *wrong])


def test_what_is_missing_is_said_before_the_model_is_loaded(mini, tmp_path, monkeypatch):
    monkeypatch.setattr(speak, "Speaker", None)
    with pytest.raises(SystemExit, match="interrupted.*audiovae.pth"):  # the miniature has no codec
        speak.main([str(mini), "none", "Hello.", str(tmp_path / "takes")])
    monkeypatch.setattr(speak, "require_model", lambda _: None)
    with pytest.raises(SystemExit, match="missing.m4a: there is no such file"):
        speak.main([str(mini), "none", "Hello.", str(tmp_path / "takes"), "--reference", str(tmp_path / "missing.m4a")])
    with pytest.raises(SystemExit):
        speak.parse_arguments([str(mini), str(tmp_path / "no voice"), "Hello.", "takes"])
    assert not (tmp_path / "takes").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="afconvert is part of macOS")
def test_recordings_of_voice_memos_are_read(tmp_path):
    tone = np.sin(np.arange(32000) * 2 * np.pi * 220 / 16000) * 0.3
    soundfile.write(tmp_path / "tone.wav", tone, 16000)
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", tmp_path / "tone.wav", tmp_path / "tone.m4a"], check=True)
    read = read_audio(tmp_path / "tone.m4a", 16000)
    assert len(read) == pytest.approx(32000, abs=3200)
    assert np.abs(np.fft.rfft(read)).argmax() * 16000 / len(read) == pytest.approx(220, abs=2)


def test_limits_change_with_the_memory():
    assert recommended_limits(16) == (0.15, 0.45)
    assert recommended_limits(8) == (0.25, 0.80)


def test_other_systems_do_not_need_the_limits_of_apple(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr("os.sysconf")
    limits.set_limits()


@pytest.mark.skipif(sys.platform != "darwin", reason="a setting of macOS")
def test_freed_memory_is_returned(tmp_path):
    """The program starts again once, with the same arguments, and then keeps nothing that was freed."""
    script = tmp_path / "script.py"
    script.write_text(
        "import os, sys\n"
        "from lowmem_lora.limits import return_freed_memory\n"
        "return_freed_memory()\n"
        "print(os.environ['MallocLargeCache'], sys.argv[1:])\n"
    )
    environment = {k: v for k, v in os.environ.items() if k != "MallocLargeCache"}
    environment["PYTHONPATH"] = str(Path(speak.__file__).parents[1])
    run = subprocess.run([sys.executable, script, "a b", "--c"], env=environment, capture_output=True, text=True, check=True)
    assert run.stdout.splitlines() == ["0 ['a b', '--c']"]


def test_language_models_in_8_bits_and_decoder_in_16(mini):
    model, _ = build(read_config(mini), CheckpointReader(mini), "cpu", storage=speak.STORAGE, rank=0, train_blocks=())
    for block, storage in speak.STORAGE.items():
        layers = [m for m in getattr(model, block).modules() if isinstance(m, FrozenLinear)]
        assert layers and {m.storage for m in layers} == {storage}
