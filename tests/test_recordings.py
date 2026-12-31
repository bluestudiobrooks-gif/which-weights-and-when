"""The list of recordings is checked before any work begins, and every message says where the problem is."""
import json

import numpy as np
import pytest
import soundfile

from lowmem_lora.frontend import LONGEST, read_audio, read_manifest

GOOD = {"audio": "clip.wav", "text": "What is said."}


@pytest.fixture
def folder(tmp_path):
    soundfile.write(tmp_path / "clip.wav", np.full(8000, 0.1), 16000)
    soundfile.write(tmp_path / "long.wav", np.full((LONGEST + 1) * 16000, 0.1), 16000)
    (tmp_path / "broken.wav").write_bytes(b"not a recording")
    (tmp_path / "broken.m4a").write_bytes(b"not a recording")
    return tmp_path


def write(folder, *lines):
    lines = [line if isinstance(line, str) else json.dumps(line) for line in lines]
    (folder / "manifest.jsonl").write_text("\n".join(lines), encoding="utf-8-sig")
    return folder / "manifest.jsonl"


def test_a_good_list(folder, capsys):
    assert read_manifest(write(folder, GOOD, "", {**GOOD, "held_out": True})) == [GOOD, {**GOOD, "held_out": True}]
    assert capsys.readouterr().out == ""
    odd = {**GOOD, "text": "copied from\u2028a web page"}
    path = write(folder, "")
    path.write_text(json.dumps(odd, ensure_ascii=False) + "\r\n" + json.dumps({**GOOD, "held_out": True}), encoding="utf-8")
    assert read_manifest(path)[0] == odd
    read_manifest(write(folder, GOOD))
    assert "held_out" in capsys.readouterr().out


@pytest.mark.parametrize("line, message", [
    ("[" + json.dumps(GOOD) + ",", "line 2: each line is one object"),
    ("[1]", "line 2: each line is one object"),
    ({"audio": "clip.wav"}, "line 2: each line is one object"),
    ({**GOOD, "text": " "}, "line 2: the text is empty"),
    ({**GOOD, "id": "000"}, 'line 2: "id" is a whole number'),
    ({**GOOD, "overlaps": None}, 'line 2: .*"overlaps" is a list'),
    ({**GOOD, "audio": "other.wav"}, "line 2: .*other.wav: there is no such file"),
    ({**GOOD, "audio": "broken.wav"}, "line 2: .*broken.wav: it cannot be read"),
    ({**GOOD, "audio": "broken.m4a"}, "line 2: .*broken.m4a: it cannot be read"),
    ({**GOOD, "audio": "long.wav"}, f"line 2: .*long.wav: it lasts {LONGEST + 1} s"),
])
def test_a_line_that_cannot_be_used(folder, line, message):
    with pytest.raises(SystemExit, match=message):
        read_manifest(write(folder, GOOD, line))


@pytest.mark.parametrize("lines", ([], [{**GOOD, "held_out": True}]), ids=("no lines", "nothing left for training"))
def test_a_list_without_anything_to_train_with(folder, lines):
    with pytest.raises(SystemExit):
        read_manifest(write(folder, *lines))
    with pytest.raises(SystemExit):
        read_manifest(folder / "missing.jsonl")


@pytest.mark.parametrize("encoding", ("utf-16", "mac_roman"))
def test_a_list_in_another_encoding(folder, encoding):
    (folder / "manifest.jsonl").write_bytes(json.dumps({**GOOD, "text": "mañana"}, ensure_ascii=False).encode(encoding))
    with pytest.raises(SystemExit, match="UTF-8"):
        read_manifest(folder / "manifest.jsonl")


@pytest.mark.parametrize("seconds", (LONGEST, LONGEST + 0.4))
def test_the_longest_recording_is_read(folder, seconds):
    """Within the second: a message that says "it lasts 30 s, use up to 30" would help nobody."""
    soundfile.write(folder / "just.wav", np.full(int(seconds * 16000), 0.1), 16000)
    assert len(read_audio(folder / "just.wav", 16000)) == int(seconds * 16000)


def test_training_does_not_ask_for_the_codec(mini, folder):
    from lowmem_lora import train

    with pytest.raises(SystemExit, match="cache.pt: there is no such file"):  # and not that the model is incomplete
        train.main([str(mini), str(folder / "cache.pt"), str(folder / "run"), "--device", "cpu"])
