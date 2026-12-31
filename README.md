# Which Weights, and When

Train a LoRA for [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), a text-to-speech model with
2.3 billion parameters, on an Apple computer with 16 GB of memory. A training step needs 2.3 GiB
of tensors by our count, and the process holds 2.6 GiB of GPU memory.

This repository contains the program, the experiments, the results and the source of the paper

> *Which Weights, and When: Adapting a 2.3-Billion-Parameter Speech Model on a 16 GB Mac mini.*
> Jorge Luis Peña Sánchez, Blue Studio Lab, 2026. https://doi.org/10.5281/zenodo.25821147

The PDF is in [`paper/which_weights_and_when.pdf`](paper/which_weights_and_when.pdf). It has not been peer reviewed.

It is an independent project. It is not affiliated with OpenBMB, the authors of VoxCPM2. An
[earlier project](https://github.com/suryxnshsingh/voxcpm2-lora-adapters) adapts the same model on
a Mac with 24 GB, with the official trainer and 32-bit weights.

## The plan

| Weights | When they are used | What is done with them |
|---|---|---|
| Audio codec, local encoder, text embedding (454 M) | Only to prepare the inputs | Run once on the CPU. Their outputs are saved and they are never loaded again |
| Language model, residual model, diffusion decoder (1,911 M) | In every step, never changed | Kept in 8 bits. One matrix at a time is expanded to 16 bits, used and forgotten |
| Projections, norms and biases (19 M) | In every step, never changed | Kept in bf16 |
| LoRA (18 M) | In every step, and trained | Kept in 32 bits, with their gradients and optimizer state |

Three more decisions complete it:

- **Nothing is retained that can be rebuilt.** The product with a compressed matrix does not keep
  the expanded copy for the backward pass, and the activations of each layer are recomputed.
- **The diffusion decoder has its own batch size.** It is trained on a fixed number of positions
  of each utterance, so its memory does not grow with the length of the audio.
- **The allocator has two limits, and both matter.** With the low one below the size of the frozen
  weights, PyTorch stops taking blocks of 1 GiB and the process holds 1 GiB less. With the high
  one, a run that outgrows its share stops with an error instead of filling the swap.

## Install

Python 3.12 and about 5 GB of disk for the model.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
hf download openbmb/VoxCPM2 --revision 7936080b41163874f38610f46f438e2c0757f9fd --local-dir VoxCPM2
```

## Train

1. Describe your recordings in a manifest, one JSON object per line. See
   [`examples/manifest.example.jsonl`](examples/manifest.example.jsonl). Leave some of them out of
   training (`"held_out": true`), from every session you record.
2. Prepare the inputs. This is the only step that uses the frozen front-end:

   ```bash
   python -m lowmem_lora.frontend VoxCPM2 my_voice/manifest.jsonl my_voice/cache.pt
   ```

3. Train. `--help` lists the options:

   ```bash
   python -m lowmem_lora.train VoxCPM2 my_voice/cache.pt runs/first --steps 240 --accumulate 2
   ```

   `--train residual_lm,feat_decoder` trains only two of the three blocks and needs less memory.
   The decision to stop speaking then stays as in the released model. `--storage int8-retained`
   uses the ordinary matrix product: with recomputation it needs about the same memory and is faster.
4. Speak with the official package, which reads the result directly:

   ```python
   from voxcpm import VoxCPM
   from voxcpm.model.voxcpm2 import LoRAConfig

   lora = LoRAConfig(enable_lm=True, enable_dit=True, enable_proj=False, r=32, alpha=32, dropout=0.0)
   model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False, lora_config=lora, lora_weights_path="runs/first")
   ```

`manifest*.jsonl`, `cache.pt`, audio and weights are in `.gitignore`: a voice is personal data.

## Predict the memory before running

The simulator replays the real training step on tensors that have a shape but no data. It needs
neither a GPU nor the checkpoint:

```python
from lowmem_lora.memory import simulate
from lowmem_lora.network import architecture

meter = simulate(architecture(), text=42, speech=51, reference=51, batch=1, patches=128,
                 storage="int8", recompute=True)
print(meter.peak / 2**30, "GiB")
print(meter.at_peak)   # bytes by role at the moment of the peak
```

## Reproduce the paper

| Result | Command | Needs |
|---|---|---|
| Census, simulated memory | `python experiments/simulate_memory.py results/memory_simulated.json` | CPU |
| Error of 8-bit storage | `python experiments/quantization_error.py VoxCPM2 results/quantization.json` | Checkpoint, CPU |
| Measured memory and time | `python experiments/measure_memory.py VoxCPM2 results/memory_recommended_limits.json` | Checkpoint, Apple GPU |
| The same on a smaller network, or with other limits | see the first lines of `experiments/measure_memory.py` | Checkpoint, Apple GPU |
| Limits of the allocator, one by one | `python experiments/allocator_limits.py VoxCPM2 results/allocator_limits.json` | Checkpoint, Apple GPU |
| Comparison of gradients | `python experiments/check_exactness.py VoxCPM2 results/exactness.json` | Checkpoint, Apple GPU |
| Two details of PyTorch on Apple GPUs | `python experiments/small_checks.py results/small_checks.json` | Apple GPU |
| Figures | `python figures/make_figures.py` | `results/` |
| Paper | `python paper/source/build.py` | `results/`, Google Chrome |
| Tests | `python -m pytest` | CPU |

`results/case_study.json`, `results/two_blocks_run.json` and `results/exactness_recordings.json` hold
the aggregated results of the experiments with a voice. They cannot be repeated by others, because
the recordings are private.

[`lean/`](lean/README.md) has the mathematical statements of the paper, proved in Lean 4 and accepted by a second, independent checker.

## The limits on another computer

The limits are fractions of the memory recommended for the GPU, which you can read with
`torch.mps.recommended_max_memory()`. `lowmem_lora/train.py` sets 0.15 and 0.45, meant for 16 GB.
To change them, set `PYTORCH_MPS_LOW_WATERMARK_RATIO` and `PYTORCH_MPS_HIGH_WATERMARK_RATIO` before
Python starts. `torch.mps.set_per_process_memory_fraction` changes only the high one.

## Limitations

One model, one computer, one version of PyTorch and one voice. The allocator of Apple GPUs
changes between versions, so the reserved memory may be different on yours; the live memory
should not. Training is slow: about 3 seconds per utterance on an M4. The paper has the complete
list.

## Use it with consent

This program adapts a voice. Use it with your own voice or with the explicit permission of the
person, and say that the result is synthetic. The authors of VoxCPM2 forbid using it for
impersonation, fraud or disinformation. No recordings, transcripts, adapted weights or speaker
embeddings are distributed here.

## How it was made

The programs, the experiments and the text were produced with extensive help from an AI system,
Claude (Anthropic), following the goals and decisions of the author, who takes responsibility for
the content. The statement in the paper gives the details.

## License

Code: [Apache License 2.0](LICENSE); see [`NOTICE`](NOTICE). Text and figures of the paper:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To cite this work, see
[`CITATION.cff`](CITATION.cff).
