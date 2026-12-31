# Lean proofs

The mathematical statements of the paper, written and proved for the Lean 4 proof assistant.
They compile with Lean 4.37.1 and the version of Mathlib fixed in `lake-manifest.json`.

| File | Needs | Contents |
|---|---|---|
| `LowMem/Plan.lean` | Lean 4 only | number of trained parameters; bytes of 8-bit storage; bound on memory while loading; bound on the peak of a step with recomputation; recomputing gives the same gradient as storing |
| `LowMem/Numbers.lean` | Mathlib | rank of the learned update; the original network when B = 0; the backward pass of a frozen layer; error of 8-bit storage |
| `LowMem/Axioms.lean` | both | what each proof rests on: the three standard axioms of Lean, or fewer. The build fails if a proof has a gap |

## Check them

With [elan](https://github.com/leanprover/elan), the installer of Lean, the first file takes a second:

```bash
cd lean
lean LowMem/Plan.lean
```

It prints nothing when every proof is correct. To check everything, download the compiled part
of Mathlib that these files use, about 4 GB on disk, and run the script:

```bash
lake exe cache get $(grep -oh 'Mathlib\.[A-Za-z.]*' LowMem/Numbers.lean)
./check.sh
```

It checks the proofs three times. Lean builds them, `leanchecker` replays the compiled files in
the kernel of Lean, and [Nanoda](https://github.com/ammkrn/nanoda_lib), a checker written
independently in Rust, checks them once more. Lean 4.37.1 includes the three programs. Nanoda
prints every statement as it understood it, without the proof, and the axioms that it used.

## What this does not say

Lean checks that a conclusion follows from its hypotheses. It says nothing about whether
the hypotheses describe a real machine: how many bytes a layer needs, whether a GPU is
deterministic, how fast a step is and how well a model speaks are measurements. They are
in `results/`, and the paper says which is which.
