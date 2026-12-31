# Lean statements

**Status: drafts. No file in this folder has been compiled yet.** The machine used for
this work had no Lean toolchain when they were written. Until `lake build` succeeds, read
them as precise statements with proposed proofs, not as verified mathematics.

| File | Needs | Contents |
|---|---|---|
| `LowMem/Plan.lean` | Lean 4 only | number of trained parameters; bytes of 8-bit storage; bound on memory while loading; bound on the peak of a step with recomputation; recomputing gives the same gradient as storing |
| `LowMem/Numbers.lean` | Mathlib | rank of the learned update; the original network when B = 0; the backward pass of a frozen layer; error of 8-bit storage |

Lean checks that a conclusion follows from its hypotheses. It says nothing about whether
the hypotheses describe a real machine: how many bytes a layer needs, whether a GPU is
deterministic, how fast a step is and how well a model speaks are measurements. They are
in `results/`, and the paper says which is which.
