/-
Statements about the memory plan.  They need nothing beyond Lean 4 itself: to check this file,
run `lean LowMem/Plan.lean` in the folder `lean`.  It prints nothing when every proof is correct.
-/
namespace LowMem

/-! ## 1. How many numbers are trained -/

/-- A is `r × m` and B is `n × r`. -/
def loraSize (r n m : Nat) : Nat := r * m + n * r

/-- Query, key, value and output projections of one language-model layer of VoxCPM2. -/
def lmLayer (r : Nat) : Nat :=
  loraSize r 2048 2048 + loraSize r 256 2048 + loraSize r 256 2048 + loraSize r 2048 2048

/-- The same four projections in one layer of the diffusion transformer. -/
def ditLayer (r : Nat) : Nat :=
  loraSize r 2048 1024 + loraSize r 256 1024 + loraSize r 256 1024 + loraSize r 1024 2048

/-- 28 + 8 language-model layers and 12 diffusion layers, rank 32. -/
theorem trainable_total : 36 * lmLayer 32 + 12 * ditLayer 32 = 18087936 := by decide

/-- The two language models and the diffusion transformer, separately. -/
theorem trainable_by_block :
    28 * lmLayer 32 = 11468800 ∧ 8 * lmLayer 32 = 3276800 ∧ 12 * ditLayer 32 = 3342336 := by decide

/-! ## 2. Bytes of the frozen weights -/

/-- `k` groups of 64 weights in bfloat16. -/
def bytes16 (k : Nat) : Nat := 2 * (64 * k)

/-- The same groups as 64 one-byte integers and one two-byte scale. -/
def bytes8 (k : Nat) : Nat := (64 + 2) * k

/-- 8-bit storage takes 33/64 of the bytes of bfloat16. -/
theorem storage_ratio (k : Nat) : 64 * bytes8 k = 33 * bytes16 k := by
  unfold bytes8 bytes16; omega

/-! ## 3. Loading one matrix at a time -/

/-- A matrix takes `full` bytes as it is read and `small` bytes once it is stored. -/
structure Matrix where
  full : Nat
  small : Nat

def storedSize : List Matrix → Nat
  | [] => 0
  | w :: ws => w.small + storedSize ws

def largestFull : List Matrix → Nat
  | [] => 0
  | w :: ws => max w.full (largestFull ws)

/-- Bytes in use while each matrix is read, converted and forgotten; `held` were in use before. -/
def loading (held : Nat) : List Matrix → List Nat
  | [] => []
  | w :: ws => (held + w.full + w.small) :: loading (held + w.small) ws

/-- Loading never needs more than the final size plus one matrix at full size. -/
theorem loading_le (ws : List Matrix) :
    ∀ held b, b ∈ loading held ws → b ≤ held + storedSize ws + largestFull ws := by
  induction ws with
  | nil => intro held b h; simp [loading] at h
  | cons w ws ih =>
    intro held b h
    have h1 : storedSize (w :: ws) = w.small + storedSize ws := rfl
    have h2 : w.full ≤ largestFull (w :: ws) := Nat.le_max_left _ _
    have h3 : largestFull ws ≤ largestFull (w :: ws) := Nat.le_max_right _ _
    simp only [loading, List.mem_cons] at h
    rcases h with h | h
    · omega
    · have := ih _ _ h; omega

/-! ## 4. Peak of a training step with recomputation -/

/-- One layer: bytes of its input, of the work of recomputing and differentiating it, and of
its gradients. -/
structure Layer where
  input : Nat
  work : Nat
  grad : Nat

def inputs : List Layer → Nat
  | [] => 0
  | l :: ls => l.input + inputs ls

def grads : List Layer → Nat
  | [] => 0
  | l :: ls => l.grad + grads ls

def largestWork : List Layer → Nat
  | [] => 0
  | l :: ls => max l.work (largestWork ls)

/-- Bytes in use while each layer is recomputed and differentiated, from the last to the
first.  When its turn comes, a layer still holds the inputs of the layers before it (they
are in `held`) and its own, and the gradients of all the layers after it. -/
def backward (held : Nat) : List Layer → List Nat
  | [] => []
  | l :: ls => backward (held + l.input) ls ++ [held + l.input + grads ls + l.work]

/-- Bytes in use while each layer runs forward, keeping only its input. -/
def forward (held : Nat) : List Layer → List Nat
  | [] => []
  | l :: ls => (held + l.input + l.work) :: forward (held + l.input) ls

/-- The backward pass needs at most: what was held, every input, every gradient and the
largest work of a single layer. -/
theorem backward_le (ls : List Layer) :
    ∀ held b, b ∈ backward held ls → b ≤ held + inputs ls + grads ls + largestWork ls := by
  induction ls with
  | nil => intro held b h; simp [backward] at h
  | cons l ls ih =>
    intro held b h
    have h1 : inputs (l :: ls) = l.input + inputs ls := rfl
    have h2 : grads (l :: ls) = l.grad + grads ls := rfl
    have h3 : l.work ≤ largestWork (l :: ls) := Nat.le_max_left _ _
    have h4 : largestWork ls ≤ largestWork (l :: ls) := Nat.le_max_right _ _
    simp only [backward, List.mem_append, List.mem_singleton] at h
    rcases h with h | h
    · have := ih _ _ h; omega
    · omega

/-- The forward pass needs less: no gradient exists yet. -/
theorem forward_le (ls : List Layer) :
    ∀ held b, b ∈ forward held ls → b ≤ held + inputs ls + largestWork ls := by
  induction ls with
  | nil => intro held b h; simp [forward] at h
  | cons l ls ih =>
    intro held b h
    have h1 : inputs (l :: ls) = l.input + inputs ls := rfl
    have h3 : l.work ≤ largestWork (l :: ls) := Nat.le_max_left _ _
    have h4 : largestWork ls ≤ largestWork (l :: ls) := Nat.le_max_right _ _
    simp only [forward, List.mem_cons] at h
    rcases h with h | h
    · omega
    · have := ih _ _ h; omega

/-- From the second utterance of an update on, the gradients of all the layers are alive from
the start.  In both passes, a layer at work then finds the inputs of the layers up to it and
every gradient, and the bound is the same. -/
theorem later_le (ls : List Layer) (held b : Nat) (h : b ∈ forward (held + grads ls) ls) :
    b ≤ held + inputs ls + grads ls + largestWork ls := by
  have := forward_le ls _ _ h; omega

/-! ## 5. Recomputing gives the same gradient

A layer is a function `run` from its input to its output, a function `interior` from its
input to everything the backward pass needs, and a function `pull` that turns the interior
and the gradient of the output into the gradient of the input and of the parameters.

The only hypothesis is that these are functions: the same input gives the same result.  It
holds for exact numbers and also for floating-point numbers on a deterministic device.
Whether a given device is deterministic is an experimental question, not a theorem. -/

structure Step (X R C P : Type) where
  run : X → X
  interior : X → R
  pull : R → C → C × P

variable {X R C P : Type}

/-- Forward pass that keeps the interior of every layer. -/
def keepInteriors : List (Step X R C P) → X → List R
  | [], _ => []
  | s :: ss, x => s.interior x :: keepInteriors ss (s.run x)

/-- Forward pass that keeps the input of every layer. -/
def keepInputs : List (Step X R C P) → X → List X
  | [], _ => []
  | s :: ss, x => x :: keepInputs ss (s.run x)

/-- Backward pass from the interiors that were kept. -/
def pullStored : List (Step X R C P) → List R → C → C × List P
  | s :: ss, r :: rs, c =>
    let after := pullStored ss rs c
    let here := s.pull r after.1
    (here.1, here.2 :: after.2)
  | _, _, c => (c, [])

/-- Backward pass that rebuilds each interior from the input that was kept. -/
def pullRecomputed : List (Step X R C P) → List X → C → C × List P
  | s :: ss, x :: xs, c =>
    let after := pullRecomputed ss xs c
    let here := s.pull (s.interior x) after.1
    (here.1, here.2 :: after.2)
  | _, _, c => (c, [])

/-- Both plans return the same gradient for the input and for every layer's parameters. -/
theorem recompute_eq_store (ss : List (Step X R C P)) :
    ∀ x c, pullRecomputed ss (keepInputs ss x) c = pullStored ss (keepInteriors ss x) c := by
  induction ss with
  | nil => intro x c; rfl
  | cons s ss ih => intro x c; simp [keepInputs, keepInteriors, pullRecomputed, pullStored, ih]

end LowMem
