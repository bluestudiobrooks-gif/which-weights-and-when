/-
Statements that use real numbers and matrices.  They need Mathlib: see README.md in the folder
`lean` for the way to check them.
-/
module

public import Mathlib.Algebra.Order.Archimedean.Real.Basic
public import Mathlib.Algebra.Order.Round
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.GCongr
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring

public section

namespace LowMem

/-! ## 6. What a LoRA update can be -/

/-- The learned update `B * A` has rank at most `r`. -/
theorem rank_update_le {n r m : ℕ} (B : Matrix (Fin n) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ) :
    (B * A).rank ≤ r :=
  (Matrix.rank_mul_le_left B A).trans (Matrix.rank_le_width B)

/-- While `B = 0` the network is the original one. -/
theorem zero_update {n r m : ℕ} (W : Matrix (Fin n) (Fin m) ℝ) (A : Matrix (Fin r) (Fin m) ℝ) (α : ℝ) :
    W + α • ((0 : Matrix (Fin n) (Fin r) ℝ) * A) = W := by
  simp

/-! ## 7. The backward pass of a frozen layer needs its weight and nothing else -/

/-- For `y = W x`, the gradient of `c ⬝ y` with respect to `x` is `Wᵀ c`: it depends on
neither `x` nor `y`. -/
theorem frozen_pullback {n m : ℕ} (W : Matrix (Fin n) (Fin m) ℝ) (x : Fin m → ℝ) (c : Fin n → ℝ) :
    dotProduct c (W.mulVec x) = dotProduct (W.transpose.mulVec c) x := by
  rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]

/-! ## 8. Error of the 8-bit storage -/

/-- In exact arithmetic a stored weight is at most half a step from the original. -/
theorem quant_error (w s : ℝ) (hs : 0 < s) : |w - s * round (w / s)| ≤ s / 2 := by
  have h : w - s * round (w / s) = s * (w / s - round (w / s)) := by
    field_simp
  rw [h, abs_mul, abs_of_pos hs]
  have := abs_sub_round (w / s)
  nlinarith

/-- No code leaves [-127, 127] when the step is the largest weight of the group over 127:
the clamp in the program never acts. -/
theorem code_range (w s : ℝ) (hs : 0 < s) (hw : |w| ≤ 127 * s) : |round (w / s)| ≤ 127 := by
  have h : |w / s| ≤ 127 := by
    rw [abs_div, abs_of_pos hs, div_le_iff₀ hs]; exact hw
  have range := abs_le.mp h
  have near := abs_le.mp (abs_sub_round (w / s))
  have low : ((-128 : ℤ) : ℝ) < round (w / s) := by push_cast; linarith
  have high : (round (w / s) : ℝ) < ((128 : ℤ) : ℝ) := by push_cast; linarith
  have low' : (-128 : ℤ) < round (w / s) := by exact_mod_cast low
  have high' : round (w / s) < 128 := by exact_mod_cast high
  exact abs_le.mpr ⟨by omega, by omega⟩

/-- The step and the final product are both rounded to bfloat16, with relative errors `d₁` and
`d₂` of at most `u` (2⁻⁸ for bfloat16).  The error grows by at most `(2u + u²)|q|s`. -/
theorem stored_error (w s u d₁ d₂ : ℝ) (q : ℤ) (hs : 0 < s)
    (h₁ : |d₁| ≤ u) (h₂ : |d₂| ≤ u) (hq : |w - s * q| ≤ s / 2) :
    |w - q * (s * (1 + d₁)) * (1 + d₂)| ≤ s / 2 + (2 * u + u ^ 2) * (|(q : ℝ)| * s) := by
  have hu : 0 ≤ u := (abs_nonneg d₁).trans h₁
  have split : w - q * (s * (1 + d₁)) * (1 + d₂)
      = (w - s * q) - (q * s) * (d₁ + d₂ + d₁ * d₂) := by ring
  have small : |d₁ + d₂ + d₁ * d₂| ≤ 2 * u + u ^ 2 := by
    have h12 : |d₁ * d₂| ≤ u * u := by
      rw [abs_mul]; exact mul_le_mul h₁ h₂ (abs_nonneg _) hu
    calc |d₁ + d₂ + d₁ * d₂| ≤ |d₁ + d₂| + |d₁ * d₂| := abs_add_le _ _
      _ ≤ (|d₁| + |d₂|) + |d₁ * d₂| := by gcongr; exact abs_add_le _ _
      _ ≤ 2 * u + u ^ 2 := by nlinarith
  rw [split]
  calc |(w - s * q) - (q * s) * (d₁ + d₂ + d₁ * d₂)|
      ≤ |w - s * q| + |(q * s) * (d₁ + d₂ + d₁ * d₂)| := abs_sub _ _
    _ ≤ s / 2 + (|(q : ℝ)| * s) * (2 * u + u ^ 2) := by
        rw [abs_mul (q * s : ℝ), abs_mul (q : ℝ), abs_of_pos hs]
        gcongr
    _ = s / 2 + (2 * u + u ^ 2) * (|(q : ℝ)| * s) := by ring

end LowMem
