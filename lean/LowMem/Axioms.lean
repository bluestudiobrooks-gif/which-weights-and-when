/-
What each proof rests on.  A proof with a gap would show `sorryAx`, and a result accepted without
a proof would show an axiom of its own.  Lean stops with an error unless each list is exactly
the one written here: the three standard axioms of Lean, or fewer.
-/
import LowMem.Numbers
import LowMem.Plan

/-- info: 'LowMem.trainable_total' does not depend on any axioms -/
#guard_msgs in #print axioms LowMem.trainable_total

/-- info: 'LowMem.trainable_by_block' does not depend on any axioms -/
#guard_msgs in #print axioms LowMem.trainable_by_block

/-- info: 'LowMem.storage_ratio' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.storage_ratio

/-- info: 'LowMem.loading_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.loading_le

/-- info: 'LowMem.backward_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.backward_le

/-- info: 'LowMem.forward_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.forward_le

/-- info: 'LowMem.later_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.later_le

/-- info: 'LowMem.recompute_eq_store' depends on axioms: [propext, Classical.choice] -/
#guard_msgs in #print axioms LowMem.recompute_eq_store

/-- info: 'LowMem.rank_update_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.rank_update_le

/-- info: 'LowMem.zero_update' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.zero_update

/-- info: 'LowMem.frozen_pullback' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.frozen_pullback

/-- info: 'LowMem.quant_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.quant_error

/-- info: 'LowMem.code_range' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.code_range

/-- info: 'LowMem.stored_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms LowMem.stored_error
