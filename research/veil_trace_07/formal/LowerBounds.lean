import Disconnected
import GraphCardinality

/-!
Finite lower bounds for single-coordinate-update VT06-style transition families
(copy/max/min-propagation style updates).

The updateState/UpdateStep bridge formalizes the binary-cut pattern used by the
star-swap proofs: if an inductive certificate (a clause list whose conjunction is
preserved by a single-coordinate update) contains the target clause
root = other, then the clause graph must be connected.
-/

namespace TraceFixer.VeilTrace07.LowerBounds

open TraceFixer.VeilTrace07.Disconnected
open TraceFixer.VeilTrace07.GraphCardinality

variable {V : Type} [DecidableEq V]

/-- The state after setting coordinate `target` to `value`. -/
def updateState (s : V → Nat) (target : V) (value : Nat) : V → Nat :=
  fun v => if v = target then value else s v

/-- A single-coordinate update from `s` to `t` on `target`. -/
def UpdateStep (target : V) (s t : V → Nat) : Prop :=
  ∃ value, t = updateState s target value

/-- A target-containing inductive conjunction for single-coordinate updates
forces the clause graph to be connected. -/
theorem update_inductive_requires_connected {cs : List (Clause V)} {root other : V}
    (hne : root ≠ other)
    (htarget : (⟨root, other, .eq⟩ : Clause V) ∈ cs)
    (hc : Closed (UpdateStep root) (HoldsAll cs)) :
    ∀ z, Walk cs root z := by
  classical
  intro z
  apply Classical.byContradiction
  intro hz
  have hother : Walk cs root other :=
    .append (.refl root) (selected_adjacent htarget)
  have hother_val : cutValue cs root other = 0 := by simp [cutValue, hother]
  have hstep : UpdateStep root (cutValue cs root)
      (updateState (cutValue cs root) root 1) :=
    ⟨1, rfl⟩
  have hafter := hc _ _ hstep (disconnected_cut_satisfies cs root)
  have hclause := hafter ⟨root, other, .eq⟩ htarget
  have hroot_val : updateState (cutValue cs root) root 1 root = 1 := by simp [updateState]
  have hother_val : updateState (cutValue cs root) root 1 other = 0 := by
    simp [updateState, hother_val, hne]
  simp [Satisfies, hroot_val, hother_val] at hclause

/-- Lower bound: vertices - 1 ≤ clause count, for single-coordinate-update families. -/
theorem update_family_lower_bound (vertices : List V)
    (hv : vertices.Nodup) (hall : ∀ v, v ∈ vertices)
    {cs : List (Clause V)} {root other : V} (hne : root ≠ other)
    (htarget : (⟨root, other, .eq⟩ : Clause V) ∈ cs)
    (hc : Closed (UpdateStep root) (HoldsAll cs)) :
    vertices.length - 1 ≤ cs.length :=
  connected_clause_count vertices hv hall cs root
    (update_inductive_requires_connected hne htarget hc)

#print axioms update_inductive_requires_connected
#print axioms update_family_lower_bound

end TraceFixer.VeilTrace07.LowerBounds
