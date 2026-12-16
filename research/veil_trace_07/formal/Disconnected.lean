import Lean

/-!
Disconnected-cut facts for the VT06 equality/inequality vocabulary.

The star-swap theorems connect both unrestricted and q-bounded transition
relations to connectivity. GraphCardinality.lean supplies the finite graph
cardinality bridge. The other seven registered transition families still
require their own path constructions.
-/
namespace TraceFixer.VeilTrace07.Disconnected

inductive Kind where
  | eq
  | le
  deriving DecidableEq

structure Clause (V : Type) where
  left : V
  right : V
  kind : Kind

def Satisfies {V : Type} (c : Clause V) (s : V → Nat) : Prop :=
  match c.kind with
  | .eq => s c.left = s c.right
  | .le => s c.left ≤ s c.right

def HoldsAll {V : Type} (cs : List (Clause V)) (s : V → Nat) : Prop :=
  ∀ c, c ∈ cs → Satisfies c s

def Adjacent {V : Type} (cs : List (Clause V)) (x y : V) : Prop :=
  ∃ c, c ∈ cs ∧ ((c.left = x ∧ c.right = y) ∨
    (c.left = y ∧ c.right = x))

inductive Walk {V : Type} (cs : List (Clause V)) : V → V → Prop where
  | refl (x : V) : Walk cs x x
  | append {x y z : V} (path : Walk cs x y) (edge : Adjacent cs y z) :
      Walk cs x z

theorem selected_adjacent {V : Type} {cs : List (Clause V)} {c : Clause V}
    (hc : c ∈ cs) : Adjacent cs c.left c.right :=
  ⟨c, hc, Or.inl ⟨rfl, rfl⟩⟩

theorem selected_adjacent_reverse {V : Type} {cs : List (Clause V)} {c : Clause V}
    (hc : c ∈ cs) : Adjacent cs c.right c.left :=
  ⟨c, hc, Or.inr ⟨rfl, rfl⟩⟩

theorem endpoints_share_component {V : Type} {cs : List (Clause V)}
    {c : Clause V} (hc : c ∈ cs) (root : V) :
    Walk cs root c.left ↔ Walk cs root c.right := by
  constructor
  · intro h
    exact .append h (selected_adjacent hc)
  · intro h
    exact .append h (selected_adjacent_reverse hc)

noncomputable def cutValue {V : Type} (cs : List (Clause V))
    (root v : V) : Nat := by
  classical
  exact if Walk cs root v then 0 else 1

theorem cut_is_binary {V : Type} (cs : List (Clause V)) (root v : V) :
    cutValue cs root v = 0 ∨ cutValue cs root v = 1 := by
  classical
  unfold cutValue
  split
  · exact Or.inl rfl
  · exact Or.inr rfl

theorem selected_endpoints_equal {V : Type} {cs : List (Clause V)}
    {c : Clause V} (hc : c ∈ cs) (root : V) :
    cutValue cs root c.left = cutValue cs root c.right := by
  classical
  have he := endpoints_share_component hc root
  by_cases hl : Walk cs root c.left
  · have hr := he.mp hl
    simp [cutValue, hl, hr]
  · have hr : ¬ Walk cs root c.right := fun h => hl (he.mpr h)
    simp [cutValue, hl, hr]

theorem disconnected_cut_satisfies {V : Type} (cs : List (Clause V)) (root : V) :
    HoldsAll cs (cutValue cs root) := by
  intro c hc
  have he := selected_endpoints_equal hc root
  cases hk : c.kind <;> simp [Satisfies, hk, he]

inductive Steps {S : Type} (step : S → S → Prop) : S → S → Prop where
  | refl (s : S) : Steps step s s
  | append {s t u : S} (path : Steps step s t) (last : step t u) :
      Steps step s u

def Closed {S : Type} (step : S → S → Prop) (inv : S → Prop) : Prop :=
  ∀ s t, step s t → inv s → inv t

theorem path_preserves {S : Type} {step : S → S → Prop} {inv : S → Prop}
    (hc : Closed step inv) {s t : S} (hp : Steps step s t) (hs : inv s) : inv t := by
  induction hp with
  | refl => exact hs
  | append path last ih => exact hc _ _ last ih

theorem violating_path_refutes {S : Type} {step : S → S → Prop}
    {inv : S → Prop} {s t : S} (hp : Steps step s t)
    (hs : inv s) (ht : ¬ inv t) : ¬ Closed step inv := by
  intro hc
  exact ht (path_preserves hc hp hs)

theorem cut_path_refutes {V : Type} {cs : List (Clause V)} {root : V}
    {step : (V → Nat) → (V → Nat) → Prop} {t : V → Nat}
    (hp : Steps step (cutValue cs root) t) (ht : ¬ HoldsAll cs t) :
    ¬ Closed step (HoldsAll cs) :=
  violating_path_refutes hp (disconnected_cut_satisfies cs root) ht

noncomputable def swapState {V : Type} (s : V → Nat) (x z v : V) : Nat := by
  classical
  exact if v = x then s z else if v = z then s x else s v

def StarStep {V : Type} (root : V) (s t : V → Nat) : Prop :=
  ∃ z, t = swapState s root z

def Bounded {V : Type} (q : Nat) (s : V → Nat) : Prop :=
  ∀ v, s v < q

def TypedStarStep {V : Type} (q : Nat) (root : V) (s t : V → Nat) : Prop :=
  Bounded q s ∧ StarStep root s t ∧ Bounded q t

theorem binary_cut_bounded {V : Type} (cs : List (Clause V)) (root : V)
    {q : Nat} (hq : 2 ≤ q) : Bounded q (cutValue cs root) := by
  intro v
  rcases cut_is_binary cs root v with h | h <;> rw [h] <;> omega

theorem swap_bounded {V : Type} {q : Nat} {s : V → Nat}
    (hs : Bounded q s) (x z : V) : Bounded q (swapState s x z) := by
  classical
  intro v
  unfold swapState
  split
  · exact hs z
  · split
    · exact hs x
    · exact hs v

/-- A disconnected component can be swapped into the target endpoint while
preserving every variable's binary domain. -/
theorem cut_swap_violates_target {V : Type}
    {cs : List (Clause V)} {root other z : V} (hne : root ≠ other)
    (htarget : (⟨root, other, .eq⟩ : Clause V) ∈ cs)
    (hz : ¬ Walk cs root z) :
    ¬ HoldsAll cs (swapState (cutValue cs root) root z) := by
  classical
  intro hafter
  have hroot : Walk cs root root := .refl root
  have hother : Walk cs root other :=
    .append hroot (selected_adjacent htarget)
  have ho : cutValue cs root other = 0 := by simp [cutValue, hother]
  have hzv : cutValue cs root z = 1 := by simp [cutValue, hz]
  have hotherz : other ≠ z := by
    intro he
    subst z
    exact hz hother
  have he := hafter ⟨root, other, .eq⟩ htarget
  simp [Satisfies, swapState, Ne.symm hne, hotherz, hzv, ho] at he

/-- Every target-containing inductive conjunction for star swaps has a
connected clause graph. A disconnected vertex supplies a one-step violation. -/
theorem star_inductive_requires_connected {V : Type}
    {cs : List (Clause V)} {root other : V} (hne : root ≠ other)
    (htarget : (⟨root, other, .eq⟩ : Clause V) ∈ cs)
    (hc : Closed (StarStep root) (HoldsAll cs)) :
    ∀ z, Walk cs root z := by
  classical
  intro z
  apply Classical.byContradiction
  intro hz
  have hafter : HoldsAll cs (swapState (cutValue cs root) root z) :=
    hc _ _ ⟨z, rfl⟩ (disconnected_cut_satisfies cs root)
  exact cut_swap_violates_target hne htarget hz hafter

/-- The same connectivity conclusion from closure only on states whose
values lie in 0,...,q-1. The binary counterexample is admissible for q ≥ 2. -/
theorem typed_star_inductive_requires_connected {V : Type}
    {cs : List (Clause V)} {root other : V} {q : Nat}
    (hq : 2 ≤ q) (hne : root ≠ other)
    (htarget : (⟨root, other, .eq⟩ : Clause V) ∈ cs)
    (hc : Closed (TypedStarStep q root) (HoldsAll cs)) :
    ∀ z, Walk cs root z := by
  classical
  intro z
  apply Classical.byContradiction
  intro hz
  have hpre := binary_cut_bounded cs root hq
  have hpost := swap_bounded hpre root z
  have hstep : TypedStarStep q root (cutValue cs root)
      (swapState (cutValue cs root) root z) := ⟨hpre, ⟨z, rfl⟩, hpost⟩
  have hafter := hc _ _ hstep (disconnected_cut_satisfies cs root)
  exact cut_swap_violates_target hne htarget hz hafter

theorem closed_subrelation {S : Type} {larger smaller : S → S → Prop}
    {inv : S → Prop} (hsub : ∀ s t, smaller s t → larger s t)
    (hc : Closed larger inv) : Closed smaller inv := by
  intro s t hst hs
  exact hc s t (hsub s t hst) hs

/-- Component accounting for an edge scan: each edge either preserves the
component count or merges two existing components. -/
inductive ComponentEvolution (vertices : Nat) : Nat → Nat → Prop where
  | initial : ComponentEvolution vertices 0 vertices
  | redundant {edges components : Nat}
      (prior : ComponentEvolution vertices edges components) :
      ComponentEvolution vertices (edges + 1) components
  | merge {edges otherComponents : Nat}
      (prior : ComponentEvolution vertices edges (otherComponents + 2)) :
      ComponentEvolution vertices (edges + 1) (otherComponents + 1)

theorem component_accounting {vertices edges components : Nat}
    (h : ComponentEvolution vertices edges components) :
    vertices ≤ edges + components := by
  induction h with
  | initial => omega
  | redundant prior ih => omega
  | merge prior ih => omega

theorem connected_edge_lower_bound {vertices edges : Nat}
    (h : ComponentEvolution vertices edges 1) : vertices - 1 ≤ edges := by
  have ha := component_accounting h
  omega

theorem fewer_edges_leave_multiple_components {vertices edges components : Nat}
    (h : ComponentEvolution vertices edges components)
    (hf : edges < vertices - 1) : 1 < components := by
  have ha := component_accounting h
  omega

#print axioms disconnected_cut_satisfies
#print axioms violating_path_refutes
#print axioms star_inductive_requires_connected
#print axioms typed_star_inductive_requires_connected
#print axioms connected_edge_lower_bound

end TraceFixer.VeilTrace07.Disconnected
