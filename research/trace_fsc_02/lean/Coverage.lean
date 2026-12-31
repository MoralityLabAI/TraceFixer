import Std

set_option autoImplicit false

universe u v w

namespace TraceFSC

variable {X : Type u} {Y : Type v}

/-- The implementation is total on its declared input type. -/
def Realizes (P : X → Y → Prop) (f : X → Y) : Prop :=
  ∀ x, P x (f x)

def Realizable (P : X → Y → Prop) : Prop :=
  ∃ f, Realizes P f

def PointwiseCovers (P R : X → Y → Prop) : Prop :=
  ∀ x y, P x y → R x y

def ImplementationCovers (P R : X → Y → Prop) : Prop :=
  ∀ f, Realizes P f → Realizes R f

def patch [DecidableEq X] (f : X → Y) (x₀ : X) (y₀ : Y) : X → Y :=
  fun x => if x = x₀ then y₀ else f x

theorem patch_realizes [DecidableEq X] {P : X → Y → Prop}
    {f : X → Y} {x₀ : X} {y₀ : Y}
    (hf : Realizes P f) (hy : P x₀ y₀) :
    Realizes P (patch f x₀ y₀) := by
  intro x
  by_cases h : x = x₀
  · subst x
    simpa [patch] using hy
  · simpa [patch, h] using hf x

theorem pointwise_implies_implementation {P R : X → Y → Prop}
    (h : PointwiseCovers P R) : ImplementationCovers P R := by
  intro f hf x
  exact h x (f x) (hf x)

theorem implementation_implies_pointwise [DecidableEq X]
    {P R : X → Y → Prop} (hr : Realizable P)
    (h : ImplementationCovers P R) : PointwiseCovers P R := by
  obtain ⟨f, hf⟩ := hr
  intro x y hxy
  have hw := h (patch f x y) (patch_realizes hf hxy) x
  simpa [patch] using hw

/-- A global realizing implementation is essential in the reverse direction. -/
theorem implementation_covers_iff_pointwise [DecidableEq X]
    {P R : X → Y → Prop} (hr : Realizable P) :
    ImplementationCovers P R ↔ PointwiseCovers P R := by
  exact ⟨implementation_implies_pointwise hr, pointwise_implies_implementation⟩

theorem realizable_iff_fibers (P : X → Y → Prop) :
    Realizable P ↔ ∀ x, ∃ y, P x y := by
  constructor
  · rintro ⟨f, hf⟩ x
    exact ⟨f x, hf x⟩
  · intro h
    classical
    exact ⟨fun x => Classical.choose (h x), fun x => Classical.choose_spec (h x)⟩

theorem coverage_iff_pointwise_with_fibers
    {P R : X → Y → Prop} (h : ∀ x, ∃ y, P x y) :
    ImplementationCovers P R ↔ PointwiseCovers P R := by
  classical
  exact implementation_covers_iff_pointwise ((realizable_iff_fibers P).mpr h)

theorem pointwise_countermodel [DecidableEq X]
    {P R : X → Y → Prop} {f : X → Y} {x₀ : X} {y₀ : Y}
    (hf : Realizes P f) (hp : P x₀ y₀) (hn : ¬ R x₀ y₀) :
    ∃ g, Realizes P g ∧ ¬ Realizes R g := by
  refine ⟨patch f x₀ y₀, patch_realizes hf hp, ?_⟩
  intro h
  apply hn
  simpa [patch] using h x₀

theorem unrealizable_vacuity {P R : X → Y → Prop}
    (h : ¬ Realizable P) : ImplementationCovers P R := by
  intro f hf
  exact False.elim (h ⟨f, hf⟩)

theorem pointwise_trans {P Q R : X → Y → Prop}
    (hPQ : PointwiseCovers P Q) (hQR : PointwiseCovers Q R) :
    PointwiseCovers P R := by
  intro x y hp
  exact hQR x y (hPQ x y hp)

theorem stronger_candidate_covers {P Q R : X → Y → Prop}
    (hQP : PointwiseCovers Q P) (hPR : ImplementationCovers P R) :
    ImplementationCovers Q R := by
  intro f hq
  exact hPR f (pointwise_implies_implementation hQP f hq)

theorem bundle_coverage_iff {I : Type w}
    (P : X → Y → Prop) (R : I → X → Y → Prop) :
    (∀ i, PointwiseCovers P (R i)) ↔
      PointwiseCovers P (fun x y => ∀ i, R i x y) := by
  constructor
  · intro h x y hp i
    exact h i x y hp
  · intro h i x y hp
    exact h x y hp i

def partialSpec : Bool → Unit → Prop := fun b _ => b = false

theorem partial_unrealizable : ¬ Realizable partialSpec := by
  rintro ⟨f, hf⟩
  have h : (true : Bool) = false := hf true
  cases h

theorem partial_local_counterexample :
    ¬ PointwiseCovers partialSpec (fun _ _ => False) := by
  intro h
  exact h false () rfl

theorem partial_vacuously_covers_false :
    ImplementationCovers partialSpec (fun _ _ => False) :=
  unrealizable_vacuity partial_unrealizable

namespace Sorting

def Ordered (ys : List Nat) : Prop := ys.Pairwise (· ≤ ·)

def SameBag (xs ys : List Nat) : Prop :=
  ∀ a : Nat, xs.count a = ys.count a

def SameSupport (xs ys : List Nat) : Prop :=
  ∀ a : Nat, a ∈ xs ↔ a ∈ ys

def Reference (xs ys : List Nat) : Prop := Ordered ys ∧ SameBag xs ys

def Weak (xs ys : List Nat) : Prop :=
  Ordered ys ∧ xs.length = ys.length ∧ SameSupport xs ys

def PermutationContract (xs ys : List Nat) : Prop :=
  Ordered ys ∧ xs.Perm ys

theorem weak_witness : Weak [0, 0, 1] [0, 1, 1] := by
  refine ⟨by unfold Ordered; decide, by decide, ?_⟩
  intro a
  simp

theorem multiplicity_witness : ¬ SameBag [0, 0, 1] [0, 1, 1] := by
  intro h
  have hzero : (2 : Nat) = 1 := h 0
  cases hzero

theorem weak_fails_reference : ¬ PointwiseCovers Weak Reference := by
  intro h
  exact multiplicity_witness (h _ _ weak_witness).2

theorem permutation_preserves_counts {xs ys : List Nat} (h : xs.Perm ys) :
    SameBag xs ys := by
  intro a
  exact h.count_eq a

theorem permutation_contract_covers :
    PointwiseCovers PermutationContract Reference := by
  intro xs ys h
  exact ⟨h.1, permutation_preserves_counts h.2⟩

theorem permutation_implementation_covers :
    ImplementationCovers PermutationContract Reference :=
  pointwise_implies_implementation permutation_contract_covers

theorem bag_without_order_witness :
    SameBag [0, 1] [1, 0] ∧ ¬ Ordered [1, 0] := by
  constructor
  · exact permutation_preserves_counts (List.Perm.swap 1 0 [])
  · unfold Ordered
    decide

end Sorting

namespace Workflow

inductive Event where
  | begin
  | review
  | finish
  | cancel
  deriving DecidableEq, Repr

open Event

/-- Sticky flags record a begin preceding a review. Every finish checks the flags. -/
def reviewedFrom (begun reviewed : Bool) : List Event → Bool
  | [] => true
  | begin :: rest => reviewedFrom true reviewed rest
  | review :: rest => reviewedFrom begun (reviewed || begun) rest
  | finish :: rest => reviewed && reviewedFrom begun reviewed rest
  | cancel :: rest => reviewedFrom begun reviewed rest

def notCanceledFrom (canceled : Bool) : List Event → Bool
  | [] => true
  | cancel :: rest => notCanceledFrom true rest
  | finish :: rest => !canceled && notCanceledFrom canceled rest
  | begin :: rest => notCanceledFrom canceled rest
  | review :: rest => notCanceledFrom canceled rest

def Reviewed (t : List Event) : Prop := reviewedFrom false false t = true
def NotCanceled (t : List Event) : Prop := notCanceledFrom false t = true
def Once (t : List Event) : Prop := t.count finish ≤ 1
def Safe (t : List Event) : Prop := Reviewed t ∧ NotCanceled t ∧ Once t
def NoFinish (t : List Event) : Prop := finish ∉ t

/-- This existential completion witness is weaker than eventual progress. -/
def CanComplete (P : List Event → Prop) : Prop :=
  ∃ t, P t ∧ finish ∈ t

theorem reviewedFrom_of_no_finish (t : List Event) (h : NoFinish t) :
    ∀ begun reviewed, reviewedFrom begun reviewed t = true := by
  induction t with
  | nil => intros; rfl
  | cons e rest ih =>
    have hrest : NoFinish rest := by
      intro hm
      exact h (List.mem_cons_of_mem e hm)
    have he : e ≠ finish := by
      intro heq
      subst e
      exact h (List.mem_cons_self)
    intro begun reviewed
    cases e with
    | begin => exact ih hrest true reviewed
    | review => exact ih hrest begun (reviewed || begun)
    | finish => exact False.elim (he rfl)
    | cancel => exact ih hrest begun reviewed

theorem notCanceledFrom_of_no_finish (t : List Event) (h : NoFinish t) :
    ∀ canceled, notCanceledFrom canceled t = true := by
  induction t with
  | nil => intros; rfl
  | cons e rest ih =>
    have hrest : NoFinish rest := by
      intro hm
      exact h (List.mem_cons_of_mem e hm)
    have he : e ≠ finish := by
      intro heq
      subst e
      exact h (List.mem_cons_self)
    intro canceled
    cases e with
    | begin => exact ih hrest canceled
    | review => exact ih hrest canceled
    | finish => exact False.elim (he rfl)
    | cancel => exact ih hrest true

theorem no_finish_safe (t : List Event) (h : NoFinish t) : Safe t := by
  refine ⟨reviewedFrom_of_no_finish t h false false,
    notCanceledFrom_of_no_finish t h false, ?_⟩
  have hc : t.count finish = 0 := List.count_eq_zero.mpr h
  simp [Once, hc]

theorem blocked_completion : ¬ CanComplete NoFinish := by
  rintro ⟨t, hn, hf⟩
  exact hn hf

theorem safe_can_complete : CanComplete Safe := by
  refine ⟨[begin, review, finish], ?_, ?_⟩
  · unfold Safe Reviewed NotCanceled Once
    decide
  · decide

theorem omitted_review_witness :
    NotCanceled [finish] ∧ Once [finish] ∧ ¬ Reviewed [finish] := by
  unfold NotCanceled Once Reviewed
  decide

theorem omitted_cancel_witness :
    Reviewed [begin, review, cancel, finish] ∧
      Once [begin, review, cancel, finish] ∧
      ¬ NotCanceled [begin, review, cancel, finish] := by
  unfold NotCanceled Once Reviewed
  decide

theorem omitted_once_witness :
    Reviewed [begin, review, finish, finish] ∧
      NotCanceled [begin, review, finish, finish] ∧
      ¬ Once [begin, review, finish, finish] := by
  unfold NotCanceled Once Reviewed
  decide

/-- Discrete time is explicit; this definition places no fairness condition on t. -/
def tracePrefix (t : Nat → Event) : Nat → List Event
  | 0 => []
  | n + 1 => tracePrefix t n ++ [t n]

def PrefixSafe (t : Nat → Event) : Prop := ∀ n, Safe (tracePrefix t n)
def EventuallyFinish (t : Nat → Event) : Prop := ∃ n, t n = finish
def alwaysBegin : Nat → Event := fun _ => begin

theorem always_begin_no_finish (n : Nat) : NoFinish (tracePrefix alwaysBegin n) := by
  induction n with
  | zero => simp [NoFinish, tracePrefix]
  | succ n ih => simpa [NoFinish, tracePrefix, alwaysBegin] using ih

theorem always_begin_prefix_safe : PrefixSafe alwaysBegin := by
  intro n
  exact no_finish_safe _ (always_begin_no_finish n)

theorem always_begin_no_progress : ¬ EventuallyFinish alwaysBegin := by
  rintro ⟨n, h⟩
  cases h

theorem safety_does_not_imply_progress :
    ¬ (∀ t, PrefixSafe t → EventuallyFinish t) := by
  intro h
  exact always_begin_no_progress (h alwaysBegin always_begin_prefix_safe)

theorem completion_and_nonprogress_coexist :
    CanComplete Safe ∧ ∃ t, PrefixSafe t ∧ ¬ EventuallyFinish t := by
  exact ⟨safe_can_complete, alwaysBegin, always_begin_prefix_safe, always_begin_no_progress⟩

end Workflow

namespace ClaimCoverage

def Covers (approved assumptions conclusion : Prop) : Prop :=
  approved → assumptions → conclusion

theorem each_input_has_larger_output : ∀ n : Nat, ∃ m : Nat, n < m := by
  intro n
  exact ⟨n + 1, Nat.lt_succ_self n⟩

theorem one_output_for_all_inputs_impossible : ¬ ∃ m : Nat, ∀ n : Nat, n < m := by
  rintro ⟨m, h⟩
  exact (Nat.lt_irrefl m) (h m)

theorem quantifier_change_fails :
    ¬ ((∀ n : Nat, ∃ m : Nat, n < m) → (∃ m : Nat, ∀ n : Nat, n < m)) := by
  intro h
  exact one_output_for_all_inputs_impossible (h each_input_has_larger_output)

theorem finite_scope_witness (bound : Nat) :
    (∀ n : Nat, n ≤ bound → n ≤ bound) ∧ ¬ (∀ n : Nat, n ≤ bound) := by
  refine ⟨fun _ hn => hn, ?_⟩
  intro h
  exact (Nat.not_succ_le_self bound) (h (bound + 1))

theorem explicit_assumption_bridge (p q : Prop) : Covers (p → q) p q := by
  intro hpq hp
  exact hpq hp

end ClaimCoverage

end TraceFSC

#print axioms TraceFSC.patch_realizes
#print axioms TraceFSC.pointwise_implies_implementation
#print axioms TraceFSC.implementation_implies_pointwise
#print axioms TraceFSC.implementation_covers_iff_pointwise
#print axioms TraceFSC.realizable_iff_fibers
#print axioms TraceFSC.coverage_iff_pointwise_with_fibers
#print axioms TraceFSC.pointwise_countermodel
#print axioms TraceFSC.unrealizable_vacuity
#print axioms TraceFSC.pointwise_trans
#print axioms TraceFSC.stronger_candidate_covers
#print axioms TraceFSC.bundle_coverage_iff
#print axioms TraceFSC.partial_unrealizable
#print axioms TraceFSC.partial_local_counterexample
#print axioms TraceFSC.partial_vacuously_covers_false
#print axioms TraceFSC.Sorting.weak_witness
#print axioms TraceFSC.Sorting.multiplicity_witness
#print axioms TraceFSC.Sorting.weak_fails_reference
#print axioms TraceFSC.Sorting.permutation_preserves_counts
#print axioms TraceFSC.Sorting.permutation_contract_covers
#print axioms TraceFSC.Sorting.permutation_implementation_covers
#print axioms TraceFSC.Sorting.bag_without_order_witness
#print axioms TraceFSC.Workflow.reviewedFrom_of_no_finish
#print axioms TraceFSC.Workflow.notCanceledFrom_of_no_finish
#print axioms TraceFSC.Workflow.no_finish_safe
#print axioms TraceFSC.Workflow.blocked_completion
#print axioms TraceFSC.Workflow.safe_can_complete
#print axioms TraceFSC.Workflow.omitted_review_witness
#print axioms TraceFSC.Workflow.omitted_cancel_witness
#print axioms TraceFSC.Workflow.omitted_once_witness
#print axioms TraceFSC.Workflow.always_begin_no_finish
#print axioms TraceFSC.Workflow.always_begin_prefix_safe
#print axioms TraceFSC.Workflow.always_begin_no_progress
#print axioms TraceFSC.Workflow.safety_does_not_imply_progress
#print axioms TraceFSC.Workflow.completion_and_nonprogress_coexist
#print axioms TraceFSC.ClaimCoverage.each_input_has_larger_output
#print axioms TraceFSC.ClaimCoverage.one_output_for_all_inputs_impossible
#print axioms TraceFSC.ClaimCoverage.quantifier_change_fails
#print axioms TraceFSC.ClaimCoverage.finite_scope_witness
#print axioms TraceFSC.ClaimCoverage.explicit_assumption_bridge
