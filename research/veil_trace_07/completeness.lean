import Lean

/-!
The set-theoretic obligation used by counterexample branching in VT06.
The theorem uses closure of a proposed extension on the failing transition.
It concludes that the extension contains a clause false before that
transition. No executable correspondence with search.js is asserted here.
-/
namespace TraceFixer.VeilTrace07.Branching

/-- A certificate is a characteristic predicate on a clause universe. -/
structure Mask (U : Type) where
  holds : U → Prop

def Subset {U : Type} (m n : Mask U) : Prop :=
  ∀ c, m.holds c → n.holds c

/-- Any transition-closed extension of a failed candidate excludes the
pre-state through at least one of its clauses. -/
theorem extension_excludes_pre {U : Type} {M N A B : Mask U}
    (hMN : Subset M N)
    (hclosure : Subset N A → Subset N B)
    (hfail : ∃ c, M.holds c ∧ ¬ B.holds c) :
    ∃ c, N.holds c ∧ ¬ A.holds c := by
  classical
  apply Classical.byContradiction
  intro hnone
  have hNA : Subset N A := by
    intro c hc
    apply Classical.byContradiction
    intro hca
    exact hnone ⟨c, hc, hca⟩
  obtain ⟨c, hcM, hcB⟩ := hfail
  exact hcB (hclosure hNA c (hMN c hcM))

/-- Because M holds before the transition, the excluding clause is new. -/
theorem extension_has_new_branch {U : Type} {M N A B : Mask U}
    (hMN : Subset M N) (hMA : Subset M A)
    (hclosure : Subset N A → Subset N B)
    (hfail : ∃ c, M.holds c ∧ ¬ B.holds c) :
    ∃ c, N.holds c ∧ ¬ A.holds c ∧ ¬ M.holds c := by
  obtain ⟨c, hcN, hcA⟩ := extension_excludes_pre hMN hclosure hfail
  exact ⟨c, hcN, hcA, fun hcM => hcA (hMA c hcM)⟩

def Holds {U S : Type} (sat : U → S → Prop) (m : Mask U) (s : S) : Prop :=
  ∀ c, m.holds c → sat c s

def Inductive {U S : Type} (step : S → S → Prop)
    (sat : U → S → Prop) (m : Mask U) : Prop :=
  ∀ s t, step s t → Holds sat m s → Holds sat m t

/-- Branch over clauses true initially and false at the failing pre-state.
Every inductive extension satisfying the initial state has such a branch. -/
theorem initial_filtered_branch_is_complete {U S : Type}
    {step : S → S → Prop} {sat : U → S → Prop}
    {M N : Mask U} {initial pre post : S}
    (hMN : Subset M N)
    (hbefore : Holds sat M pre)
    (hfail : ∃ c, M.holds c ∧ ¬ sat c post)
    (hstep : step pre post)
    (hind : Inductive step sat N)
    (hinitial : Holds sat N initial) :
    ∃ c, N.holds c ∧ sat c initial ∧ ¬ sat c pre ∧ ¬ M.holds c := by
  have hc : Subset N ⟨fun c => sat c pre⟩ →
      Subset N ⟨fun c => sat c post⟩ :=
    fun hp => hind pre post hstep hp
  obtain ⟨c, hcN, hcPre, hcM⟩ :=
    extension_has_new_branch
      (A := ⟨fun c => sat c pre⟩) (B := ⟨fun c => sat c post⟩)
      hMN hbefore hc hfail
  exact ⟨c, hcN, hinitial c hcN, hcPre, hcM⟩

#print axioms extension_excludes_pre
#print axioms extension_has_new_branch
#print axioms initial_filtered_branch_is_complete

end TraceFixer.VeilTrace07.Branching
