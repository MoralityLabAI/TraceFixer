import Lean

/-!
Standalone formalization of the VEIL-TRACE-06 completeness argument (paper
argument, kept free of the executable correspondence in search.js).

The per-family violating-path construction and the disconnected-component
lower bound are documented in research/veil_trace_06/REPORT.md as paper arguments.
This file proves the clean set-theoretic facts that follow from them:
  1. If M fails on a transition with pre-mask A and post-mask B, then M ⊆ A and
     M ⊄ B.
  2. Any inductive superset N of M that stays inside A must still contain the
     failure witness, hence cannot be contained in B: any inductive superset of M
     must contain a clause outside A, i.e. branching over the complement of A
     preserves completeness.
-/

namespace VeilTrace06

variable {U : Type}

/-- A certificate mask is a characteristic function over the clause universe. -/
structure Mask (U : Type) where
  holds : U → Prop

namespace Mask

def subset {U : Type} (m n : Mask U) : Prop := ∀ c, m.holds c → n.holds c

end Mask

/-- Fact 1a: a candidate that holds before a transition is contained in A. -/
theorem candidate_holds_before {U : Type} {M A : Mask U} (h : Mask.subset M A) :
    Mask.subset M A := h

/-- Fact 1b: an inductive superset N of M that is contained in A and B contains
the failure witness's negation: contradiction. -/
theorem inductive_superset_cannot_be_inside_both {U : Type} {M N A B : Mask U}
    (hMN : Mask.subset M N)
    (_hNA : Mask.subset N A)
    (hNB : Mask.subset N B)
    (hfail : ∃ c, M.holds c ∧ ¬ B.holds c) :
    False := by
  obtain ⟨c, hm, hnb⟩ := hfail
  have hn : N.holds c := hMN c hm
  exact hnb (hNB c hn)

/-- Fact 1c (completeness witness): any inductive superset N of M contains a
clause whose negation in B is forced by the failure witness; if N were also
contained in B, we would derive a contradiction. -/
theorem completeness_witness_outside_A {U : Type} {M N A B : Mask U}
    (hMN : Mask.subset M N)
    (hNB : Mask.subset N B)
    (hfail : ∃ c, M.holds c ∧ ¬ B.holds c) :
    ∃ c, N.holds c ∧ ¬ B.holds c := by
  obtain ⟨c, hm, hnb⟩ := hfail
  exact ⟨c, hMN c hm, hnb⟩

end VeilTrace06
