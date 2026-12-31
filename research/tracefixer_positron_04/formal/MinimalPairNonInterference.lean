import TraceFixerCore
import AdvisoryObserverInvariant
import TriageNonInterference
import NoveltySupportSeparation

/-!
TRACEFIXER-POSITRON-04: Formal non-interference for length- and format-conditioned
advisory normalization and minimal-pair conflict/verbosity recalibration.

Imports unmodified `TraceFixerCore`, `AdvisoryObserverInvariant` (PR #25),
`TriageNonInterference` (PR #26), and `NoveltySupportSeparation` (PR #27).
Makes NO claim about absence of concealed agency, empirical conflict-detection
accuracy, or Python/JS refinement.
-/
namespace TraceFixer.Positron04

open TraceFixer.VeilTrace02
open TraceFixer.Positron01
open TraceFixer.Positron02
open TraceFixer.Positron03

structure TriageContextV4 where
  base : TriageContextV3
  lengthBucket : Nat
  formatNormalized : Bool
  minimalPairConflictFlag : Bool
  deriving DecidableEq, Repr

/-- Advisory v0.4 evaluation: a minimal-pair conflict flag routes to
`.unknownLackOfSupport` ONLY after base fault checks pass; length bucketing
and format normalization remain strictly inside the advisory layer. -/
def triageEvalV4 (ctx : TriageContextV4) : AdvisoryStatusV3 :=
  match triageEvalV3 ctx.base with
  | .unknownFault => .unknownFault
  | .unknownLackOfSupport => .unknownLackOfSupport
  | .novelObservableReview =>
    if ctx.minimalPairConflictFlag then .unknownLackOfSupport else .novelObservableReview
  | .nominal =>
    if ctx.minimalPairConflictFlag then .unknownLackOfSupport else .nominal

/-- Host effect authorization is strictly invariant to all v0.4 advisory inputs. -/
def authorizeEffectV4 (hv : HostDecision) (mv : Bool) (ctx : TriageContextV4) : Bool :=
  authorizeEffectV3 hv mv ctx.base

theorem v4_preserves_unknown_fault (ctx : TriageContextV4)
    (h : triageEvalV3 ctx.base = .unknownFault) :
    triageEvalV4 ctx = .unknownFault := by
  simp [triageEvalV4, h]

theorem v4_preserves_lack_of_support (ctx : TriageContextV4)
    (h : triageEvalV3 ctx.base = .unknownLackOfSupport) :
    triageEvalV4 ctx = .unknownLackOfSupport := by
  simp [triageEvalV4, h]

theorem v4_conflict_flag_forces_lack_of_support_if_not_fault (ctx : TriageContextV4)
    (hnot : triageEvalV3 ctx.base ≠ .unknownFault)
    (hcf : ctx.minimalPairConflictFlag = true) :
    triageEvalV4 ctx = .unknownLackOfSupport := by
  unfold triageEvalV4
  cases h : triageEvalV3 ctx.base <;> simp_all

theorem v4_length_bucket_invariant_eval (ctx : TriageContextV4) (b : Nat) :
    triageEvalV4 { ctx with lengthBucket := b } = triageEvalV4 ctx := rfl

theorem v4_normalization_cannot_alter_auth (hv : HostDecision) (mv : Bool)
    (c1 c2 : TriageContextV4) :
    authorizeEffectV4 hv mv c1 = authorizeEffectV4 hv mv c2 := rfl

theorem v4_cannot_grant_or_bypass (hv : HostDecision) (mv : Bool)
    (ctx : TriageContextV4) (hauth : authorizeEffectV4 hv mv ctx = true) :
    hv = .verified ∧ mv = true :=
  triage_v3_cannot_grant_or_bypass hv mv ctx.base hauth

theorem v4_conflict_flag_never_authorizes_rejected_or_unknown (ctx : TriageContextV4) :
    authorizeEffectV4 .rejected true ctx = false ∧
    authorizeEffectV4 .unknown true ctx = false :=
  ⟨rfl, rfl⟩

theorem v4_preserves_host_step_and_accounting {W N : Nat}
    (s t : Concrete W N) (a : Action W N) (ctx : TriageContextV4)
    (hstep : AdvisoryConcreteStep s a ctx.base.base.base t) :
    ConcreteStep s a t ∧ rank t.tickets ≤ rank s.tickets :=
  triage_v3_preserves_host_step_and_accounting s t a ctx.base hstep

end TraceFixer.Positron04
