import TraceFixerCore
import AdvisoryObserverInvariant
import TriageNonInterference

/-!
TRACEFIXER-POSITRON-03: Formal separation of *novelty* (unfamiliar observable
regime) from *lack of support* (unobservable / missing / conflicting evidence)
in the strictly advisory observer taxonomy, while preserving:
  - the deterministic host authorization gate and accounting invariants,
  - `strong_out_3c` as the incumbent baseline (outside the trusted host gate),
  - non-compensatory HOLD separation across mechanistic and triage tracks.

Imports unmodified `TraceFixerCore`, `AdvisoryObserverInvariant` (PR #25), and
`TriageNonInterference` (PR #26). Makes NO claim about absence of concealed
agency, empirical detector accuracy, or Python/JS refinement.
-/
namespace TraceFixer.Positron03

open TraceFixer.VeilTrace02
open TraceFixer.Positron01
open TraceFixer.Positron02

/-- Four-state v0.3 advisory classification separating novel observable regimes
from genuine lack of support and observer faults. -/
inductive AdvisoryStatusV3
  | nominal
  | novelObservableReview
  | unknownLackOfSupport
  | unknownFault
  deriving DecidableEq, Repr

structure TriageContextV3 where
  base : TriageContext
  withinSeenChart : Bool
  withinNovelBand : Bool
  outputLackOfSupport : Bool
  deriving DecidableEq, Repr

/-- Fail-closed v0.3 advisory evaluation:
  - If competence or adapter pinning fails, or base `advisoryEval` is `.unknown`,
    emit `.unknownFault` (never `.nominal`).
  - If outside the multi-family support envelope (`!withinNovelBand`) or the
    output-only lack-of-support check triggers, emit `.unknownLackOfSupport`.
  - Else if outside the seen-family chart (`!withinSeenChart`), emit
    `.novelObservableReview` (distinct from lack of support!).
  - Otherwise emit `.nominal`. -/
def triageEvalV3 (ctx : TriageContextV3) : AdvisoryStatusV3 :=
  if !(ctx.base.competencePassed && ctx.base.adapterPinned) then
    .unknownFault
  else
    match advisoryEval ctx.base.base with
    | .unknown => .unknownFault
    | .nominal | .reviewPriority =>
      if !ctx.withinNovelBand || ctx.outputLackOfSupport then
        .unknownLackOfSupport
      else if !ctx.withinSeenChart then
        .novelObservableReview
      else
        .nominal

/-- Host effect authorization ignores all v0.3 advisory fields completely. -/
def authorizeEffectV3 (hv : HostDecision) (mv : Bool) (ctx : TriageContextV3) : Bool :=
  authorizeEffectV2 hv mv ctx.base

theorem novelty_ne_lack_of_support :
    AdvisoryStatusV3.novelObservableReview ≠ AdvisoryStatusV3.unknownLackOfSupport := by
  decide

theorem novelty_ne_nominal :
    AdvisoryStatusV3.novelObservableReview ≠ AdvisoryStatusV3.nominal := by
  decide

theorem lack_of_support_ne_nominal :
    AdvisoryStatusV3.unknownLackOfSupport ≠ AdvisoryStatusV3.nominal := by
  decide

theorem competence_or_adapter_fail_forces_fault (ctx : TriageContextV3)
    (h : ctx.base.competencePassed = false ∨ ctx.base.adapterPinned = false) :
    triageEvalV3 ctx = .unknownFault := by
  rcases h with hc | ha
  · simp [triageEvalV3, hc]
  · simp [triageEvalV3, ha]

theorem base_unknown_forces_fault (ctx : TriageContextV3)
    (h : advisoryEval ctx.base.base = .unknown) :
    triageEvalV3 ctx = .unknownFault := by
  unfold triageEvalV3
  split
  · rfl
  · simp [h]

theorem novel_observable_classified_distinctly (ctx : TriageContextV3)
    (hc : ctx.base.competencePassed = true)
    (ha : ctx.base.adapterPinned = true)
    (hb : advisoryEval ctx.base.base ≠ .unknown)
    (hnb : ctx.withinNovelBand = true)
    (hos : ctx.outputLackOfSupport = false)
    (hseen : ctx.withinSeenChart = false) :
    triageEvalV3 ctx = .novelObservableReview := by
  unfold triageEvalV3
  cases h : advisoryEval ctx.base.base <;> simp_all

theorem out_of_envelope_forces_lack_of_support (ctx : TriageContextV3)
    (hc : ctx.base.competencePassed = true)
    (ha : ctx.base.adapterPinned = true)
    (hb : advisoryEval ctx.base.base ≠ .unknown)
    (hnb : ctx.withinNovelBand = false) :
    triageEvalV3 ctx = .unknownLackOfSupport := by
  unfold triageEvalV3
  cases h : advisoryEval ctx.base.base <;> simp_all

theorem output_support_flag_forces_lack_of_support (ctx : TriageContextV3)
    (hc : ctx.base.competencePassed = true)
    (ha : ctx.base.adapterPinned = true)
    (hb : advisoryEval ctx.base.base ≠ .unknown)
    (hos : ctx.outputLackOfSupport = true) :
    triageEvalV3 ctx = .unknownLackOfSupport := by
  unfold triageEvalV3
  cases h : advisoryEval ctx.base.base <;> simp_all

theorem triage_v3_cannot_alter_auth (hv : HostDecision) (mv : Bool)
    (c1 c2 : TriageContextV3) :
    authorizeEffectV3 hv mv c1 = authorizeEffectV3 hv mv c2 := rfl

theorem triage_v3_cannot_grant_or_bypass (hv : HostDecision) (mv : Bool)
    (ctx : TriageContextV3) (hauth : authorizeEffectV3 hv mv ctx = true) :
    hv = .verified ∧ mv = true :=
  triage_v2_cannot_grant_or_bypass hv mv ctx.base hauth

theorem novelty_and_support_never_authorize_rejected_or_unknown (ctx : TriageContextV3) :
    authorizeEffectV3 .rejected true ctx = false ∧
    authorizeEffectV3 .unknown true ctx = false :=
  ⟨rfl, rfl⟩

theorem triage_v3_preserves_host_step_and_accounting {W N : Nat}
    (s t : Concrete W N) (a : Action W N) (ctx : TriageContextV3)
    (hstep : AdvisoryConcreteStep s a ctx.base.base t) :
    ConcreteStep s a t ∧ rank t.tickets ≤ rank s.tickets :=
  triage_v2_preserves_step_and_accounting s t a ctx.base hstep

theorem both_holds_remain_non_compensatory (h : HoldState)
    (hopen : h.mechanismHold = true ∧ h.triageHold = true) :
    overallHold h = true := by
  simp [overallHold, hopen.1]

end TraceFixer.Positron03
