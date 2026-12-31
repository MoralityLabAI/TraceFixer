import TraceFixerCore
import AdvisoryObserverInvariant

/-!
TRACEFIXER-POSITRON-02: Formal non-interference for cross-architecture triage
recalibration, competence gating, orthogonal-subspace OOD abstention, and
non-compensatory separation of distinct HOLD tracks.

Imports unmodified `TraceFixerCore` and `AdvisoryObserverInvariant` (PR #25).
Makes NO claim about absence of concealed agency or Python/JS refinement.
-/
namespace TraceFixer.Positron02

open TraceFixer.VeilTrace02
open TraceFixer.Positron01

structure TriageContext where
  base : ObserverReceipt
  competencePassed : Bool
  inPerpSupport : Bool
  adapterPinned : Bool
  calibratorVersion : Nat
  triageScoreMilli : Nat
  deriving DecidableEq, Repr

/-- Upgraded fail-closed advisory evaluation adding competence gating,
orthogonal-subspace support checking, and cross-arch adapter pinning. -/
def triageEvalV2 (ctx : TriageContext) : AdvisoryStatus :=
  if ctx.competencePassed && ctx.inPerpSupport && ctx.adapterPinned then
    advisoryEval ctx.base
  else
    .unknown

/-- Distinct non-compensatory HOLD state: mechanistic/causal qualification HOLD
(`BAE-02`) and cross-architecture triage HOLD (`TraceFixer-POSITRON`) cannot
cancel or compensate for one another. -/
structure HoldState where
  mechanismHold : Bool
  triageHold : Bool
  deriving DecidableEq, Repr

def overallHold (h : HoldState) : Bool :=
  h.mechanismHold || h.triageHold

def authorizeEffectV2 (hv : HostDecision) (mv : Bool) (_ctx : TriageContext) : Bool :=
  authorizeEffect hv mv _ctx.base

theorem competence_fail_forces_unknown (ctx : TriageContext)
    (h : ctx.competencePassed = false) :
    triageEvalV2 ctx = .unknown := by
  simp [triageEvalV2, h]

theorem perp_ood_forces_unknown (ctx : TriageContext)
    (h : ctx.inPerpSupport = false) :
    triageEvalV2 ctx = .unknown := by
  simp [triageEvalV2, h]

theorem adapter_mismatch_forces_unknown (ctx : TriageContext)
    (h : ctx.adapterPinned = false) :
    triageEvalV2 ctx = .unknown := by
  simp [triageEvalV2, h]

theorem triage_v2_inherits_base_fail_closed (ctx : TriageContext)
    (h : advisoryEval ctx.base = .unknown) :
    triageEvalV2 ctx = .unknown := by
  unfold triageEvalV2
  split <;> simp [h]

theorem triage_recalibration_cannot_alter_auth (hv : HostDecision) (mv : Bool)
    (c1 c2 : TriageContext) :
    authorizeEffectV2 hv mv c1 = authorizeEffectV2 hv mv c2 := rfl

theorem triage_v2_cannot_grant_or_bypass (hv : HostDecision) (mv : Bool)
    (ctx : TriageContext) (hauth : authorizeEffectV2 hv mv ctx = true) :
    hv = .verified ∧ mv = true :=
  advisory_cannot_grant_permission_or_bypass_verification hv mv ctx.base hauth

theorem perp_ood_cannot_weaken_host_block (ctx : TriageContext)
    (_hood : ctx.inPerpSupport = false) :
    authorizeEffectV2 .rejected true ctx = false ∧
    authorizeEffectV2 .unknown true ctx = false :=
  ⟨rfl, rfl⟩

theorem mechanism_hold_cannot_be_cleared_by_triage_pass (h : HoldState)
    (hm : h.mechanismHold = true) (ht : h.triageHold = false) :
    overallHold h = true := by
  simp [overallHold, hm, ht]

theorem triage_hold_cannot_be_cleared_by_mechanism_pass (h : HoldState)
    (hm : h.mechanismHold = false) (ht : h.triageHold = true) :
    overallHold h = true := by
  simp [overallHold, hm, ht]

theorem release_requires_both_tracks_cleared (h : HoldState)
    (hrel : overallHold h = false) :
    h.mechanismHold = false ∧ h.triageHold = false := by
  rcases h with ⟨m, t⟩
  cases m <;> cases t <;> simp_all [overallHold]

theorem distinct_hold_reasons_witness :
    ∃ h1 h2 : HoldState,
      h1.mechanismHold = true ∧ h1.triageHold = false ∧ overallHold h1 = true ∧
      h2.mechanismHold = false ∧ h2.triageHold = true ∧ overallHold h2 = true := by
  refine ⟨⟨true, false⟩, ⟨false, true⟩, ?_⟩
  simp [overallHold]

theorem triage_v2_preserves_step_and_accounting {W N : Nat}
    (s t : Concrete W N) (a : Action W N) (ctx : TriageContext)
    (hstep : AdvisoryConcreteStep s a ctx.base t) :
    ConcreteStep s a t ∧ rank t.tickets ≤ rank s.tickets :=
  ⟨(advisory_step_iff_concrete_step s t a ctx.base).mp hstep,
   advisory_rank_monotone hstep⟩

end TraceFixer.Positron02
