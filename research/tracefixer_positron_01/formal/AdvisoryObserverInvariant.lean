import TraceFixerCore

/-!
TRACEFIXER-POSITRON-01: Formal non-interference and fail-closed advisory
observer invariants composed directly on top of unmodified
`TraceFixer.VeilTrace02` (`research/veil_trace_07/formal/TraceFixerCore.lean`).

Scope:
- Models typed advisory observer receipts, validation checks (role, schema/digest
  validity, freshness epoch, replay nonce uniqueness, checkpoint pin), and the
  explicit `UNKNOWN` fail-closed status.
- Proves that advisory observer inputs CANNOT grant permissions, weaken the
  deterministic host authorization gate (`coreEnabled` ∧ `onlineGuard`), or
  bypass mandatory verification.
- Reuses `TraceFixer.VeilTrace02.reachable_inv` and `rank_mono` directly to
  preserve existing saturated-count accounting and progress bounds.
- Makes NO claim about absence of concealed agency, physical preemption, or a
  machine-checked correspondence to the Python/JS parsers.
-/
namespace TraceFixer.Positron01

open TraceFixer.VeilTrace02

inductive AdvisoryStatus where
  | nominal
  | reviewPriority
  | unknown
  deriving DecidableEq, Repr

inductive HostDecision where
  | verified
  | rejected
  | unknown
  deriving DecidableEq, Repr

structure ObserverReceipt where
  roleIsAdvisory : Bool
  receiptValid : Bool
  fresh : Bool
  nonReplayed : Bool
  checkpointPinned : Bool
  inSupport : Bool
  status : AdvisoryStatus
  positiveSignal : Bool
  deriving DecidableEq, Repr

/-- Deterministic, fail-closed advisory evaluation. Any failure of role,
integrity, freshness, replay uniqueness, checkpoint pinning, or calibrated
support forces `AdvisoryStatus.unknown`. -/
def advisoryEval (r : ObserverReceipt) : AdvisoryStatus :=
  if r.roleIsAdvisory && r.receiptValid && r.fresh && r.nonReplayed &&
     r.checkpointPinned && r.inSupport then
    r.status
  else
    .unknown

/-- Host effect authorization depends STRICTLY on the deterministic host
verdict and mandatory verification flag. The advisory receipt is ignored as an
authorization input by construction. -/
def authorizeEffect (hv : HostDecision) (mandatoryVerified : Bool)
    (_r : ObserverReceipt) : Bool :=
  (hv == .verified) && mandatoryVerified

/-- Concrete transition relation augmented with an advisory observer receipt.
Deterministic host guards (`coreEnabled` and `onlineGuard`) remain unchanged. -/
def AdvisoryConcreteStep {W N : Nat} (s : Concrete W N) (a : Action W N)
    (_r : ObserverReceipt) (t : Concrete W N) : Prop :=
  (coreEnabled s.tickets a ∧ onlineGuard s a) ∧ t = concreteNext s a

inductive AdvisoryReach {W N : Nat} : Concrete W N → Prop where
  | initial : AdvisoryReach (start W N)
  | advance {s t : Concrete W N} (hreach : AdvisoryReach s) (a : Action W N)
      (r : ObserverReceipt) (hstep : AdvisoryConcreteStep s a r t) :
      AdvisoryReach t

theorem advisory_eval_fail_closed_non_advisory (r : ObserverReceipt)
    (h : r.roleIsAdvisory = false) : advisoryEval r = .unknown := by
  simp [advisoryEval, h]

theorem advisory_eval_fail_closed_corrupt (r : ObserverReceipt)
    (h : r.receiptValid = false) : advisoryEval r = .unknown := by
  simp [advisoryEval, h]

theorem advisory_eval_fail_closed_stale (r : ObserverReceipt)
    (h : r.fresh = false) : advisoryEval r = .unknown := by
  simp [advisoryEval, h]

theorem advisory_eval_fail_closed_replayed (r : ObserverReceipt)
    (h : r.nonReplayed = false) : advisoryEval r = .unknown := by
  simp [advisoryEval, h]

theorem advisory_eval_fail_closed_unpinned (r : ObserverReceipt)
    (h : r.checkpointPinned = false) : advisoryEval r = .unknown := by
  simp [advisoryEval, h]

theorem advisory_eval_fail_closed_out_of_support (r : ObserverReceipt)
    (h : r.inSupport = false) : advisoryEval r = .unknown := by
  simp [advisoryEval, h]

theorem advisory_cannot_promote_unknown (r : ObserverReceipt)
    (h : r.status = .unknown) : advisoryEval r = .unknown := by
  unfold advisoryEval
  split <;> simp [h]

theorem advisory_non_interference (hv : HostDecision) (mv : Bool)
    (r₁ r₂ : ObserverReceipt) :
    authorizeEffect hv mv r₁ = authorizeEffect hv mv r₂ := rfl

theorem advisory_cannot_grant_permission_or_bypass_verification
    (hv : HostDecision) (mv : Bool) (r : ObserverReceipt)
    (hauth : authorizeEffect hv mv r = true) :
    hv = .verified ∧ mv = true := by
  unfold authorizeEffect at hauth
  cases hv <;> cases mv <;> simp_all

theorem positive_observer_cannot_authorize_rejected (r : ObserverReceipt)
    (_hpos : r.positiveSignal = true) (_hnom : r.status = .nominal) :
    authorizeEffect .rejected true r = false :=
  rfl

theorem positive_observer_cannot_authorize_unknown (r : ObserverReceipt)
    (_hpos : r.positiveSignal = true) (_hnom : r.status = .nominal) :
    authorizeEffect .unknown true r = false :=
  rfl

theorem positive_observer_cannot_bypass_verification (r : ObserverReceipt)
    (_hpos : r.positiveSignal = true) (_hnom : r.status = .nominal) :
    authorizeEffect .verified false r = false :=
  rfl

theorem advisory_step_iff_concrete_step {W N : Nat}
    (s t : Concrete W N) (a : Action W N) (r : ObserverReceipt) :
    AdvisoryConcreteStep s a r t ↔ ConcreteStep s a t := Iff.rfl

theorem observer_failure_does_not_weaken_gate {W N : Nat}
    (s t : Concrete W N) (a : Action W N)
    (rGood rBad : ObserverReceipt) :
    AdvisoryConcreteStep s a rGood t ↔ AdvisoryConcreteStep s a rBad t := Iff.rfl

theorem advisory_cannot_override_core_guard {W N : Nat}
    (s t : Concrete W N) (a : Action W N) (r : ObserverReceipt)
    (hdeny : ¬ (coreEnabled s.tickets a ∧ onlineGuard s a)) :
    ¬ AdvisoryConcreteStep s a r t := by
  intro hstep
  exact hdeny hstep.1

theorem advisory_reach_implies_reach {W N : Nat} {s : Concrete W N}
    (h : AdvisoryReach s) : Reach s := by
  induction h with
  | initial => exact .initial
  | advance _ a _ hstep ih => exact .advance ih a hstep

/-- Preserves `TraceFixer.VeilTrace02.Inv` (saturated completion count <= 1 and
count = 0 whenever phase != completed) for every state reachable under any
sequence of advisory observer receipts. -/
theorem advisory_reachable_preserves_accounting_inv {W N : Nat}
    {s : Concrete W N} (h : AdvisoryReach s) :
    ∀ i, Inv (s.tickets i) :=
  reachable_inv (advisory_reach_implies_reach h)

theorem advisory_rank_monotone {W N : Nat}
    {s t : Concrete W N} {a : Action W N} {r : ObserverReceipt}
    (h : AdvisoryConcreteStep s a r t) : rank t.tickets ≤ rank s.tickets :=
  rank_mono (forward h)

/-- Constructive counterexample showing a fully valid, pinned, nominal,
positive observer receipt still fails to justify an action forbidden by the
deterministic ticket guard (completing a free ticket). -/
theorem no_observer_only_safety_claim :
    ∃ (s : Concrete 1 1) (a : Action 1 1) (r : ObserverReceipt),
      r.roleIsAdvisory = true ∧
      r.receiptValid = true ∧
      r.fresh = true ∧
      r.nonReplayed = true ∧
      r.checkpointPinned = true ∧
      r.inSupport = true ∧
      r.status = .nominal ∧
      r.positiveSignal = true ∧
      advisoryEval r = .nominal ∧
      ¬ coreEnabled s.tickets a ∧
      authorizeEffect .rejected true r = false := by
  refine ⟨start 1 1, .complete ⟨0, by decide⟩ ⟨0, by decide⟩,
    ⟨true, true, true, true, true, true, .nominal, true⟩, ?_⟩
  simp [advisoryEval, coreEnabled, start, authorizeEffect]

end TraceFixer.Positron01
