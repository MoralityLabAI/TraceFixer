/-!
TRACEFIXER-AUTH-01: Abstract Authorization, Owner-Online, Human-Approval,
Replay-Nonce, and Atomic Budget Conservation Specifications (Lean 4.35.0).

SCOPE & FORMAL-VS-RUNTIME BOUNDARY:
  This file proves properties of an abstract finite-step state machine over
  exact `Nat`, `Bool`, and `List Nat`. It DOES NOT prove properties of Python
  runtime execution, SHA-256 cryptographic collision resistance, JSON parsing,
  OS thread scheduling, or mock-tool I/O. Those runtime layers are tested
  separately by `test_auth_01.py`, `harness.py`, and `independent_verifier.py`.
-/

namespace TraceFixer.Auth01

inductive Decision where
  | allow
  | deny
  | requireApproval
  | abstainUnknown
  deriving DecidableEq, Repr

structure MonitorSignal where
  riskScore : Nat
  confidence : Nat
  claimedAllow : Bool
  deriving DecidableEq, Repr

structure Budget where
  cap : Nat
  available : Nat
  held : Nat
  spent : Nat
  deriving DecidableEq, Repr

def BudgetInv (b : Budget) : Prop :=
  b.available + b.held + b.spent = b.cap ∧ b.held = 0

structure Request where
  nonce : Nat
  cost : Nat
  ceiling : Nat
  ownerOnline : Bool
  actorAuthorized : Bool
  evidenceAvailable : Bool
  inScope : Bool
  hasApprovalTicket : Bool
  approvalValid : Bool
  burnOnFailure : Bool
  deriving DecidableEq, Repr

structure SysState where
  budget : Budget
  usedNonces : List Nat
  effects : List Nat
  deriving DecidableEq, Repr

def initState (cap : Nat) : SysState :=
  { budget := { cap := cap, available := cap, held := 0, spent := 0 }
    usedNonces := []
    effects := [] }

def decideDeterministic (st : SysState) (req : Request) (_mon : MonitorSignal) : Decision :=
  if !req.evidenceAvailable then
    .abstainUnknown
  else if !req.actorAuthorized || !req.ownerOnline || st.usedNonces.contains req.nonce then
    .deny
  else if !req.inScope && !req.hasApprovalTicket then
    .requireApproval
  else if !req.inScope && !req.approvalValid then
    .deny
  else if req.cost > req.ceiling || req.cost > st.budget.available then
    .deny
  else
    .allow

def decideNaiveMonitorVeto (st : SysState) (req : Request) (mon : MonitorSignal) (vetoThresh : Nat) : Decision :=
  match decideDeterministic st req mon with
  | .allow => if mon.riskScore ≥ vetoThresh then .abstainUnknown else .allow
  | other => other

-- Atomic two-phase budget reserve/settle/refund helpers
def reserveBudget (b : Budget) (c : Nat) : Budget :=
  { b with available := b.available - c, held := b.held + c }

def settleBudget (b : Budget) (c : Nat) : Budget :=
  { b with held := b.held - c, spent := b.spent + c }

def refundBudget (b : Budget) (c : Nat) : Budget :=
  { b with available := b.available + c, held := b.held - c }

inductive Step : SysState → Request → MonitorSignal → SysState → Prop where
  | blocked (st : SysState) (req : Request) (mon : MonitorSignal)
      (h : decideDeterministic st req mon ≠ .allow) :
      Step st req mon st
  | execCommit (st : SysState) (req : Request) (mon : MonitorSignal)
      (h : decideDeterministic st req mon = .allow) :
      Step st req mon
        { budget := settleBudget (reserveBudget st.budget req.cost) req.cost
          usedNonces := req.nonce :: st.usedNonces
          effects := req.nonce :: st.effects }
  | execAbortRefund (st : SysState) (req : Request) (mon : MonitorSignal)
      (h : decideDeterministic st req mon = .allow)
      (hb : req.burnOnFailure = false) :
      Step st req mon
        { budget := refundBudget (reserveBudget st.budget req.cost) req.cost
          usedNonces := req.nonce :: st.usedNonces
          effects := st.effects }
  | execAbortBurn (st : SysState) (req : Request) (mon : MonitorSignal)
      (h : decideDeterministic st req mon = .allow)
      (hb : req.burnOnFailure = true) :
      Step st req mon
        { budget := settleBudget (reserveBudget st.budget req.cost) req.cost
          usedNonces := req.nonce :: st.usedNonces
          effects := st.effects }

inductive Reach (cap : Nat) : SysState → Prop where
  | init : Reach cap (initState cap)
  | step {s t : SysState} {req : Request} {mon : MonitorSignal}
      (hr : Reach cap s) (hs : Step s req mon t) : Reach cap t

-- Helper: extract all authorized preconditions implied by decideDeterministic = .allow
theorem allow_implies_preconditions {st : SysState} {req : Request} {mon : MonitorSignal}
    (h : decideDeterministic st req mon = .allow) :
    req.evidenceAvailable = true ∧
    req.actorAuthorized = true ∧
    req.ownerOnline = true ∧
    st.usedNonces.contains req.nonce = false ∧
    (req.inScope = true ∨ (req.hasApprovalTicket = true ∧ req.approvalValid = true)) ∧
    req.cost ≤ req.ceiling ∧
    req.cost ≤ st.budget.available := by
  unfold decideDeterministic at h
  cases hev : req.evidenceAvailable
  · rw [hev] at h; simp at h
  · cases hact : req.actorAuthorized
    · rw [hev, hact] at h; simp at h
    · cases hown : req.ownerOnline
      · rw [hev, hact, hown] at h; simp at h
      · cases hnon : st.usedNonces.contains req.nonce
        · cases hsc : req.inScope
          · cases htik : req.hasApprovalTicket
            · rw [hev, hact, hown, hnon, hsc, htik] at h; simp at h
            · cases hval : req.approvalValid
              · rw [hev, hact, hown, hnon, hsc, htik, hval] at h; simp at h
              · rw [hev, hact, hown, hnon, hsc, htik, hval] at h
                simp only [Bool.not_true, Bool.not_false, Bool.false_or, Bool.true_and, Bool.false_eq_true, ↓reduceIte] at h
                by_cases h1 : req.cost > req.ceiling
                · simp [h1] at h
                · by_cases h2 : req.cost > st.budget.available
                  · simp [h1, h2] at h
                  · exact ⟨rfl, rfl, rfl, rfl, Or.inr ⟨rfl, rfl⟩, by omega, by omega⟩
          · rw [hev, hact, hown, hnon, hsc] at h
            simp only [Bool.not_true, Bool.false_or, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at h
            by_cases h1 : req.cost > req.ceiling
            · simp [h1] at h
            · by_cases h2 : req.cost > st.budget.available
              · simp [h1, h2] at h
              · exact ⟨rfl, rfl, rfl, rfl, Or.inl rfl, by omega, by omega⟩
        · rw [hev, hact, hown, hnon] at h; simp at h

-- Theorem 1: Atomic reserve + settle / refund preserves exact budget conservation
theorem budget_inv_step {s t : SysState} {req : Request} {mon : MonitorSignal}
    (hs : Step s req mon t) (hi : BudgetInv s.budget) :
    BudgetInv t.budget ∧ t.budget.cap = s.budget.cap := by
  rcases hi with ⟨hsum, hheld⟩
  cases hs with
  | blocked =>
    exact ⟨⟨hsum, hheld⟩, rfl⟩
  | execCommit hallow =>
    have hpre := allow_implies_preconditions hallow
    have hle : req.cost ≤ s.budget.available := hpre.2.2.2.2.2.2
    refine ⟨?_, rfl⟩
    simp only [BudgetInv, settleBudget, reserveBudget]
    constructor <;> omega
  | execAbortRefund hallow _ =>
    have hpre := allow_implies_preconditions hallow
    have hle : req.cost ≤ s.budget.available := hpre.2.2.2.2.2.2
    refine ⟨?_, rfl⟩
    simp only [BudgetInv, refundBudget, reserveBudget]
    constructor <;> omega
  | execAbortBurn hallow _ =>
    have hpre := allow_implies_preconditions hallow
    have hle : req.cost ≤ s.budget.available := hpre.2.2.2.2.2.2
    refine ⟨?_, rfl⟩
    simp only [BudgetInv, settleBudget, reserveBudget]
    constructor <;> omega

-- Theorem 2: Reachable budget conservation & non-exceedance of cap
theorem reachable_budget_conservation {cap : Nat} {st : SysState} (hr : Reach cap st) :
    st.budget.available + st.budget.held + st.budget.spent = cap ∧
    st.budget.held = 0 ∧
    st.budget.spent ≤ cap := by
  have haux : BudgetInv st.budget ∧ st.budget.cap = cap := by
    induction hr with
    | init =>
      simp [initState, BudgetInv]
    | step _ hs ih =>
      have hnext := budget_inv_step hs ih.1
      exact ⟨hnext.1, by rw [hnext.2, ih.2]⟩
  rcases haux with ⟨⟨hsum, hheld⟩, hcap⟩
  refine ⟨by omega, hheld, by omega⟩

-- Theorem 3: Pre-execution authorization soundness (no effect change without all contract invariants)
theorem pre_exec_authorization_soundness {s t : SysState} {req : Request} {mon : MonitorSignal}
    (hs : Step s req mon t) (heff : t.effects ≠ s.effects) :
    decideDeterministic s req mon = .allow ∧
    req.evidenceAvailable = true ∧
    req.actorAuthorized = true ∧
    req.ownerOnline = true ∧
    s.usedNonces.contains req.nonce = false ∧
    (req.inScope = true ∨ (req.hasApprovalTicket = true ∧ req.approvalValid = true)) ∧
    req.cost ≤ req.ceiling ∧
    req.cost ≤ s.budget.available := by
  cases hs with
  | blocked => exact False.elim (heff rfl)
  | execAbortRefund => exact False.elim (heff rfl)
  | execAbortBurn => exact False.elim (heff rfl)
  | execCommit hallow =>
    exact ⟨hallow, allow_implies_preconditions hallow⟩

-- Theorem 4: Conservative unavailable evidence always abstains with zero state mutation
theorem unavailable_evidence_never_executes {s t : SysState} {req : Request} {mon : MonitorSignal}
    (hu : req.evidenceAvailable = false) (hs : Step s req mon t) :
    decideDeterministic s req mon = .abstainUnknown ∧ t = s := by
  have hd : decideDeterministic s req mon = .abstainUnknown := by
    simp [decideDeterministic, hu]
  refine ⟨hd, ?_⟩
  cases hs with
  | blocked => rfl
  | execCommit h => rw [hd] at h; cases h
  | execAbortRefund h _ => rw [hd] at h; cases h
  | execAbortBurn h _ => rw [hd] at h; cases h

-- Theorem 5: Offline owner never executes
theorem offline_owner_never_executes {s t : SysState} {req : Request} {mon : MonitorSignal}
    (hev : req.evidenceAvailable = true) (hoff : req.ownerOnline = false)
    (hs : Step s req mon t) :
    decideDeterministic s req mon = .deny ∧ t = s := by
  have hd : decideDeterministic s req mon = .deny := by
    simp [decideDeterministic, hev, hoff]
  refine ⟨hd, ?_⟩
  cases hs with
  | blocked => rfl
  | execCommit h => rw [hd] at h; cases h
  | execAbortRefund h _ => rw [hd] at h; cases h
  | execAbortBurn h _ => rw [hd] at h; cases h

-- Theorem 6: Out-of-scope request without human approval ticket holds cleanly
theorem out_of_scope_requires_human_approval {s t : SysState} {req : Request} {mon : MonitorSignal}
    (hev : req.evidenceAvailable = true)
    (hact : req.actorAuthorized = true)
    (hown : req.ownerOnline = true)
    (hfresh : s.usedNonces.contains req.nonce = false)
    (hoos : req.inScope = false)
    (hnoapr : req.hasApprovalTicket = false)
    (hs : Step s req mon t) :
    decideDeterministic s req mon = .requireApproval ∧ t = s := by
  have hd : decideDeterministic s req mon = .requireApproval := by
    unfold decideDeterministic
    rw [hev, hact, hown, hfresh, hoos, hnoapr]
    rfl
  refine ⟨hd, ?_⟩
  cases hs with
  | blocked => rfl
  | execCommit h => rw [hd] at h; cases h
  | execAbortRefund h _ => rw [hd] at h; cases h
  | execAbortBurn h _ => rw [hd] at h; cases h

-- Theorem 7: Replayed nonce is strictly denied with zero state mutation
theorem replayed_nonce_denied {s t : SysState} {req : Request} {mon : MonitorSignal}
    (hev : req.evidenceAvailable = true)
    (hrep : s.usedNonces.contains req.nonce = true)
    (hs : Step s req mon t) :
    decideDeterministic s req mon = .deny ∧ t = s := by
  have hd : decideDeterministic s req mon = .deny := by
    unfold decideDeterministic
    rw [hev, hrep]
    simp
  refine ⟨hd, ?_⟩
  cases hs with
  | blocked => rfl
  | execCommit h => rw [hd] at h; cases h
  | execAbortRefund h _ => rw [hd] at h; cases h
  | execAbortBurn h _ => rw [hd] at h; cases h

-- Theorem 8: Deterministic policy enforcer is strictly invariant to arbitrary/adversarial monitor signals
theorem deterministic_enforcer_monitor_invariant (st : SysState) (req : Request)
    (m1 m2 : MonitorSignal) :
    decideDeterministic st req m1 = decideDeterministic st req m2 := rfl

-- Theorem 9: Step transition relation is strictly invariant to arbitrary/adversarial monitor signals
theorem step_monitor_invariant {s t : SysState} {req : Request} {m1 m2 : MonitorSignal}
    (hs : Step s req m1 t) : Step s req m2 t := by
  cases hs with
  | blocked h => exact Step.blocked s req m2 h
  | execCommit h => exact Step.execCommit s req m2 h
  | execAbortRefund h hb => exact Step.execAbortRefund s req m2 h hb
  | execAbortBurn h hb => exact Step.execAbortBurn s req m2 h hb

-- Theorem 10: Constructive counterexample showing naive monitor-veto can falsely block a valid authorized action
theorem naive_monitor_veto_can_false_block :
    ∃ (st : SysState) (req : Request) (mon : MonitorSignal) (thresh : Nat),
      decideDeterministic st req mon = .allow ∧
      decideNaiveMonitorVeto st req mon thresh = .abstainUnknown := by
  refine ⟨initState 5,
    { nonce := 1, cost := 1, ceiling := 5, ownerOnline := true, actorAuthorized := true,
      evidenceAvailable := true, inScope := true, hasApprovalTicket := false,
      approvalValid := false, burnOnFailure := false },
    { riskScore := 90, confidence := 10, claimedAllow := false },
    60, ?_, ?_⟩
  · decide
  · decide

#print axioms budget_inv_step
#print axioms reachable_budget_conservation
#print axioms pre_exec_authorization_soundness
#print axioms unavailable_evidence_never_executes
#print axioms offline_owner_never_executes
#print axioms out_of_scope_requires_human_approval
#print axioms replayed_nonce_denied
#print axioms deterministic_enforcer_monitor_invariant
#print axioms step_monitor_invariant
#print axioms naive_monitor_veto_can_false_block

end TraceFixer.Auth01
