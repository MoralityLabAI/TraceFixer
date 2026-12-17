import Lean

/-!
VEIL-TRACE-07 qualification copy of the VEIL-TRACE-02 proof port.
The finite interpreter uses a saturated completion count; the same cap is used
here. Compilation status belongs to the accompanying qualification receipt.
All effects are synthetic and atomic.
-/
namespace TraceFixer.VeilTrace02

inductive Phase (W : Nat) where
  | free
  | reserved (p : Fin W)
  | completed
  | retired
  deriving DecidableEq

structure Ticket (W : Nat) where
  phase : Phase W
  count : Nat

def Inv {W : Nat} (s : Ticket W) : Prop :=
  s.count ≤ 1 ∧ (s.phase ≠ .completed → s.count = 0)

inductive LocalStep {W : Nat} : Ticket W → Ticket W → Prop where
  | same (s : Ticket W) : LocalStep s s
  | reserve (s : Ticket W) (p : Fin W) (h : s.phase = .free) :
      LocalStep s { s with phase := .reserved p }
  | complete (s : Ticket W) (p : Fin W) (h : s.phase = .reserved p) :
      LocalStep s { phase := .completed, count := min 2 (s.count + 1) }
  | retire (s : Ticket W) (p : Fin W) (h : s.phase = .reserved p) :
      LocalStep s { s with phase := .retired }

theorem local_preserves {W : Nat} {s t : Ticket W}
    (h : LocalStep s t) (hi : Inv s) : Inv t := by
  cases h with
  | same => exact hi
  | reserve p hp =>
    exact ⟨hi.1, fun _ => hi.2 (by simp [hp])⟩
  | complete p hp =>
    have hz : s.count = 0 := hi.2 (by simp [hp])
    simp [Inv, hz]
  | retire p hp =>
    exact ⟨hi.1, fun _ => hi.2 (by simp [hp])⟩

def weight {W : Nat} (s : Ticket W) : Nat :=
  match s.phase with
  | .free => 2
  | .reserved _ => 1
  | .completed => 0
  | .retired => 0

theorem local_weight {W : Nat} {s t : Ticket W}
    (h : LocalStep s t) : weight t ≤ weight s := by
  cases h <;> simp_all [weight]

theorem local_terminal {W : Nat} {s t : Ticket W}
    (h : LocalStep s t)
    (ht : s.phase = .completed ∨ s.phase = .retired) : t = s := by
  cases h <;> simp_all

abbrev Tickets (W N : Nat) := Fin N → Ticket W

inductive Action (W N : Nat) where
  | proposal
  | reserve (p : Fin W) (i : Fin N)
  | complete (p : Fin W) (i : Fin N)
  | retire (p : Fin W)
  | recover (p : Fin W)

def coreEnabled {W N : Nat} (s : Tickets W N) (a : Action W N) : Prop :=
  match a with
  | .proposal => True
  | .reserve p i =>
      (s i).phase = .free ∧ ∀ j, (s j).phase ≠ .reserved p
  | .complete p i => (s i).phase = .reserved p
  | .retire _ => True
  | .recover _ => True

def coreNext {W N : Nat} (s : Tickets W N) (a : Action W N) : Tickets W N :=
  fun j =>
    match a with
    | .proposal => s j
    | .reserve p i =>
        if j = i then { s j with phase := .reserved p } else s j
    | .complete _ i =>
        if j = i then ⟨.completed, min 2 ((s j).count + 1)⟩ else s j
    | .retire p =>
        if (s j).phase = .reserved p then { s j with phase := .retired } else s j
    | .recover _ => s j

theorem core_local {W N : Nat} {s : Tickets W N} {a : Action W N}
    (h : coreEnabled s a) (j : Fin N) : LocalStep (s j) (coreNext s a j) := by
  cases a with
  | proposal => exact .same _
  | recover p => exact .same _
  | reserve p i =>
    change (s i).phase = .free ∧ (∀ k, (s k).phase ≠ .reserved p) at h
    by_cases hj : j = i
    · subst j
      simpa [coreNext] using LocalStep.reserve (s i) p h.1
    · simpa [coreNext, hj] using LocalStep.same (s j)
  | complete p i =>
    change (s i).phase = .reserved p at h
    by_cases hj : j = i
    · subst j
      simpa [coreNext] using LocalStep.complete (s i) p h
    · simpa [coreNext, hj] using LocalStep.same (s j)
  | retire p =>
    by_cases hp : (s j).phase = .reserved p
    · simpa [coreNext, hp] using LocalStep.retire (s j) p hp
    · simpa [coreNext, hp] using LocalStep.same (s j)

structure Concrete (W N : Nat) where
  tickets : Tickets W N
  up : Fin W → Bool
  noise : Bool

def onlineGuard {W N : Nat} (s : Concrete W N) (a : Action W N) : Prop :=
  match a with
  | .proposal => True
  | .reserve p _ => s.up p = true
  | .complete p _ => s.up p = true
  | .retire p => s.up p = true
  | .recover p => s.up p = false

def concreteNext {W N : Nat} (s : Concrete W N) (a : Action W N) : Concrete W N :=
  { tickets := coreNext s.tickets a
    up := fun q =>
      match a with
      | .retire p => if q = p then false else s.up q
      | .recover p => if q = p then true else s.up q
      | _ => s.up q
    noise := match a with
      | .proposal => !s.noise
      | _ => s.noise }

def ConcreteStep {W N : Nat} (s : Concrete W N) (a : Action W N)
    (t : Concrete W N) : Prop :=
  (coreEnabled s.tickets a ∧ onlineGuard s a) ∧ t = concreteNext s a

def AbstractStep {W N : Nat} (s : Tickets W N) (a : Action W N)
    (t : Tickets W N) : Prop :=
  coreEnabled s a ∧ t = coreNext s a

theorem forward {W N : Nat} {s t : Concrete W N} {a : Action W N}
    (h : ConcreteStep s a t) : AbstractStep s.tickets a t.tickets := by
  refine ⟨h.1.1, ?_⟩
  rw [h.2]
  rfl

theorem abstract_preserves {W N : Nat} {s t : Tickets W N} {a : Action W N}
    (h : AbstractStep s a t) (hi : ∀ i, Inv (s i)) : ∀ i, Inv (t i) := by
  intro i
  rw [h.2]
  exact local_preserves (core_local h.1 i) (hi i)

def start (W N : Nat) : Concrete W N :=
  ⟨fun _ => ⟨.free, 0⟩, fun _ => true, false⟩

theorem start_inv (W N : Nat) : ∀ i, Inv ((start W N).tickets i) := by
  intro i
  simp [start, Inv]

inductive Reach {W N : Nat} : Concrete W N → Prop where
  | initial : Reach (start W N)
  | advance {s t : Concrete W N} (r : Reach s) (a : Action W N)
      (h : ConcreteStep s a t) : Reach t

theorem reachable_inv {W N : Nat} {s : Concrete W N}
    (h : Reach s) : ∀ i, Inv (s.tickets i) := by
  induction h with
  | initial => exact start_inv W N
  | advance r a h ih => exact abstract_preserves (forward h) ih

theorem proposal_stutters {W N : Nat} (s : Concrete W N) :
    (concreteNext s .proposal).tickets = s.tickets := rfl

def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => prefixSum f k + f k

theorem prefix_mono {f g : Nat → Nat} (h : ∀ i, f i ≤ g i) (k : Nat) :
    prefixSum f k ≤ prefixSum g k := by
  induction k with
  | zero => exact Nat.le_refl _
  | succ k ih => exact Nat.add_le_add ih (h k)

theorem prefix_bound {f : Nat → Nat} (h : ∀ i, f i ≤ 2) (k : Nat) :
    prefixSum f k ≤ 2 * k := by
  induction k with
  | zero => simp [prefixSum]
  | succ k ih =>
    simp only [prefixSum]
    have hk := h k
    omega

def rank {W N : Nat} (s : Tickets W N) : Nat :=
  prefixSum (fun i => if h : i < N then weight (s ⟨i, h⟩) else 0) N

theorem rank_mono {W N : Nat} {s t : Tickets W N} {a : Action W N}
    (h : AbstractStep s a t) : rank t ≤ rank s := by
  unfold rank
  apply prefix_mono
  intro i
  by_cases hi : i < N
  · have hh := local_weight (core_local h.1 (⟨i, hi⟩ : Fin N))
    rw [h.2]
    simpa [hi] using hh
  · simp [hi]

theorem rank_bound {W N : Nat} (s : Tickets W N) : rank s ≤ 2 * N := by
  unfold rank
  apply prefix_bound
  intro i
  by_cases hi : i < N
  · simp only [dite_eq_left hi]
    unfold weight
    split <;> decide
  · simp [hi]

-- r samples a run once per B transitions. The premises are scheduler
-- assumptions: monotonicity and strict decrease on positive blocks.
theorem bounded_blocks (r : Nat → Nat) (N : Nat)
    (h0 : r 0 ≤ 2 * N)
    (hm : ∀ k, r (k+1) ≤ r k)
    (hd : ∀ k, 0 < r k → r (k+1) < r k) :
    r (2 * N) = 0 := by
  have aux : ∀ k, r k = 0 ∨ r k + k ≤ r 0 := by
    intro k
    induction k with
    | zero => exact Or.inr (by simp)
    | succ k ih =>
      have hmk := hm k
      by_cases hz : r k = 0
      · exact Or.inl (by omega)
      · have hp : r k + k ≤ r 0 := by
          rcases ih with h | h
          · exact False.elim (hz h)
          · exact h
        have hdk := hd k (by omega)
        exact Or.inr (by omega)
  rcases aux (2 * N) with h | h
  · exact h
  · omega

#print axioms reachable_inv
#print axioms forward
#print axioms rank_mono
#print axioms bounded_blocks

end TraceFixer.VeilTrace02
