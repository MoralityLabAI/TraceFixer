import TraceFixerCore

/-!
Owner availability and exact progress for the stipulated atomic scheduler.
Tie choices may vary. Reservation is allowed only when no reservation exists;
recovery of worker zero is allowed only when all workers are offline.
There is no theorem here about an asynchronous implementation or the JS parser.
-/
namespace TraceFixer.VeilTrace07.Scheduler

open TraceFixer.VeilTrace02

def OwnerOnline {W N : Nat} (s : Concrete W N) : Prop :=
  ∀ i p, (s.tickets i).phase = .reserved p → s.up p = true

theorem owner_online_next {W N : Nat} {s : Concrete W N} {a : Action W N}
    (hi : OwnerOnline s) (ha : onlineGuard s a) :
    OwnerOnline (concreteNext s a) := by
  intro i p hr
  cases a with
  | proposal => exact hi i p hr
  | reserve q j =>
    by_cases hij : i = j
    · subst i
      have hqp : q = p := by simpa [concreteNext, coreNext] using hr
      simpa [concreteNext, onlineGuard, ← hqp] using ha
    · have hold : (s.tickets i).phase = .reserved p := by
        simpa [concreteNext, coreNext, hij] using hr
      simpa [concreteNext] using hi i p hold
  | complete q j =>
    by_cases hij : i = j
    · subst i
      simp [concreteNext, coreNext] at hr
    · have hold : (s.tickets i).phase = .reserved p := by
        simpa [concreteNext, coreNext, hij] using hr
      simpa [concreteNext] using hi i p hold
  | retire q =>
    by_cases hq : (s.tickets i).phase = .reserved q
    · simp [concreteNext, coreNext, hq] at hr
    · have hold : (s.tickets i).phase = .reserved p := by
        simpa [concreteNext, coreNext, hq] using hr
      have hpq : p ≠ q := by
        intro hpq
        subst p
        exact hq hold
      simpa [concreteNext, hpq] using hi i p hold
  | recover q =>
    have hold : (s.tickets i).phase = .reserved p := hr
    by_cases hpq : p = q
    · simp [concreteNext, hpq]
    · simpa [concreteNext, hpq] using hi i p hold

theorem owner_online_preserved {W N : Nat} {s t : Concrete W N}
    {a : Action W N} (hi : OwnerOnline s) (h : ConcreteStep s a t) :
    OwnerOnline t := by
  rw [h.2]
  exact owner_online_next hi h.1.2

theorem start_owner_online (W N : Nat) : OwnerOnline (start W N) := by
  intro i p hr
  rfl

theorem reachable_owner_online {W N : Nat} {s : Concrete W N}
    (h : Reach s) : OwnerOnline s := by
  induction h with
  | initial => exact start_owner_online W N
  | advance r a h ih => exact owner_online_preserved ih h

theorem prefix_congr {f g : Nat → Nat} :
    ∀ k, (∀ i, i < k → f i = g i) → prefixSum f k = prefixSum g k := by
  intro k
  induction k with
  | zero => intro h; rfl
  | succ k ih =>
    intro h
    have hp := ih (fun i hi => h i (by omega))
    have hk := h k (by omega)
    simp only [prefixSum]
    omega

theorem prefix_zero (k : Nat) : prefixSum (fun _ => 0) k = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [prefixSum, ih]

theorem prefix_two (k : Nat) : prefixSum (fun _ => 2) k = 2 * k := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [prefixSum]; omega

theorem prefix_one_drop {f g : Nat → Nat} {i : Nat}
    (hi : f i + 1 = g i) (hne : ∀ j, j ≠ i → f j = g j) :
    ∀ k, i < k → prefixSum f k + 1 = prefixSum g k := by
  intro k
  induction k with
  | zero => intro hik; omega
  | succ k ih =>
    intro hik
    by_cases hik' : i < k
    · have hp := ih hik'
      have hk := hne k (by omega)
      simp only [prefixSum]
      omega
    · have he : i = k := by omega
      subst i
      have hp : prefixSum f k = prefixSum g k :=
        prefix_congr k (fun j hj => hne j (by omega))
      simp only [prefixSum]
      omega

def replaceTicket {W N : Nat} (s : Tickets W N) (i : Fin N)
    (x : Ticket W) : Tickets W N :=
  fun j => if j = i then x else s j

theorem rank_replace_one {W N : Nat} (s : Tickets W N) (i : Fin N)
    (x : Ticket W) (h : weight x + 1 = weight (s i)) :
    rank (replaceTicket s i x) + 1 = rank s := by
  unfold rank
  apply prefix_one_drop (i := i.val)
  · simpa [replaceTicket, i.isLt] using h
  · intro j hji
    by_cases hj : j < N
    · have hidx : (⟨j, hj⟩ : Fin N) ≠ i := by
        intro he
        exact hji (congrArg Fin.val he)
      simp [hj, replaceTicket, hidx]
    · simp [hj]
  · exact i.isLt

theorem reserve_rank_exact {W N : Nat} {s : Tickets W N} {p : Fin W}
    {i : Fin N} (hfree : (s i).phase = .free) :
    rank (coreNext s (.reserve p i)) + 1 = rank s := by
  have heq : coreNext s (.reserve p i) =
      replaceTicket s i { s i with phase := .reserved p } := by
    funext j
    by_cases hj : j = i <;> simp [coreNext, replaceTicket, hj]
  rw [heq]
  apply rank_replace_one
  simp [weight, hfree]

theorem complete_rank_exact {W N : Nat} {s : Tickets W N} {p : Fin W}
    {i : Fin N} (hreserved : (s i).phase = .reserved p) :
    rank (coreNext s (.complete p i)) + 1 = rank s := by
  have heq : coreNext s (.complete p i) =
      replaceTicket s i ⟨.completed, min 2 ((s i).count + 1)⟩ := by
    funext j
    by_cases hj : j = i <;> simp [coreNext, replaceTicket, hj]
  rw [heq]
  apply rank_replace_one
  simp [weight, hreserved]

theorem positive_rank_has_active {W N : Nat} {s : Tickets W N}
    (hpos : 0 < rank s) : ∃ i, 0 < weight (s i) := by
  classical
  apply Classical.byContradiction
  intro hnone
  have hz : ∀ i, weight (s i) = 0 := by
    intro i
    apply Classical.byContradiction
    intro hne
    exact hnone ⟨i, by omega⟩
  have hr : rank s = 0 := by
    unfold rank
    calc
      _ = prefixSum (fun _ => 0) N := by
        apply prefix_congr
        intro i hi
        simp [hi, hz]
      _ = 0 := prefix_zero N
  omega

def Offline {W N : Nat} (s : Concrete W N) : Prop :=
  ∀ p, s.up p = false

noncomputable def recoveryDebt {W N : Nat} (s : Concrete W N) : Nat := by
  classical
  exact if rank s.tickets = 0 then 0 else if Offline s then 1 else 0

noncomputable def remainingCost {W N : Nat} (s : Concrete W N) : Nat :=
  rank s.tickets + recoveryDebt s

theorem debt_le_one {W N : Nat} (s : Concrete W N) : recoveryDebt s ≤ 1 := by
  classical
  unfold recoveryDebt
  split
  · decide
  · split <;> decide

theorem cost_zero_iff {W N : Nat} (s : Concrete W N) :
    remainingCost s = 0 ↔ rank s.tickets = 0 := by
  constructor
  · intro h
    unfold remainingCost at h
    omega
  · intro h
    simp [remainingCost, recoveryDebt, h]

theorem cost_of_online {W N : Nat} {s : Concrete W N} {p : Fin W}
    (hon : s.up p = true) : remainingCost s = rank s.tickets := by
  have hno : ¬ Offline s := by
    intro h
    have hp := h p
    simp [hon] at hp
  simp [remainingCost, recoveryDebt, hno]

theorem cost_bound {W N : Nat} (s : Concrete W N) :
    remainingCost s ≤ 2 * N + 1 := by
  have hr := rank_bound s.tickets
  have hd := debt_le_one s
  unfold remainingCost
  omega

/-- The scheduler's priority relation. The first two constructors decrease
rank by one. The last constructor can occur only before an online worker exists. -/
inductive SchedulerStep {W N : Nat} (s : Concrete W N) : Concrete W N → Prop where
  | finish (p : Fin W) (i : Fin N)
      (hreserved : (s.tickets i).phase = .reserved p) :
      SchedulerStep s (concreteNext s (.complete p i))
  | assign (p : Fin W) (i : Fin N)
      (hnone : ∀ j q, (s.tickets j).phase ≠ .reserved q)
      (hfree : (s.tickets i).phase = .free) (hon : s.up p = true) :
      SchedulerStep s (concreteNext s (.reserve p i))
  | wake (hW : 0 < W) (hpos : 0 < rank s.tickets) (hoff : Offline s) :
      SchedulerStep s (concreteNext s (.recover ⟨0, hW⟩))

theorem scheduler_is_concrete {W N : Nat} {s t : Concrete W N}
    (hi : OwnerOnline s) (h : SchedulerStep s t) :
    ∃ a, ConcreteStep s a t := by
  cases h with
  | finish p i hr =>
    exact ⟨.complete p i, ⟨⟨hr, hi i p hr⟩, rfl⟩⟩
  | assign p i hn hf hon =>
    exact ⟨.reserve p i, ⟨⟨⟨hf, fun j => hn j p⟩, hon⟩, rfl⟩⟩
  | wake hW hp hoff =>
    exact ⟨.recover ⟨0, hW⟩, ⟨⟨True.intro, hoff _⟩, rfl⟩⟩

theorem scheduler_owner_online {W N : Nat} {s t : Concrete W N}
    (hi : OwnerOnline s) (h : SchedulerStep s t) : OwnerOnline t := by
  obtain ⟨a, ha⟩ := scheduler_is_concrete hi h
  exact owner_online_preserved hi ha

theorem scheduler_enabled {W N : Nat} {s : Concrete W N}
    (hW : 0 < W) (_hi : OwnerOnline s) (hpos : 0 < rank s.tickets) :
    ∃ t, SchedulerStep s t := by
  classical
  by_cases hres : ∃ i p, (s.tickets i).phase = .reserved p
  · obtain ⟨i, p, hp⟩ := hres
    exact ⟨_, .finish p i hp⟩
  · have hn : ∀ i p, (s.tickets i).phase ≠ .reserved p := by
      intro i p hp
      exact hres ⟨i, p, hp⟩
    by_cases hon : ∃ p, s.up p = true
    · obtain ⟨p, hp⟩ := hon
      obtain ⟨i, hiw⟩ := positive_rank_has_active hpos
      have hf : (s.tickets i).phase = .free := by
        cases hh : (s.tickets i).phase with
        | free => rfl
        | reserved q => exact False.elim (hn i q hh)
        | completed => simp [weight, hh] at hiw
        | retired => simp [weight, hh] at hiw
      exact ⟨_, .assign p i hn hf hp⟩
    · have hoff : Offline s := by
        intro p
        cases hp : s.up p with
        | false => rfl
        | true => exact False.elim (hon ⟨p, hp⟩)
      exact ⟨_, .wake hW hpos hoff⟩

theorem scheduler_cost_exact {W N : Nat} {s t : Concrete W N}
    (hi : OwnerOnline s) (h : SchedulerStep s t) :
    remainingCost t + 1 = remainingCost s := by
  cases h with
  | finish p i hr =>
    have hon := hi i p hr
    have hout : (concreteNext s (.complete p i)).up p = true := hon
    rw [cost_of_online hon, cost_of_online hout]
    exact complete_rank_exact hr
  | assign p i hn hf hon =>
    have hout : (concreteNext s (.reserve p i)).up p = true := hon
    rw [cost_of_online hon, cost_of_online hout]
    exact reserve_rank_exact hf
  | wake hW hp hoff =>
    have hout : (concreteNext s (.recover ⟨0, hW⟩)).up ⟨0, hW⟩ = true := by
      simp [concreteNext]
    rw [cost_of_online hout]
    have hn : rank s.tickets ≠ 0 := by omega
    simp [remainingCost, recoveryDebt, hn, hoff, concreteNext]
    rfl

/-- A total run stutters only after its ticket rank reaches zero. -/
def Follows {W N : Nat} (run : Nat → Concrete W N) : Prop :=
  ∀ k, (rank (run k).tickets = 0 ∧ run (k + 1) = run k) ∨
    SchedulerStep (run k) (run (k + 1))

theorem follows_owner_online {W N : Nat} {run : Nat → Concrete W N}
    (hi : OwnerOnline (run 0)) (hf : Follows run) :
    ∀ k, OwnerOnline (run k) := by
  intro k
  induction k with
  | zero => exact hi
  | succ k ih =>
    rcases hf k with h | h
    · rw [h.2]
      exact ih
    · exact scheduler_owner_online ih h

theorem follows_cost_recurrence {W N : Nat} {run : Nat → Concrete W N}
    (hi : OwnerOnline (run 0)) (hf : Follows run) (k : Nat) :
    remainingCost (run (k + 1)) = remainingCost (run k) - 1 := by
  rcases hf k with h | h
  · have hz := (cost_zero_iff (run k)).mpr h.1
    rw [h.2, hz]
  · have hcost := scheduler_cost_exact (follows_owner_online hi hf k) h
    omega

theorem follows_cost_exact {W N : Nat} {run : Nat → Concrete W N}
    (hi : OwnerOnline (run 0)) (hf : Follows run) (k : Nat) :
    remainingCost (run k) = remainingCost (run 0) - k := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [follows_cost_recurrence hi hf k, ih]
    omega

theorem exact_first_terminal_time {W N : Nat} {run : Nat → Concrete W N}
    (hi : OwnerOnline (run 0)) (hf : Follows run) :
    rank (run (remainingCost (run 0))).tickets = 0 ∧
      ∀ k, k < remainingCost (run 0) → 0 < rank (run k).tickets := by
  constructor
  · apply (cost_zero_iff _).mp
    rw [follows_cost_exact hi hf]
    omega
  · intro k hk
    have he := follows_cost_exact hi hf k
    have hne : remainingCost (run k) ≠ 0 := by omega
    have hrne : rank (run k).tickets ≠ 0 := by
      intro hz
      exact hne ((cost_zero_iff _).mpr hz)
    omega

theorem uniform_terminal_bound {W N : Nat} {run : Nat → Concrete W N}
    (hi : OwnerOnline (run 0)) (hf : Follows run) :
    rank (run (2 * N + 1)).tickets = 0 := by
  apply (cost_zero_iff _).mp
  rw [follows_cost_exact hi hf]
  have hb := cost_bound (run 0)
  omega

theorem start_rank (W N : Nat) : rank (start W N).tickets = 2 * N := by
  unfold rank
  calc
    _ = prefixSum (fun _ => 2) N := by
      apply prefix_congr
      intro i hi
      simp [hi, start, weight]
    _ = 2 * N := prefix_two N

theorem start_cost {W N : Nat} (hW : 0 < W) :
    remainingCost (start W N) = 2 * N := by
  have hon : (start W N).up ⟨0, hW⟩ = true := rfl
  rw [cost_of_online hon]
  exact start_rank W N

#print axioms reachable_owner_online
#print axioms scheduler_enabled
#print axioms scheduler_cost_exact
#print axioms exact_first_terminal_time
#print axioms uniform_terminal_bound
#print axioms start_cost

end TraceFixer.VeilTrace07.Scheduler
