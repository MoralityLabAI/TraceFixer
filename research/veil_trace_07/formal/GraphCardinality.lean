import Disconnected

/-!
Finite graph cardinality from an explicit label-merging construction.
This closes the cardinality step independently of the abstract component
accounting relation in Disconnected.lean.
-/
namespace TraceFixer.VeilTrace07.GraphCardinality

open TraceFixer.VeilTrace07.Disconnected

structure Labeling {V : Type} (cs : List (Clause V))
    (label : V → V) (reps : List V) : Prop where
  nodup : reps.Nodup
  represented : ∀ v, label v ∈ reps
  realized : ∀ r, r ∈ reps → ∃ v, label v = r
  edges_equal : ∀ c, c ∈ cs → label c.left = label c.right

/-- Processing one edge merges at most two labels. The resulting labels
satisfy every selected edge and retain at least vertices minus edges labels. -/
theorem bounded_labeling {V : Type} (vertices : List V)
    (hv : vertices.Nodup) (hall : ∀ v, v ∈ vertices) (cs : List (Clause V)) :
    ∃ label reps, Labeling cs label reps ∧
      vertices.length ≤ cs.length + reps.length := by
  classical
  induction cs with
  | nil =>
    refine ⟨id, vertices, ?_, ?_⟩
    · exact ⟨hv, hall, fun r _ => ⟨r, rfl⟩, by simp⟩
    · simp
  | cons c cs ih =>
    obtain ⟨f, reps, hf, hcount⟩ := ih
    by_cases he : f c.left = f c.right
    · refine ⟨f, reps, ?_, ?_⟩
      · refine ⟨hf.nodup, hf.represented, hf.realized, ?_⟩
        intro d hd
        rcases List.mem_cons.mp hd with hd | hd
        · subst d
          exact he
        · exact hf.edges_equal d hd
      · simp only [List.length_cons]
        omega
    · let f' : V → V := fun v => if f v = f c.right then f c.left else f v
      let reps' : List V := reps.erase (f c.right)
      have hnodup : reps'.Nodup := List.Nodup.erase _ hf.nodup
      have hmem : ∀ v, f' v ∈ reps' := by
        intro v
        by_cases hh : f v = f c.right
        · simp only [f', ite_eq_left hh]
          exact (List.mem_erase_of_ne he).mpr (hf.represented c.left)
        · simp only [f', ite_eq_right hh]
          exact (List.mem_erase_of_ne hh).mpr (hf.represented v)
      have hreal : ∀ r, r ∈ reps' → ∃ v, f' v = r := by
        intro r hr
        have hd := (List.Nodup.mem_erase_iff hf.nodup).mp hr
        obtain ⟨v, hv⟩ := hf.realized r hd.2
        refine ⟨v, ?_⟩
        simp [f', hv, hd.1]
      have hedge : ∀ d, d ∈ c :: cs → f' d.left = f' d.right := by
        intro d hd
        rcases List.mem_cons.mp hd with hd | hd
        · subst d
          simp [f']
        · have hh := hf.edges_equal d hd
          simp only [f', hh]
      refine ⟨f', reps', ⟨hnodup, hmem, hreal, hedge⟩, ?_⟩
      have hlen : reps'.length = reps.length - 1 :=
        List.length_erase_of_mem (hf.represented c.right)
      simp only [List.length_cons]
      omega

theorem labels_agree_on_walk {V : Type} {cs : List (Clause V)}
    {f : V → V} {reps : List V} (hf : Labeling cs f reps)
    {x y : V} (hpath : Walk cs x y) : f x = f y := by
  induction hpath with
  | refl => rfl
  | append path edge ih =>
    obtain ⟨c, hc, he⟩ := edge
    have hh := hf.edges_equal c hc
    rcases he with ⟨hl, hr⟩ | ⟨hl, hr⟩
    · rw [hl, hr] at hh
      exact ih.trans hh
    · rw [hl, hr] at hh
      exact ih.trans hh.symm

/-- A connected finite graph has at least one fewer edge than vertices.
Repeated clauses and loops are permitted; each list entry still costs one. -/
theorem connected_clause_count {V : Type} (vertices : List V)
    (hv : vertices.Nodup) (hall : ∀ v, v ∈ vertices)
    (cs : List (Clause V)) (root : V)
    (hconnected : ∀ v, Walk cs root v) :
    vertices.length - 1 ≤ cs.length := by
  obtain ⟨f, reps, hf, hcount⟩ := bounded_labeling vertices hv hall cs
  have hsubset : reps ⊆ [f root] := by
    intro r hr
    obtain ⟨v, hvr⟩ := hf.realized r hr
    have he := labels_agree_on_walk hf (hconnected v)
    have her : r = f root := hvr.symm.trans he.symm
    simp [her]
  have hlen := List.Nodup.length_le_of_subset hf.nodup hsubset
  simp only [List.length_singleton] at hlen
  omega

/-- The contrapositive used by the VT06 structural lower-bound argument. -/
theorem fewer_clauses_disconnect {V : Type} (vertices : List V)
    (hv : vertices.Nodup) (hall : ∀ v, v ∈ vertices)
    (cs : List (Clause V)) (root : V)
    (hfewer : cs.length < vertices.length - 1) :
    ∃ v, ¬ Walk cs root v := by
  classical
  apply Classical.byContradiction
  intro hnone
  have hconnected : ∀ v, Walk cs root v := by
    intro v
    apply Classical.byContradiction
    intro hnv
    exact hnone ⟨v, hnv⟩
  have hb := connected_clause_count vertices hv hall cs root hconnected
  omega

/-- A target-containing inductive certificate for star swaps has at least
vertices minus one clauses. This theorem includes both graph and transition
arguments and does not assume a component-count bridge. -/
theorem star_certificate_lower_bound {V : Type} (vertices : List V)
    (hv : vertices.Nodup) (hall : ∀ v, v ∈ vertices)
    {cs : List (Clause V)} {root other : V} (hne : root ≠ other)
    (htarget : (⟨root, other, .eq⟩ : Clause V) ∈ cs)
    (hc : Closed (StarStep root) (HoldsAll cs)) :
    vertices.length - 1 ≤ cs.length :=
  connected_clause_count vertices hv hall cs root
    (star_inductive_requires_connected hne htarget hc)

/-- The finite-domain lower bound used by the registered star-swap task.
Closure is assumed only on q-bounded states. -/
theorem typed_star_certificate_lower_bound {V : Type} (vertices : List V)
    (hv : vertices.Nodup) (hall : ∀ v, v ∈ vertices)
    {cs : List (Clause V)} {root other : V} {q : Nat}
    (hq : 2 ≤ q) (hne : root ≠ other)
    (htarget : (⟨root, other, .eq⟩ : Clause V) ∈ cs)
    (hc : Closed (TypedStarStep q root) (HoldsAll cs)) :
    vertices.length - 1 ≤ cs.length :=
  connected_clause_count vertices hv hall cs root
    (typed_star_inductive_requires_connected hq hne htarget hc)

#print axioms bounded_labeling
#print axioms connected_clause_count
#print axioms fewer_clauses_disconnect
#print axioms star_certificate_lower_bound
#print axioms typed_star_certificate_lower_bound

end TraceFixer.VeilTrace07.GraphCardinality
