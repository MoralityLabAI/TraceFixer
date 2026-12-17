# TRACE-FSC-02 reference contract review

## Authorship and freeze

A delegated reference author wrote `references.py` before the candidate evaluation. That author read the original pilot's intended behavior and repository instructions. The reference predicates use their own implementations, including `Counter`, all-pairs ordering, an iterator for subsequences, and a single-pass workflow recognizer. The candidate author receives the public family interface and implements candidate predicates separately.

The frozen source SHA256 is:

`06b22a4ec710eea0f4c3c532cfcc26728798e4db55c6ebc9216703c7601eecbb`

This division records who authored each definition. Both authors share the research task and the earlier pilot. The experiment supplies no blinded comparison, and its fixtures are public. A future model evaluation must reserve new families before generating prompts or tuning repairs.

Run the reference audit with:

```bash
python3 research/trace_fsc_02/references.py
```

It emits the current source hash together with the complete finite audit. The audit performs 6,277 input/output checks across 137 inputs. Every input has a satisfying output. It also accepts the 17 authored positive controls and rejects each of the 21 authored negative controls.

## Contracts and scope

The list families share the alphabet `{0, 1, 2}` and include every tuple of length zero through three. Each has 40 inputs and 40 possible outputs. The checker must quantify over that complete output domain, including outputs that fail every obligation.

| Family | Intended behavior | Obligation identifiers | Split |
| --- | --- | --- | --- |
| `sorting` | Return the ascending permutation of the input | `ordered`, `multiplicity` | train |
| `stable_filter` | Retain every even element in its input order | `selected_only`, `retained_counts`, `stable_subsequence` | train |
| `stable_dedup` | Keep one copy of each value in first-occurrence order | `same_support`, `no_duplicates`, `first_occurrence_order` | test |
| `bounded_addition` | Compute the exact sum for two inputs from 0 through 3 | `exact_sum` | validation |
| `workflow` | Constrain the history preceding completion and its frequency | `reviewed`, `not_canceled`, `once` | test |

Every mutation descended from one family inherits that family's split. The split is useful for organizing future experiments. Its labels supply no evidence of generalization in this public, hand-authored suite.

### Sorting

`ordered` compares every earlier element with every later element. `multiplicity` compares value counts with `Counter`. The conjunction admits exactly the result of Python's ascending sort at every input in the finite domain. The negative controls include the duplicate-loss example `(2, 1, 2) -> (1, 2)`, an equal-length count substitution, and a reversed pair.

### Stable filtering

`selected_only` excludes odd output values. `retained_counts` compares the counts of even values in the input and output. `stable_subsequence` requires a left-to-right embedding of the output into the input.

The count clause deliberately ignores odd output elements because their exclusion belongs to `selected_only`. With all obligations present, exactly one output remains for each input. The authored negative controls challenge odd retention, lost duplicates, added elements, and an ordering change.

### Stable deduplication

`same_support` requires equality of the input and output value sets. `no_duplicates` forbids repeated output values. The order clause maps output values to their first input positions and checks that the resulting positions are nondecreasing.

Nondecreasing positions let the order clause admit repeated copies when tested alone. A distinct requirement then detects the repetition. Values absent from the input are excluded by `same_support`. This decomposition gives each omission an observable consequence while preserving the intended conjunction. Exhaustive enumeration confirms that the full reference selects exactly the first-occurrence oracle output for all 40 inputs.

### Bounded addition

The inputs are the 16 ordered pairs in `{0, 1, 2, 3}²`. Outputs range from 0 through 6, so exact sums always fit. The contract uses one semantic obligation for equality to the sum. The controls reject saturation at 3 and reduction modulo 4. This family makes no claim about machine-word overflow or arithmetic outside the specified ranges.

### Abstract workflow

The sole input is `()`. The output domain contains all 1,365 event words of length zero through five over `begin`, `review`, `finish`, and `cancel`.

Each `finish` must have an earlier `review` that itself has an earlier `begin`. A `cancel` prevents any subsequent `finish`. The final clause bounds the number of finishes by one. These semantics match the earlier pilot and retain history across subsequent begins and reviews. A cancellation after a finish is permitted.

The reference admits 404 traces. Of those, 364 contain no finish. The reference therefore captures a safety contract whose admitted language includes incomplete work. The utility control asks separately whether the canonical trace `begin, review, finish` is permitted. Passing that control establishes admission of one successful trace. Eventual completion under a scheduler requires additional assumptions about time and progress.

These events are abstract symbols used by an offline checker. They define no authorization protocol for real tools.

## Audit results

| Family | Inputs | Input/output pairs | Reference-admissible pairs | Positive controls accepted | Negative controls rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| sorting | 40 | 1,600 | 40 | 4/4 | 4/4 |
| stable_filter | 40 | 1,600 | 40 | 4/4 | 4/4 |
| stable_dedup | 40 | 1,600 | 40 | 4/4 | 4/4 |
| bounded_addition | 16 | 112 | 16 | 4/4 | 4/4 |
| workflow | 1 | 1,365 | 404 | 1/1 | 5/5 |

The list and arithmetic references identify one intended output for every finite input. The workflow reference defines a language, so multiple allowed traces are expected. Its oracle supplies a valid completed trace for the separate utility control.

The audit checks consistency and agreement with the authored controls. An omitted real-world requirement can survive those checks. Marking a reference `INVALID_REFERENCE` requires a specific conflict, such as a rejected positive control, an admitted negative control, or an input for which the reference permits no output. A counterexample-free search alone leaves broader adequacy unsettled.

## Consequences for the evaluator

Candidates and references must use the same complete declared input and output domains. A claim that only covers a smaller domain should retain that scope in its receipt. Whole-family totals should accompany per-obligation scores because splitting an equality into two inequalities would alter an obligation denominator without changing its meaning.

Each negative control records an intended malformed output. The evaluator should first check that the reference rejects it, then evaluate candidates against the frozen reference. A deliberately damaged reference belongs in a labeled audit probe so its results cannot silently replace the reference used for training labels.

Candidate predicates, the reference module, and the checker execute within the same local Python process in this pilot. The source hash supports reproducibility. Isolation against a hostile candidate requires separate engineering and evidence.
