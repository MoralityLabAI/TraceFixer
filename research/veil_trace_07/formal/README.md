# VEIL-TRACE-07 formal qualification

Status: **PASS** on Lean 4.35.0. The fresh build completed all eight commands with exit code zero and audited **68 theorem declarations**, including the 14 inherited VT02 declarations. Every axiom report stays within `propext`, `Classical.choice` and `Quot.sound`. The recorded run took 61.16 seconds in the shared CPU environment.

This package uses Lean 4.35.0 and the standard library shipped with that toolchain. `check.py` rebuilds every module in a fresh temporary directory, compiles the unchanged VT02 source, and asks Lean for the axioms of every declared theorem. It saves command exit codes, elapsed times, source SHA-256 digests, complete compiler logs and the axiom inventory in `qualification.json` and `logs/`.

## Reproduction

From the TraceFixer repository root:

```bash
python research/veil_trace_07/formal/check.py --lean /path/to/lean-4.35.0/bin/lean
```

If the pinned toolchain is on `PATH`, omit `--lean`. The script rejects a different version. Build products are temporary. A successful receipt requires exit code zero for every command, an axiom report for every theorem, and only `propext`, `Classical.choice` and `Quot.sound` among those reports. The source check rejects proof admissions and explicit new axiom declarations. Timing fields describe this run and change on replay.

## Scope of the proofs

| File | Proved statement | Premises that matter |
| --- | --- | --- |
| `TraceFixerCore.lean` | Saturated-count safety, labeled forward simulation, reachable invariant, rank monotonicity and the generic block-progress bound from VT02. | Atomic ticket transitions as defined in the file. The generic block theorem assumes its stated decrease conditions. |
| `../completeness.lean` | Every inductive extension of a failed candidate contains a new clause that is false in the failing pre-state. If the extension holds initially, this clause survives initial-state filtering. | Candidate inclusion in the extension, candidate truth before the transition, a failing clause afterward, and closure of the extension. |
| `Scheduler.lean` | Reserved tickets have online owners on every reachable state. Every positive-rank state with at least one worker admits a priority-scheduler step. The scheduler's remaining cost drops by exactly one per step. | Owner-online invariant at the starting state; each nonterminal transition follows the specified priority relation. Choices among eligible tickets or online workers may vary. |
| `Disconnected.lean` | A binary assignment constant on each clause-graph component satisfies all selected equality and inequality clauses. A violating path refutes closure. Star swaps force a target-containing inductive certificate's graph to be connected. | Distinct target endpoints. The typed version assumes `q ≥ 2` and closure only on states whose values are below `q`. Both the binary cut and its swapped successor are proved to stay in this domain. |
| `GraphCardinality.lean` | A connected finite clause graph has at least `m-1` clauses. Fewer clauses leave a disconnected vertex. Combining this with typed star swaps proves the corresponding certificate lower bound. | A duplicate-free enumeration of all `m` vertices; target membership; `q ≥ 2` for the typed star-swap corollary. Duplicate edges and loops are allowed in the clause list and count toward its length. |

The qualification copy of VT02 changes the introductory comment and replaces the deprecated `dif_pos` spelling with `dite_eq_left`. The original source remains intact. Its standalone compilation is an explicit gate in the receipt.

### Exact scheduler duration

For a concrete state `s`, the rank assigns two units to a free ticket, one to a reserved ticket and zero to a completed or retired ticket. The additional recovery debt is

\[
 e(s)=\begin{cases}
 1,& R(s)>0\text{ and every worker is offline},\\
 0,&\text{otherwise}.
 \end{cases}
\]

The priority relation completes a reserved ticket when one exists. Otherwise it reserves a free ticket using an online worker; if all workers are offline, it recovers worker zero. It never retires a worker. For every total trace that follows this relation while rank is positive and stutters afterward, the first zero-rank state occurs at exactly

\[
 R(s)+e(s)\leq 2N+1.
\]

The all-free, all-online initial state has cost `2N` when `W > 0`. `scheduler_enabled` proves that the next step exists for `W > 0` whenever the invariant holds and rank remains positive. These statements concern the defined atomic scheduler. The file does not impose this scheduler on arbitrary executions.

### Graph cardinality construction

The proof begins with one label per vertex. Each processed clause either leaves the labels unchanged or merges its endpoints' labels. It preserves a duplicate-free list of realized labels and proves

\[
 m\leq |E|+\text{number of remaining labels}.
\]

Labels agree along every graph walk. Connectivity leaves at most one realized label, which yields `m-1 ≤ |E|`. The construction includes its finite-graph bridge; the theorem has no assumed component-count certificate. The older abstract `ComponentEvolution` accounting lemmas remain as standalone facts.

The typed star-swap theorem uses a disconnected component to construct a legal binary pre-state that satisfies every selected clause. Swapping a vertex from that component into the first target coordinate breaks the target in one legal transition. The argument applies to the star-swap subrelation of any larger transition relation through `closed_subrelation`.

## Unverified draft: LowerBounds.lean

`LowerBounds.lean` is an **unverified draft** kept in the tree for follow-up work. It is **not** part of the passing `check.py` audit (the MODULES list in `check.py` deliberately excludes it). Its two theorems currently do not compile (unsolved goal, depends on `sorryAx`). It is a single-coordinate-update bridge for the copy/max/min VT06 families, mirroring the star-swap pattern from `Disconnected.lean`. It is **not** claimed to be verified.

## Remaining qualification boundaries

The other seven VT06 transition families still need formal violating-path constructions to combine with the general graph-cardinality theorem. Their existing finite audits and manuscript arguments retain their earlier scope. The full eight-family minimum-size equality remains open in Lean.

There is no machine-checked correspondence between these Lean definitions and the JS interpreters, bit masks, scheduler tie-breaking implementation or parser. Finite parity checks remain separate evidence. Upstream InVeil qualification is recorded separately by the parent VT07 campaign.
