# TRACE-FSC-02: independent replay audit

The original finite pilot reproduces exactly in Node v24.24.0. A Python 3.12.16
checker independently computes every candidate status and admissible count,
including the seven counterexample witnesses. All 14 candidate rows agree.

Source pilot:
[TRACE-FSC-01 at 05152604a1918e70ba07a0259563e655fc6c2968](https://github.com/MoralityLabAI/TraceFixer/tree/05152604a1918e70ba07a0259563e655fc6c2968/research/trace_fsc_01).
The original source and receipt remain unchanged.

## Evidence

| Check | Result |
| --- | --- |
| Original Node assertions | 70 passed |
| Node stdout against original receipt | Byte-identical |
| Independent Python assertions | 253 passed |
| Complete candidate rows compared | 14 of 14 identical |
| Reported witnesses independently checked | 7 of 7 valid |
| Explicit total sorting countermodels | 4, with 40 assignments checked apiece |
| Consequential receipt mutations rejected | 7 of 7 |
| Sorting inputs and outputs | 40 each; 1,600 pairs |
| Workflow words | 341 |

The machine-readable evidence is in [receipts/pilot_replay.json](receipts/pilot_replay.json).
It records exact toolchain versions and SHA-256 hashes of both original files
and the Python checker. Each sorting countermodel includes its complete table
of 40 input/output assignments. Timestamps and local paths are excluded so that
the receipt reproduces byte-for-byte under the recorded toolchain.

## Reproduce

Run from the repository root:

```bash
python3 research/trace_fsc_02/independent_replay.py --verify research/trace_fsc_02/receipts/pilot_replay.json
```

To generate a receipt for a different Python or Node version:

```bash
python3 research/trace_fsc_02/independent_replay.py --output /tmp/pilot_replay.json
```

The verifier checks the entire recorded artifact, including source hashes and
toolchain versions. A toolchain change therefore changes the receipt even when
all semantic results agree. Both commands run the independent checks; the second
preserves the existing research receipt. The script uses the Python standard
library and invokes the local Node executable without network access.

## Independent computation

The Python checker constructs words with Cartesian products. It checks ordering
through canonical sorting, and multiplicities through `collections.Counter`.
Set equality supplies the deliberately weaker support-preservation clause.

A single pass over each workflow word tracks whether a begin has occurred,
whether a later review has occurred, whether cancellation has occurred, and
how many completions have occurred. Historical violations stay recorded as the
pass continues. This preserves the pilot's treatment of an intervening second
begin and of cancellation after completion.

Each Python candidate row is compared with the corresponding Node row as a
complete structured value. This includes per-obligation statuses, witness data,
consistency flags, utility flags and counts. Independent expected outcomes never
use values returned by Node.

## Results by candidate

| Family | Candidate | Admitted pairs or words | Coverage status | Bounded qualification |
| --- | --- | ---: | --- | --- |
| Sorting | `ordered` | 800 | Refuted | Fails |
| Sorting | `ordered_length` | 334 | Refuted | Fails |
| Sorting | `ordered_length_support` | 58 | Refuted | Fails |
| Sorting | `full` | 40 | Certified within domain | Passes |
| Sorting | `redundant` | 40 | Certified within domain | Passes |
| Sorting | `bag_only` | 112 | Refuted | Fails |
| Sorting | `impossible` | 0 | Inconsistent | Fails |
| Workflow | `full` | 129 | Certified within domain | Passes |
| Workflow | `omit_review` | 211 | Refuted | Fails |
| Workflow | `omit_cancel` | 132 | Refuted | Fails |
| Workflow | `omit_once` | 130 | Refuted | Fails |
| Workflow | `stronger` | 38 | Certified within domain | Passes |
| Workflow | `block_completion` | 121 | Certified within domain | Fails |
| Workflow | `impossible` | 0 | Inconsistent | Fails |

Qualification here requires full coverage of the stated references and a
realizable candidate. Workflows must also admit the designated word
`begin, review, finish`. Four candidates pass this bounded gate.

## Total-function interpretation

Let `A(x)` contain the outputs admitted by a pointwise candidate at input `x`.
For the declared finite sets `X` and `Y`, the number of total functions satisfying
the candidate is

\[
\prod_{x\in X}|A(x)|.
\]

The product is positive precisely when every input has an admitted output.
All six satisfiable sorting candidates admit the direct sorting function as a
base implementation. For each reported witness `(x0, y0)`, replacing its output
at `x0` by `y0` constructs a total function that still satisfies the candidate at
every input and violates the indicated reference clause. The receipt preserves
these four complete constructions.

The full and redundant sorting candidates each admit exactly one total function.
The ordered-plus-length-plus-support candidate admits 262,144. Its witness
`[0, 0, 1] -> [0, 1, 1]` preserves ordering, length and the set of present values;
the count of each value changes.

The product argument relies on independent output choices across inputs. A
candidate with cross-input constraints needs a proof that accounts for those
constraints. Inconsistent candidates receive their own status because an empty
implementation class would otherwise entail every reference vacuously.

## What the workflow reference establishes

The contract requires a begin followed by a review before each finish,
prohibits a finish after cancellation, and permits at most one finish. It admits
the empty word. It also admits `begin, begin, review, finish` and
`begin, review, finish, cancel`; the checker explicitly preserves these choices.

These requirements describe safety over finite words. The pilot supplies no
transition relation, scheduler or time model. The completion control establishes
that one successful word is allowed. Progress on every execution remains open.
The stronger candidate forbids cancellation entirely and still admits the
successful word, which shows how much behavior this particular control leaves
unexamined.

## Remaining limits

The Python implementation gives an independent replay of the supplied semantics.
The reference requirements still need external validation for any intended
application. This audit cannot establish that those requirements capture a
deployed workflow or an informal mathematical claim.

The exhaustive results concern lists over `{0, 1, 2}` of length at most three and
workflow words of length at most four. A concrete counterexample remains useful
in any larger universe containing that witness once global candidate
realizability is established there. Positive finite coverage has the recorded
bounds. Kernel-checked implication proofs belong to the separate Lean work.
