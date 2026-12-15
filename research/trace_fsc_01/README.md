# TRACE-FSC-01: finite specification coverage pilot

Research status: PASS_BOUNDED_PILOT. This is a new offline synthetic pilot, not a reproduction of VeriBench or an unbounded Lean theorem.

## Run

From this directory, run `node pilot.js`. Compare the resulting JSON to `receipt.json` (allow only the terminal newline). The same JavaScript function was executed in a V8 tool isolate before being committed. Node CLI replay and CI are pending.

## Definitions and scope

For each input x in a finite domain X, an implementation is a total function f:X→Y. Candidate specifications P are pointwise constraints on (x,y); reference obligations R are independently declared. A nonvacuous candidate admits at least one output for every x. For such a candidate, a finite counterexample (x,y) with P(x,y) and not R(x,y) can be extended to a total countermodel by choosing any admissible output at the other inputs. Exhaustive absence of these witnesses establishes coverage over X and Y. This argument does not apply to arbitrary cross-input properties.

The sorting domain contains all lists of length at most three over {0,1,2}, both for inputs and outputs. The workflow domain contains all words of length at most four over begin, review, finish, cancel. Workflow coverage quantifies over traces admitted by the candidate; no real tools, side effects, permissions, services, or credentials occur. The reference asks that each finish be preceded by an ordered begin/review pair, that no finish follow cancel, and that finish occur at most once. It is a safety-only reference, not a complete workflow contract.

An inconsistent candidate is reported separately; logical vacuity alone cannot qualify it. A positive control tests whether the canonical successful workflow is admitted. In particular, a spec forbidding all finishes covers these safety obligations but fails the utility control. Future liveness needs an explicit model of time, progress and fairness.

Status vocabulary: CERTIFIED_BOUNDED, REFUTED_BOUNDED, INCONSISTENT. Unbounded proof attempts should additionally distinguish CERTIFIED, REFUTED, UNKNOWN, and INVALID_REFERENCE after independent review. UNKNOWN is not evidence of a countermodel.

## Results

70 assertions passed in the V8 isolate. 1600 distinct input/output pairs and 341 traces comprise the exhaustive domains. There are seven sorting and seven workflow candidate specs. Two sorting specs and three workflow specs have full bounded coverage; the latter includes the block-completion negative utility control. Sorting with ordered+length+support fails to preserve multiplicities. All single-obligation omissions in the workflow have witnesses; each was checked against its candidate and failed obligation. The full sorting spec agrees with a direct sort oracle on all 40 inputs. See receipt.json for the witnesses and individual obligation results.

## Limits

Hand-authored toy contracts and bounded exhaustive checking only. No model calls, Lean proofs, external benchmark scores, performance claims, or release qualification. A consistent but incomplete reference can still give misleading coverage. Independent reference authorship, mutation families, holdout splits, and replay by a separately implemented checker remain necessary. The workflow example is deliberately abstract and cannot establish safety of a deployed agent.

Motivation: Brando Miranda's Beyond Benchmark Scores defense thread supplied by the project owner (Dec 15, 2026); VeriBench preprint locator https://purl.stanford.edu/nw314gc8770 and slides locator https://purl.stanford.edu/qs076nf2423. The new defense results have not been independently reproduced here.

See HANDOFF.md for the next research goal.
