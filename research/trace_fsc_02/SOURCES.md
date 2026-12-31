# Source and provenance record

## Starting repository

The pilot was read from MoralityLabAI/TraceFixer at
`05152604a1918e70ba07a0259563e655fc6c2968`:

https://github.com/MoralityLabAI/TraceFixer/tree/05152604a1918e70ba07a0259563e655fc6c2968/research/trace_fsc_01

Its repository instructions require offline synthetic defensive experiments,
explicit scope, and preservation of negative results. All experiments in this
bundle evaluate local mathematical objects. Git and official toolchain downloads
serve development and publication.

## VeriBench

Brando Miranda's December 15, 2026 defense thread was supplied by the user.
It motivates checking whether candidate claims imply independently authored
requirements. The numerical defense results are source claims. This experiment
uses newly authored finite fixtures and reports its own results.

Primary author page, retrieved through web search on December 16, 2026:

https://cs.stanford.edu/people/brando9/papers/veribench/

The page identifies the preprint as dated November 24, 2026, DOI
`10.25740/nw314gc8770`. Its abstract distinguishes end-to-end formalization from
proof completion and describes a semantic equivalence estimate in the earlier
evaluation. Direct opening of the page and Stanford PURL failed in the retrieval
tool during this session. The search result supplied the abstract.

Preprint locator: https://purl.stanford.edu/nw314gc8770

Slides locator supplied by user: https://purl.stanford.edu/qs076nf2423

Video locator supplied by user: https://youtu.be/TQZpOc5WwTE

## InVeil

Primary project page, read on December 16, 2026:

https://verse-lab.org/InVeil/

The project combines an agent with Veil, Lean 4 and the Lentil temporal-logic
library. Its abstraction, invariant and liveness workflow suggests a future
adapter for TRACE-FSC. This bundle compiles its own Lean definitions. An upstream
InVeil replay and a semantics-preserving adapter remain separate tasks.

## Lean and local authorship

`lean/toolchain.json` records the official release and local compiler provenance.
`lean/check.py` audits every theorem and its foundational axioms. The mathematical
claim scope appears in `lean/statements.json` and `lean_notes.md`.

A delegated author wrote `references.py` before candidate evaluation. The root
author wrote `candidates.py`, and another delegated author implemented the generic
checker plus the independent pilot replay. All authors shared the task context.
The frozen reference hash appears in `run.py` and the receipts. Public family
splits prepare the artifact format for later research; future measurements of
generalization require sealed tasks with separately recorded exposure.
