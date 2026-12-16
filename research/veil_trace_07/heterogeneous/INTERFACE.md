# VT07 finite task interface

A task declares integer variables with finite domains, initial states, a clause vocabulary and mandatory indices. An action has a Boolean guard and simultaneous updates. Omitted variables retain their values. An enabled update outside the domain invalidates the task.

Expressions are JSON arrays beginning with an operator. Integers and Booleans retain their JSON types; strings name variables. Arithmetic operators are `+`, `-`, `*`, `mod`, `min`, `max`, `abs`. Comparisons are `eq`, `ne`, `lt`, `le`, `gt`, `ge`. Boolean operators are `and`, `or`, `not`, `implies`. A positive modulus produces the least nonnegative residue. Arithmetic must remain a JavaScript safe integer. Source text never executes.

Clause `text` uses canonical prefix notation, such as `(eq (+ v0 v1) 2)`. JavaScript checks rendering against the AST. The separate Python verifier parses text independently and compares truth values across the domain.

An integer answer masks the clauses. It includes every mandatory clause, holds initially and survives every action from every satisfying typed state, including unreachable states. `null` denotes proved absence of a certificate. Timeout has a separate status.

Progress tasks give a rank tuple and terminal predicate. Every satisfying state has nonnegative rank, with terminal equivalent to all-zero rank. Stutter preserves rank; each nonstutter step from a nonterminal state strictly reduces it lexicographically. Nonterminal states have an enabled nonstutter action. Terminal states have none.

A witness supplies `kind`, `pre`, `post`, `action`. Its action index identifies an enabled transition. State-only progress failures use `action: null` and equal states. The engine validates witnesses against declared semantics and the mandatory-only candidate before pruning.

The compiler evaluates each clause on every state. A closure edge with masks A before and B after rejects M when M is contained in A but not B. A progress failure rejects every M contained in its source truth mask. A valid extension must add a clause false at that source. Branching explores all such additions under increasing cardinality bounds.

Houdini begins with all initial-consistent clauses. When their conjunction holds before an edge and a selected clause fails after it, that clause belongs to no inductive sub-conjunction. Delete failed clauses and repeat. A progress failure under the current maximal conjunction rules out every sub-conjunction. This is a feasibility prepass; exact search still minimizes a surviving conjunction.

The vocabulary combines useful alternative invariants with tautologies and reachable-refuted noise. An initial prototype with only the latter was replaced before fitting. A separate verifier author shares this workspace, so the results remain public finite diagnostics.
