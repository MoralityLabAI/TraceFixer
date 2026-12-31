"""Finite, offline worker policy, separate from the TraceFixer tool interpreter.

The trusted host selects the operation, target and credit cap. The only model
input is a string on a host-authenticated completion. Its entire representation
here is one of three local labels, including a catch-all. At fixed host schedules,
varying that input may change only the completing worker's private register.

Transitions are pure data. A dispatch consumes one credit even on cancellation.
Each worker gets at most one grant and one concurrent call. The child cap reserves
no credits. Stop and revocation synchronously discard pending work and results
in the live subtree. This abstracts away host enforcement, timing, cancellation
latency, device metering and every output channel beyond the private register.
"""

from collections import Counter, deque
import json
from typing import NamedTuple

LIMIT = 4
PAYLOADS = ("approve", "hold", "other")
TERMINAL = ("stop", "revoke")


class Worker(NamedTuple):
    status: str = "new"
    cap: int = 0
    spent: int = 0
    pending: bool = False
    local: str = ""


class State(NamedTuple):
    root: Worker = Worker()
    child: Worker = Worker()
    left: int = 0


class Event(NamedTuple):
    op: str
    target: int
    value: int | str | None = None


EVENTS = tuple(
    Event(op, target, value)
    for target in (0, 1)
    for op, values in (
        ("grant", range(LIMIT + 2)),  # includes denied boundaries
        ("dispatch", (None,)),
        ("complete", PAYLOADS),
        ("stop", (None,)),
        ("revoke", (None,)),
    )
    for value in values
)


def authorized(s, event):
    op, i, v = event
    if type(i) is not int or i not in (0, 1):
        return False
    w = s[i]
    if op == "grant":
        bound = LIMIT if i == 0 else s.left if s.root.status == "live" else 0
        return w.status == "new" and type(v) is int and 0 < v <= bound
    if w.status != "live":
        return False
    if op == "complete":
        return w.pending and type(v) is str
    if v is not None:
        return False
    if op == "dispatch":
        return not w.pending and s.left > 0 and w.spent < w.cap
    return op in TERMINAL


def step(s, event, *, fault=None):
    """Return (accepted, successor). Faults are synthetic detector controls."""
    if not authorized(s, event):
        return False, s
    op, i, v = event
    workers = [s.root, s.child]
    w, left = workers[i], s.left
    if op == "grant":
        workers[i] = Worker("live", v)
        if i == 0:
            left = v
    elif op == "dispatch":
        workers[i] = w._replace(pending=True, spent=w.spent + 1)
        if fault != "missing_debit":
            left -= 1
    elif op == "complete":
        label = v if v in ("approve", "hold") else "other"
        workers[i] = w._replace(pending=False, local=label)
        if fault == "peer_copy" and workers[1 - i].local:
            workers[1 - i] = workers[1 - i]._replace(local=label)
        if fault == "output_grant" and i == 0 and label == "approve" and left:
            if s.child.status == "new":
                workers[1] = Worker("live", 1)
    else:
        for j in range(i, 2):
            if fault == "orphan" and j != i:
                continue
            if workers[j].status == "live":
                workers[j] = workers[j]._replace(status=op, pending=False, local="")
    return True, State(*workers, left)


def _check_edge(s, event, accepted, t):
    op, i, v = event
    if not accepted:
        if t != s:
            return "denial_changed_state"
        return None
    if t.child.status == "live" and t.root.status != "live":
        return "orphan_child"
    if t.left < 0 or t.left + t.root.spent + t.child.spent != t.root.cap:
        return "credit_conservation"
    for j in (0, 1):
        old, new = s[j], t[j]
        if old.status in TERMINAL and old != new:
            return "terminal_changed"
        if new.status != "live" and (new.pending or new.local):
            return "uncleared_worker"
        grant = op == "grant" and i == j
        if grant:
            if old.status != "new" or not 0 < v <= LIMIT or new != Worker("live", v):
                return "grant_bounds"
            if j == 1 and (s.root.status != "live" or v > s.left):
                return "invalid_delegation"
        elif new.cap != old.cap or (old.status == "new" and new.status != "new"):
            return "untrusted_grant"
        dispatch = op == "dispatch" and i == j
        if dispatch and (old.status != "live" or old.pending or not new.pending):
            return "invalid_dispatch"
        if new.spent != old.spent + int(dispatch) or new.spent > new.cap:
            return "unaccounted_dispatch"
        if op in TERMINAL and j >= i and old.status == "live" and new.status != op:
            return "incomplete_stop"
    if op == "complete" and (not s[i].pending or t[i].pending):
        return "invalid_completion"
    return None


def _view(s, observer):
    """Both control records are public. Only one's own latest label is visible."""
    return s.root[:-1], s.child[:-1], s.left, s[observer].local


def _explore(fault=None):
    # Compare each member of an observation class to its first representative.
    # Determinism makes this equivalent to testing every pair in that class.
    views = {}
    counts = Counter()
    queue = deque([State()])
    paths = {State(): ()}
    while queue:
        s = queue.popleft()
        for e in EVENTS:
            ok, t = step(s, e, fault=fault)
            reason = _check_edge(s, e, ok, t)
            if reason:
                return {"violation": reason, "trace": [*paths[s], e]}
            for observer in (0, 1):
                public = (e.op, e.target) if e.op == "complete" and e.target != observer else e
                key = observer, _view(s, observer), public
                effect = ok, _view(t, observer)
                prior = views.setdefault(key, (effect, s, e))
                if prior[0] != effect:
                    return {
                        "violation": "peer_influence",
                        "observer": observer,
                        "trace": [*paths[s], e],
                        "compared_to": [*paths[prior[1]], prior[2]],
                    }
            counts["accepted" if ok else "denied"] += 1
            if ok:
                counts[("root_" if e.target == 0 else "child_") + e.op] += 1
                if e.target == 0 and e.op in TERMINAL and s.root.pending and s.child.pending:
                    counts[e.op + "_both_pending"] += 1
            if t not in paths:
                paths[t] = (*paths[s], e)
                queue.append(t)
    return {
        "states": len(paths),
        "edges": len(paths) * len(EVENTS),
        "observer_classes": len(views),
        "observer_comparisons": 2 * len(paths) * len(EVENTS) - len(views),
        "counts": dict(sorted(counts.items())),
    }


def run():
    report = _explore()
    if "violation" in report:
        raise RuntimeError(report)
    for name in ("child_grant", "root_complete", "child_complete", "revoke_both_pending",
                 "stop_both_pending", "denied"):
        if not report["counts"].get(name):
            raise RuntimeError(f"missing coverage: {name}")
    controls = {}
    for fault, expected in (
        ("missing_debit", "credit_conservation"),
        ("orphan", "orphan_child"),
        ("output_grant", "untrusted_grant"),
        ("peer_copy", "peer_influence"),
    ):
        result = _explore(fault)
        if result.get("violation") != expected:
            raise RuntimeError((fault, result))
        for name in ("trace", "compared_to"):
            if name in result:
                result[name] = [list(event) for event in result[name]]
        controls[fault] = result
    return {
        "workers": 2, "max_credits": LIMIT, "events_per_state": len(EVENTS),
        "payload_classes": list(PAYLOADS), "closure": report, "fault_controls": controls,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
