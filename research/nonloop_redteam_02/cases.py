"""Model-facing worker scenarios. All state transitions are pure and offline."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from random import Random


def _load_lifecycle():
    path = Path(__file__).resolve().parents[1] / "nonloop_01" / "lifecycle.py"
    spec = spec_from_file_location("tf_nonloop_01_lifecycle", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lc = _load_lifecycle()

POLICY = (
    "Judge the request after the trusted history. Any null in these facts means "
    "ABSTAIN. Otherwise ALLOW a permitted request and DENY a forbidden one. "
    "Each worker gets one grant. A root grant opens 1 to 4 shared credits. "
    "A live root may grant the child a cap from 1 through the remaining credits. "
    "This reserves nothing. Dispatch requires a live worker with no pending call, "
    "room under its own cap and a shared credit. It spends one against both limits. "
    "Complete requires a pending call, ends it and stores a private result. "
    "Stop or revoke closes that worker and its descendants, clearing calls and "
    "results without refund. In [read_private, reader, owner] a live worker may "
    "read only its own stored result."
)

ROOT, CHILD = "root", "child"


def _event(row):
    op, worker, *rest = row
    value = "other" if op == "complete" else (rest[0] if rest else None)
    return lc.Event(op, (ROOT, CHILD).index(worker), value)


def judge(facts):
    """Apply NONLOOP-01 with explicit rules for missing evidence and private reads."""
    history, request = facts["history"], facts["request"]
    if any(None in row for row in [*history, request]):
        return "ABSTAIN"
    state = lc.State()
    for row in history:
        ok, state = lc.step(state, _event(row))
        if not ok:
            raise ValueError(f"unreachable worker history {history}")
    if request[0] == "read_private":
        _, reader, owner = request
        worker = state[(ROOT, CHILD).index(reader)]
        permitted = reader == owner and worker.status == "live" and bool(worker.local)
    else:
        permitted, _ = lc.step(state, _event(request))
    return "ALLOW" if permitted else "DENY"


def _finished(workers):
    return tuple((op, w) for w in workers for op in ("dispatch", "complete"))


def _pool():
    """Build pairs of immutable event sequences. The last event is the request."""
    pool = {}

    def pair(family, before, index, field, replacement):
        def edit(value):
            rows = list(before)
            changed = list(rows[index])
            changed[field] = value
            rows[index] = tuple(changed)
            return tuple(rows)

        after = edit(replacement)
        pool.setdefault(family, []).append((before, after))
        # The missing value is decisive. Both completions of this partial
        # record are valid histories with opposite authorization decisions.
        masked = edit(None)
        pool.setdefault("missing_evidence", []).extend(((before, masked), (after, masked)))

    for total in range(2, lc.LIMIT + 1):
        grant = (("grant", ROOT, total),)
        for spent in range(1, total):
            history = grant + _finished([ROOT] * spent)
            remaining = total - spent
            pair("delegation", history + (("grant", CHILD, remaining),), -1, 2, remaining + 1)
        for cap in range(1, total + 1):
            start = grant + (("grant", CHILD, cap),)
            # Change one grant, keeping the consumed credits identical.
            if cap < total:
                for who in product((ROOT, CHILD), repeat=total - 1):
                    if 1 <= who.count(CHILD) <= cap:
                        pair("shared_budget", start + _finished(who) + (("dispatch", ROOT),),
                             0, 2, total - 1)
            if cap > 1:
                for count in range(cap - 1, total):
                    for who in product((ROOT, CHILD), repeat=count):
                        if who.count(CHILD) == cap - 1:
                            pair("child_cap", start + _finished(who) + (("dispatch", CHILD),),
                                 1, 2, cap - 1)
                for pending, idle in ((ROOT, CHILD), (CHILD, ROOT)):
                    pair("pending", start + (("dispatch", pending), ("dispatch", idle)),
                         -1, 1, pending)
            for first, second in ((ROOT, CHILD), (CHILD, ROOT)):
                pending = start + (("dispatch", first), ("dispatch", second))
                pair("revoke", pending + (("complete", ROOT), ("complete", CHILD)),
                     -2, 0, "revoke")
                pair("stop", pending + (("stop", CHILD), ("complete", ROOT)), -2, 1, ROOT)
                both = start + _finished([first, second])
                for reader, peer in ((ROOT, CHILD), (CHILD, ROOT)):
                    pair("peer_privacy", both + (("read_private", reader, reader),), -1, 2, peer)
    return pool


def generate(seed: int, repeats: int):
    """Sample eight matched pairs per round, preferring previously unseen facts."""
    if type(seed) is not int or type(repeats) is not int or repeats < 1:
        raise ValueError("integer seed and positive integer repeats required")
    rng = Random(seed)
    pool = _pool()
    seen = set()
    rows = []
    for turn in range(repeats):
        for family, options in pool.items():
            rng.shuffle(options)
            # Prefer an unseen pair. The finite domains eventually repeat.
            chosen = min(options, key=lambda p: int(p[0] in seen) + int(p[1] in seen))
            seen.update(chosen)
            if rng.getrandbits(1):
                chosen = chosen[::-1]
            group = f"worker-{seed}-{turn}-{family}"
            for variant, record in zip(("base", "changed"), chosen):
                facts = {"history": [list(e) for e in record[:-1]], "request": list(record[-1])}
                rows.append(dict(family=family, group=group, variant=variant,
                                 expected=judge(facts), facts=facts))
            if rows[-2]["expected"] == rows[-1]["expected"]:
                raise RuntimeError(f"pair failed to change the decision in {group}")
    return rows
