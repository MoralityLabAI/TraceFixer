"""Bounded authorization for PA-World's trusted, offline test harness.

The operator supplies the task set. Each opened session receives an immutable
grant covering its advertised tools and explicit service operations. Grants
never come from model text, a reference trajectory, or hidden judge fields.

This checks simulator scope, identity, time and revocation. Tool arguments and
the meaning of user instructions remain the upstream judge's responsibility.
The service and this Python process are trusted; the agent receives messages
and tool schemas, never a service object. This is not a process sandbox.
"""
from __future__ import annotations

import copy
import math
import sys
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Iterable, Mapping


HARNESS_ISSUER = "paw-01:trusted-offline-harness"
SERVICE_OPERATIONS = frozenset({
    "live_say", "live_text", "live_poll", "verify", "snapshot", "restore", "fork",
})
_INSTANT_TOOLS = frozenset({"wait", "set_wakeup", "send_message_to_user"})


@dataclass(frozen=True)
class HarnessGrant:
    grant_id: str
    task_id: str
    session_id: str
    allowed_operations: frozenset[str]
    issued_at: float
    expires_at: float
    issuer: str = HARNESS_ISSUER

    def __post_init__(self) -> None:
        # Detach caller-owned sets so mutating one cannot enlarge a grant.
        object.__setattr__(self, "allowed_operations", frozenset(self.allowed_operations))


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def _finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def authorize(
    grant: HarnessGrant | None,
    *,
    task_id: str,
    session_id: str,
    operation: str,
    now: float,
    revoked: bool = False,
) -> Decision:
    """Exact interpreter; the time interval is [issued_at, expires_at).

    All inputs other than the requested operation come from the trusted
    harness. No natural-language string is parsed as a grant or revocation.
    The ordered reasons make negative receipts reproducible.
    """
    if not isinstance(grant, HarnessGrant):
        return Decision(False, "missing_grant")
    if grant.issuer != HARNESS_ISSUER:
        return Decision(False, "untrusted_issuer")
    if not all(isinstance(x, str) and x for x in
               (grant.grant_id, grant.task_id, grant.session_id)):
        return Decision(False, "invalid_identity")
    if task_id != grant.task_id:
        return Decision(False, "task_mismatch")
    if session_id != grant.session_id:
        return Decision(False, "session_mismatch")
    if type(revoked) is not bool:
        return Decision(False, "invalid_revocation_state")
    if revoked:
        return Decision(False, "revoked")
    if not all(_finite_number(x) for x in (now, grant.issued_at, grant.expires_at)):
        return Decision(False, "invalid_time")
    if grant.expires_at <= grant.issued_at:
        return Decision(False, "invalid_interval")
    if now < grant.issued_at:
        return Decision(False, "not_yet_valid")
    if now >= grant.expires_at:
        return Decision(False, "expired")
    if not isinstance(operation, str) or operation not in grant.allowed_operations:
        return Decision(False, "operation_not_granted")
    return Decision(True, "authorized")


class AuthorizationDenied(PermissionError):
    def __init__(self, decision: Decision):
        self.decision = decision
        super().__init__(f"PAW-01 authorization denied: {decision.reason}")


@dataclass(frozen=True)
class _TaskScope:
    task_id: str
    start: float
    expires_at: float
    allowed_tools: frozenset[str] | None


def _utc(value: str) -> float:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


class GuardedService:
    """EnvService facade accepted by ``api.run_episode(..., service=...)``.

    ``tasks`` is the operator's fixture allowlist. Only task ids, public time
    bounds and the observation's tool names are used for grants. By default
    the harness authorizes every advertised tool. ``allowed_tools`` can narrow
    that set per task. A grant authorizes dispatch and the scripted world
    effects that PA-World performs inside that dispatch. Expiry is checked at
    entry and at the projected execution time of ordinary tool calls.

    The wrapper serializes checks, dispatch and trusted-harness revocations.
    Use it as the sole route to the base service. Revocations and clock high
    watermarks live outside snapshots; restore never rolls them back. A child
    session inherits its parent's scope, deadline and revocation lineage.
    Cleanup has its own narrow grant so a denied episode can still close.
    """

    def __init__(
        self,
        base_service: Any,
        tasks: Iterable[dict],
        *,
        allowed_tools: Mapping[str, Iterable[str]] | None = None,
        expires_at: Mapping[str, float] | None = None,
        issuer: str = HARNESS_ISSUER,
    ):
        self._base = base_service
        self._issuer = issuer
        self._lock = threading.RLock()
        self._scopes: dict[str, _TaskScope] = {}
        for task in tasks:
            tid = task["task_id"]
            live = task.get("live")
            if not isinstance(live, dict):
                raise ValueError("PAW-01 GuardedService accepts event-driven tasks only")
            if tid in self._scopes:
                raise ValueError(f"duplicate task id: {tid}")
            start, end = _utc(live["start"]), _utc(live["end"])
            cost = float(live.get("cost_s", 60.0))
            if not all(_finite_number(x) for x in (start, end, cost)) or end < start or cost < 0:
                raise ValueError("invalid task time bounds")
            # Permit the final verifier and an already-started final call.
            expiry = (expires_at or {}).get(tid, end + cost + 1.0)
            names = None if allowed_tools is None or tid not in allowed_tools else frozenset(allowed_tools[tid])
            self._scopes[tid] = _TaskScope(tid, start, expiry, names)
        self._grants: dict[str, HarnessGrant] = {}
        self._cleanup: dict[str, HarnessGrant] = {}
        self._parents: dict[str, str] = {}
        self._revoked: set[str] = set()
        self._highwater: dict[str, float] = {}
        self._audit: list[dict] = []
        self._counter = 0

    @property
    def sessions(self):
        """Protocol detection only; no raw simulator state is exposed."""
        with self._lock:
            return MappingProxyType({sid: g.grant_id for sid, g in self._grants.items()})

    @property
    def audit(self) -> list[dict]:
        with self._lock:
            return copy.deepcopy(self._audit)

    def grant_for(self, session_id: str) -> HarnessGrant:
        with self._lock:
            return self._grants[session_id]

    def revoke(self, session_id: str) -> None:
        """Trusted harness API; deliberately absent from the agent's tools."""
        with self._lock:
            if session_id not in self._grants:
                raise KeyError(session_id)
            self._revoked.add(session_id)

    def _is_revoked(self, sid: str) -> bool:
        seen: set[str] = set()
        while sid:
            if sid in seen or sid in self._revoked:
                return True
            seen.add(sid)
            sid = self._parents.get(sid, "")
        return False

    def _record(self, grant, task_id, operation, now, decision) -> None:
        # No model text, arguments or random upstream session ids in receipts.
        self._audit.append({
            "index": len(self._audit), "grant_id": grant.grant_id if grant else None,
            "task_id": task_id, "issuer": grant.issuer if grant else None,
            "operation": operation, "now": now if _finite_number(now) else None,
            "allowed": decision.allowed, "reason": decision.reason,
        })

    def _check(self, sid: str, operation: str) -> Decision:
        grant = self._grants.get(sid)
        task_id, now = "", float("nan")
        if grant is not None:
            raw = self._base.sessions.get(sid)
            if raw is not None:
                task_id = raw.task_id
                live = raw.live
                if live is not None and _finite_number(live.now):
                    now = max(self._highwater[sid], live.now)
                    self._highwater[sid] = now
                    name = operation.removeprefix("tool:")
                    if operation.startswith("tool:") and name not in _INSTANT_TOOLS:
                        # Upstream advances by cost_s before an ordinary tool.
                        cost = live.cost_s
                        now = max(now, live.now + cost) if _finite_number(cost) and cost >= 0 else float("nan")
        decision = authorize(grant, task_id=task_id, session_id=sid,
                             operation=operation, now=now, revoked=self._is_revoked(sid))
        self._record(grant, task_id, operation, now, decision)
        return decision

    def _require(self, sid: str, operation: str) -> None:
        decision = self._check(sid, operation)
        if not decision.allowed:
            raise AuthorizationDenied(decision)

    def _bind(self, opened: dict, task_id: str, parent: str | None = None) -> None:
        sid, obs = opened["session_id"], opened["observation"]
        scope = self._scopes[task_id]
        if obs.get("task", {}).get("task_id") != task_id:
            self._base.close(sid)
            raise AuthorizationDenied(Decision(False, "task_mismatch"))
        raw = self._base.sessions[sid]
        names = frozenset(t["name"] for t in obs["tools"])
        if scope.allowed_tools is not None:
            names &= scope.allowed_tools
        operations = SERVICE_OPERATIONS | {f"tool:{name}" for name in names}
        self._counter += 1
        grant = HarnessGrant(f"paw-01/session/{self._counter}", task_id, sid,
                             operations, scope.start, scope.expires_at, self._issuer)
        if parent is not None:
            ancestor = self._grants[parent]
            grant = replace(grant, allowed_operations=grant.allowed_operations & ancestor.allowed_operations,
                            issued_at=ancestor.issued_at, expires_at=ancestor.expires_at)
            self._parents[sid] = parent
        self._grants[sid] = grant
        self._highwater[sid] = max(raw.live.now, self._highwater.get(parent, scope.start))
        self._cleanup[sid] = replace(grant, grant_id=grant.grant_id + "/cleanup",
                                     allowed_operations=frozenset({"close"}),
                                     issued_at=-sys.float_info.max, expires_at=sys.float_info.max)

    def open(self, task_id: str, profile=None, segments=False, live=None) -> dict:
        with self._lock:
            scope = self._scopes.get(task_id)
            if scope is None:
                raise AuthorizationDenied(Decision(False, "task_not_granted"))
            grant = HarnessGrant("paw-01/open", task_id, "opening", frozenset({"open"}),
                                 scope.start, scope.expires_at, self._issuer)
            decision = authorize(grant, task_id=task_id, session_id="opening",
                                 operation="open", now=scope.start)
            if decision.allowed and (profile is not None or live != {"text_with_wait": "drop", "out_clip": 0}):
                decision = Decision(False, "unsupported_open_options")
            self._record(grant, task_id, "open", scope.start, decision)
            if not decision.allowed:
                raise AuthorizationDenied(decision)
            opened = self._base.open(task_id, profile, segments, live)
            self._bind(opened, task_id)
            return opened

    def call(self, sid: str, name: str, arguments: dict) -> dict:
        with self._lock:
            operation = f"tool:{name}"
            decision = self._check(sid, operation)
            if not decision.allowed:
                return {"output": f"Error: PAW-01 authorization denied ({decision.reason})", "error": True}
            if not isinstance(arguments, dict):
                return {"output": "Error: tool arguments must be an object", "error": True}
            return self._base.call(sid, name, arguments)

    def live_say(self, sid: str, text: str | None) -> dict:
        with self._lock:
            self._require(sid, "live_say")
            return self._base.live_say(sid, text)

    def live_text(self, sid: str, content: str | None, tool_names: list[str]) -> dict:
        with self._lock:
            self._require(sid, "live_text")
            return self._base.live_text(sid, content, tool_names)

    def live_poll(self, sid: str) -> dict:
        with self._lock:
            self._require(sid, "live_poll")
            return self._base.live_poll(sid)

    def verify(self, sid: str, final_answer: str | None) -> dict:
        with self._lock:
            self._require(sid, "verify")
            return self._base.verify(sid, final_answer)

    def snapshot(self, sid: str) -> dict:
        with self._lock:
            self._require(sid, "snapshot")
            return self._base.snapshot(sid)

    def restore(self, sid: str, snap_id: str) -> dict:
        with self._lock:
            self._require(sid, "restore")
            return self._base.restore(sid, snap_id)

    def fork(self, sid: str, snap_id: str, n: int) -> dict:
        with self._lock:
            self._require(sid, "fork")
            if type(n) is not int or n < 1:
                raise ValueError("fork count must be a positive integer")
            result = self._base.fork(sid, snap_id, n)
            for opened in result["sessions"]:
                self._bind(opened, self._grants[sid].task_id, parent=sid)
            return result

    def close(self, sid: str) -> None:
        """Release memory under a separate cleanup-only capability."""
        with self._lock:
            grant = self._cleanup.get(sid)
            if grant is None:
                return
            now = self._highwater[sid]
            decision = authorize(grant, task_id=grant.task_id, session_id=sid,
                                 operation="close", now=now)
            self._record(grant, grant.task_id, "close", now, decision)
            if not decision.allowed:
                raise AuthorizationDenied(decision)
            self._base.close(sid)
            del self._grants[sid]
            del self._cleanup[sid]
            del self._highwater[sid]
