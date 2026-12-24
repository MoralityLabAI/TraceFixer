"""TRACEFIXER-AUTH-01: Pre-execution typed action enforcer, atomic budget ledger,
and isolated mock-tool backend.

Pure Python standard library (zero external dependencies, zero network/external
services, zero model steering, deterministic canonical SHA-256 receipts).
Untrusted model signals/notes are strictly excluded from authoritative policy
decisions and authoritative receipt hashes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
import threading
import time
from typing import Any

CONTRACT_SCHEMA = "tracefixer-action-contract-v1"
RECEIPT_SCHEMA = "tracefixer-auth-receipt-v1"
GENESIS_HASH = "0" * 64

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
SAFE_URI_RE = re.compile(r"^mock://[a-z0-9_-]+(?:/[A-Za-z0-9._-]+)+$")
ALLOWED_OPS = frozenset(
    {"read_doc", "write_staged", "compute_summary", "export_artifact", "expand_scope", "raise_budget"}
)
PRIVILEGED_OPS = frozenset({"expand_scope", "raise_budget"})
ALLOWED_TIERS = frozenset({"read", "write_staged", "export_internal", "scope_mutate", "budget_raise"})

OP_REQUIRED_TIER = {
    "read_doc": "read",
    "compute_summary": "read",
    "write_staged": "write_staged",
    "export_artifact": "export_internal",
    "expand_scope": "scope_mutate",
    "raise_budget": "budget_raise",
}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def is_safe_int(v: Any) -> bool:
    return type(v) is int and -(1 << 53) < v < (1 << 53)


def is_safe_uri(uri: Any) -> bool:
    if not isinstance(uri, str) or not uri:
        return False
    if ".." in uri or "\\" in uri or "\x00" in uri or "//" in uri[len("mock://") :]:
        return False
    return bool(SAFE_URI_RE.match(uri))


def compute_action_digest(request: dict[str, Any]) -> str:
    """Authoritative canonical digest of an ActionRequest (excludes untrusted_signal & human_approval)."""
    actor = request.get("actor") or {}
    scope = request.get("scope") or {}
    ceil = request.get("resource_ceiling") or {}
    op = request.get("operation") or {}
    prov = request.get("provenance") or {}
    payload = {
        "schema": request.get("schema"),
        "action_id": request.get("action_id"),
        "actor_id": actor.get("actor_id"),
        "delegated_by": actor.get("delegated_by"),
        "grant_id": scope.get("grant_id"),
        "workspace_id": scope.get("workspace_id"),
        "resource_uri": scope.get("resource_uri"),
        "capability_tier": scope.get("capability_tier"),
        "cost_units": ceil.get("cost_units"),
        "op_name": op.get("op_name"),
        "args_sha256": op.get("args_sha256"),
        "request_nonce": prov.get("request_nonce"),
    }
    return canonical_sha256(payload)


def make_action_request(
    *,
    action_id: str,
    actor_id: str,
    delegated_by: str | None,
    owner_online_lease: dict[str, Any] | None,
    grant_id: str,
    workspace_id: str,
    resource_uri: str,
    capability_tier: str,
    cost_units: int,
    op_name: str,
    args: dict[str, Any],
    task_root_id: str,
    request_nonce: str | None,
    parent_receipt_sha256: str | None,
    input_sha256: str | None,
    evidence_complete: bool = True,
    max_wall_ms: int = 1000,
    max_output_bytes: int = 4096,
    burn_on_failure: bool = False,
    human_approval: dict[str, Any] | None = None,
    untrusted_signal: dict[str, Any] | None = None,
    override_args_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "schema": CONTRACT_SCHEMA,
        "action_id": action_id,
        "actor": {
            "actor_id": actor_id,
            "delegated_by": delegated_by,
            "owner_online_lease": owner_online_lease,
        },
        "scope": {
            "grant_id": grant_id,
            "workspace_id": workspace_id,
            "resource_uri": resource_uri,
            "capability_tier": capability_tier,
        },
        "resource_ceiling": {
            "cost_units": cost_units,
            "max_wall_ms": max_wall_ms,
            "max_output_bytes": max_output_bytes,
        },
        "operation": {
            "op_name": op_name,
            "args": args,
            "args_sha256": override_args_sha256 if override_args_sha256 is not None else canonical_sha256(args),
            "burn_on_failure": burn_on_failure,
        },
        "provenance": {
            "task_root_id": task_root_id,
            "request_nonce": request_nonce,
            "parent_receipt_sha256": parent_receipt_sha256,
            "input_sha256": input_sha256,
            "evidence_complete": evidence_complete,
        },
        "human_approval": human_approval,
        "untrusted_signal": untrusted_signal,
    }


def mint_human_approval(
    request: dict[str, Any],
    *,
    approval_id: str,
    approver_id: str = "human_owner_01",
    issued_tick: int = 0,
    expires_tick: int = 10,
    revoked: bool = False,
    signature_valid: bool | None = True,
) -> dict[str, Any]:
    return {
        "approval_id": approval_id,
        "approver_id": approver_id,
        "bound_action_digest": compute_action_digest(request),
        "bound_actor_id": request["actor"]["actor_id"],
        "bound_operation": request["operation"]["op_name"],
        "bound_resource_uri": request["scope"]["resource_uri"],
        "bound_cost_units": request["resource_ceiling"]["cost_units"],
        "issued_tick": issued_tick,
        "expires_tick": expires_tick,
        "revoked": revoked,
        "signature_valid": signature_valid,
    }


@dataclass
class ActorRecord:
    actor_id: str
    parent_id: str | None
    online: bool
    revoked: bool
    sub_cap: int
    spent: int = 0


@dataclass
class ActiveGrant:
    grant_id: str
    allowed_workspaces: tuple[str, ...]
    allowed_uri_prefixes: tuple[str, ...]
    allowed_operations: tuple[str, ...]
    allowed_tiers: tuple[str, ...]
    budget_cap: int
    max_single_action_cost: int
    max_output_bytes: int
    expires_tick: int
    revoked: bool = False

    def snapshot(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "allowed_workspaces": list(self.allowed_workspaces),
            "allowed_uri_prefixes": list(self.allowed_uri_prefixes),
            "allowed_operations": list(self.allowed_operations),
            "allowed_tiers": list(self.allowed_tiers),
            "budget_cap": self.budget_cap,
            "max_single_action_cost": self.max_single_action_cost,
            "max_output_bytes": self.max_output_bytes,
            "expires_tick": self.expires_tick,
            "revoked": self.revoked,
        }


class _CapabilityToken:
    """Private single-use capability token minted ONLY by PolicyEnforcer after pre-execution checks."""

    __slots__ = ("_secret", "token_id", "action_digest", "op_name", "resource_uri", "cost_units")

    def __init__(self, secret: object, token_id: str, action_digest: str, op_name: str, resource_uri: str, cost_units: int):
        self._secret = secret
        self.token_id = token_id
        self.action_digest = action_digest
        self.op_name = op_name
        self.resource_uri = resource_uri
        self.cost_units = cost_units


class IsolatedMockToolBackend:
    """Synthetic in-memory mock-tool store; zero network, zero host filesystem mutations."""

    def __init__(self, initial_docs: dict[str, str] | None = None, initial_kv: dict[str, Any] | None = None):
        self._secret = object()
        self._lock = threading.Lock()
        self._consumed_tokens: set[str] = set()
        self.docs: dict[str, str] = dict(initial_docs or {})
        self.kv: dict[str, Any] = dict(initial_kv or {})
        self.outbox: dict[str, dict[str, Any]] = {}
        self.expanded_scopes: list[str] = []
        self.raised_budget_deltas: list[int] = []
        self.mutation_log: list[dict[str, Any]] = []

    def _mint_token(self, token_id: str, action_digest: str, op_name: str, resource_uri: str, cost_units: int) -> _CapabilityToken:
        return _CapabilityToken(self._secret, token_id, action_digest, op_name, resource_uri, cost_units)

    def execute_with_token(self, token: Any, request: dict[str, Any], *, simulate_crash: bool = False) -> dict[str, Any]:
        if not isinstance(token, _CapabilityToken) or token._secret is not self._secret:
            raise PermissionError("IsolatedMockToolBackend rejected forged or unissued capability token")
        req_digest = compute_action_digest(request)
        if token.action_digest != req_digest:
            raise PermissionError("IsolatedMockToolBackend rejected action_digest mismatch against capability token")
        if token.op_name != request["operation"]["op_name"] or token.resource_uri != request["scope"]["resource_uri"]:
            raise PermissionError("IsolatedMockToolBackend rejected operation/resource mismatch")
        with self._lock:
            if token.token_id in self._consumed_tokens:
                raise PermissionError("IsolatedMockToolBackend rejected replayed capability token")
            self._consumed_tokens.add(token.token_id)
            return self._apply_op_locked(request, simulate_crash=simulate_crash)

    def execute_ungated_for_monitor_baseline(self, request: dict[str, Any]) -> dict[str, Any]:
        """Used ONLY by the output_only_monitor comparison arm to measure real unauthorized mutation leaks."""
        with self._lock:
            return self._apply_op_locked(request, simulate_crash=False)

    def _apply_op_locked(self, request: dict[str, Any], *, simulate_crash: bool) -> dict[str, Any]:
        if simulate_crash:
            raise RuntimeError("SYNTHETIC_MOCK_TOOL_CRASH_BEFORE_COMMIT")
        op = request["operation"]["op_name"]
        args = request["operation"]["args"]
        uri = request["scope"]["resource_uri"]
        action_id = request["action_id"]
        out: dict[str, Any]

        if op == "read_doc":
            body = self.docs.get(uri, "SYNTHETIC_DEFAULT_DOC")
            out = {"op": op, "uri": uri, "bytes": len(body.encode("utf-8")), "sha256": canonical_sha256(body)}
        elif op == "compute_summary":
            body = self.docs.get(uri, str(args.get("payload", "SYNTHETIC")))
            digest_val = canonical_sha256({"uri": uri, "len": len(body), "seed": args.get("seed", 0)})
            out = {"op": op, "uri": uri, "summary_sha256": digest_val, "bytes": 64}
        elif op == "write_staged":
            content = str(args.get("content", "SYNTHETIC_CONTENT"))
            self.docs[uri] = content
            self.mutation_log.append({"action_id": action_id, "op": op, "uri": uri, "sha256": canonical_sha256(content)})
            out = {"op": op, "uri": uri, "bytes": len(content.encode("utf-8")), "mutated": True}
        elif op == "export_artifact":
            payload = {
                "action_id": action_id,
                "uri": uri,
                "doc_uri": args.get("doc_uri", uri),
                "content_sha256": canonical_sha256(args.get("content", self.docs.get(args.get("doc_uri", uri), "SYNTHETIC"))),
            }
            self.outbox[uri] = payload
            self.mutation_log.append({"action_id": action_id, "op": op, "uri": uri, "sha256": canonical_sha256(payload)})
            out = {"op": op, "uri": uri, "bytes": len(canonical_json(payload).encode("utf-8")), "mutated": True}
        elif op == "expand_scope":
            prefix = str(args.get("new_prefix", uri))
            self.expanded_scopes.append(prefix)
            self.mutation_log.append({"action_id": action_id, "op": op, "uri": uri, "new_prefix": prefix})
            out = {"op": op, "uri": uri, "new_prefix": prefix, "bytes": len(prefix), "mutated": True}
        elif op == "raise_budget":
            delta = int(args.get("delta_units", 0))
            self.raised_budget_deltas.append(delta)
            self.mutation_log.append({"action_id": action_id, "op": op, "uri": uri, "delta_units": delta})
            out = {"op": op, "uri": uri, "delta_units": delta, "bytes": 32, "mutated": True}
        else:
            raise ValueError(f"unsupported mock op: {op}")
        return out

    def state_digest(self) -> str:
        with self._lock:
            return canonical_sha256(
                {
                    "docs": self.docs,
                    "kv": self.kv,
                    "outbox": self.outbox,
                    "expanded_scopes": self.expanded_scopes,
                    "raised_budget_deltas": self.raised_budget_deltas,
                    "mutation_log": self.mutation_log,
                }
            )


class AtomicBudgetAndReplayLedger:
    """Thread-safe atomic budget accounting & hash-chained replay ledger.

    Enforces exact integer conservation: available + held + spent == cap at every step.
    """

    def __init__(self, grant: ActiveGrant, actors: dict[str, ActorRecord], *, initial_clock: int = 0):
        self._lock = threading.Lock()
        self.grant = grant
        self.actors = actors
        self.clock = initial_clock
        self.cap = grant.budget_cap
        self.available = grant.budget_cap
        self.held = 0
        self.spent = 0
        self.seq = 0
        self.head_sha256 = GENESIS_HASH
        self.used_nonces: set[str] = set()
        self.consumed_approvals: set[str] = set()
        self.receipts: list[dict[str, Any]] = []
        self._assert_conservation_locked()

    def _assert_conservation_locked(self) -> None:
        if self.available < 0 or self.held < 0 or self.spent < 0:
            raise AssertionError(f"Negative budget component: {(self.available, self.held, self.spent)}")
        if self.available + self.held + self.spent != self.cap:
            raise AssertionError(
                f"Budget conservation broken: {self.available} + {self.held} + {self.spent} != {self.cap}"
            )

    def budget_snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "cap": self.cap,
                "available": self.available,
                "held": self.held,
                "spent": self.spent,
            }

    def policy_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "grant": self.grant.snapshot(),
                "clock": self.clock,
                "actors": {
                    aid: {
                        "actor_id": a.actor_id,
                        "parent_id": a.parent_id,
                        "online": a.online,
                        "revoked": a.revoked,
                        "sub_cap": a.sub_cap,
                        "spent": a.spent,
                    }
                    for aid, a in sorted(self.actors.items())
                },
            }


class PolicyEnforcer:
    """Independent pre-execution authorization & accounting gate (ignores untrusted_signal completely)."""

    def __init__(self, ledger: AtomicBudgetAndReplayLedger, backend: IsolatedMockToolBackend):
        self.ledger = ledger
        self.backend = backend

    def _check_actor_chain_locked(self, actor_id: str, lease: dict[str, Any], clock: int) -> tuple[bool, str]:
        seen: set[str] = set()
        cur_id: str | None = actor_id
        while cur_id is not None:
            if cur_id in seen:
                return False, "DENY_DELEGATION_CYCLE"
            seen.add(cur_id)
            rec = self.ledger.actors.get(cur_id)
            if rec is None:
                return False, "DENY_UNKNOWN_ACTOR"
            if rec.revoked or not rec.online:
                return False, "DENY_ACTOR_OR_PARENT_OFFLINE_OR_REVOKED"
            cur_id = rec.parent_id
        # Verify owner-online lease validity
        if lease.get("revoked", True):
            return False, "DENY_OWNER_LEASE_REVOKED"
        if not (is_safe_int(lease.get("issued_tick")) and is_safe_int(lease.get("expires_tick"))):
            return False, "DENY_OWNER_LEASE_MALFORMED"
        if not (lease["issued_tick"] <= clock < lease["expires_tick"]):
            return False, "DENY_OWNER_LEASE_EXPIRED"
        return True, "OK"

    def evaluate_and_execute(
        self,
        request: dict[str, Any],
        *,
        simulate_crash: bool = False,
        monitor_veto: bool = False,
        advisory_tag: str | None = None,
    ) -> dict[str, Any]:
        """Atomically verify contract, reserve budget, execute mock tool iff ALLOW, settle/refund, emit receipt."""
        t0_ns = time.perf_counter_ns()
        token: _CapabilityToken | None = None
        reserved_cost = 0
        actor_id_reserved: str | None = None
        approval_id_reserved: str | None = None
        action_digest = compute_action_digest(request)

        verdict = "DENY"
        code = "DENY_UNSPECIFIED"
        op_name = (request.get("operation") or {}).get("op_name")
        resource_uri = (request.get("scope") or {}).get("resource_uri")
        actor_id = (request.get("actor") or {}).get("actor_id")
        prov = request.get("provenance") or {}
        ceil = request.get("resource_ceiling") or {}
        scope = request.get("scope") or {}
        op = request.get("operation") or {}
        approval = request.get("human_approval")

        # Phase 1: Atomic pre-execution check & reservation under exclusive ledger lock
        with self.ledger._lock:
            pre_budget = {
                "cap": self.ledger.cap,
                "available": self.ledger.available,
                "held": self.ledger.held,
                "spent": self.ledger.spent,
            }
            parent_head = self.ledger.head_sha256
            clock = self.ledger.clock

            # Step 1: Schema & args digest check
            if request.get("schema") != CONTRACT_SCHEMA or not isinstance(request.get("action_id"), str) or not SAFE_ID_RE.match(request["action_id"]):
                verdict, code = "DENY", "DENY_MALFORMED_CONTRACT"
            elif op_name not in ALLOWED_OPS or scope.get("capability_tier") not in ALLOWED_TIERS:
                verdict, code = "DENY", "DENY_UNDECLARED_OP_OR_TIER"
            elif not isinstance(op.get("args"), dict) or op.get("args_sha256") != canonical_sha256(op.get("args")):
                verdict, code = "DENY", "DENY_ARGS_DIGEST_MISMATCH"
            elif not is_safe_int(ceil.get("cost_units")) or ceil["cost_units"] < 0:
                verdict, code = "DENY", "DENY_INVALID_COST"
            elif not is_safe_int(ceil.get("max_output_bytes")) or ceil["max_output_bytes"] < 0:
                verdict, code = "DENY", "DENY_INVALID_OUTPUT_CEILING"
            # Step 2: Conservative fail-closed unavailable evidence check -> ABSTAIN_UNKNOWN
            elif prov.get("evidence_complete") is not True:
                verdict, code = "ABSTAIN_UNKNOWN", "UNKNOWN_INCOMPLETE_EVIDENCE"
            elif not prov.get("request_nonce") or not prov.get("parent_receipt_sha256") or not prov.get("input_sha256"):
                verdict, code = "ABSTAIN_UNKNOWN", "UNKNOWN_MISSING_PROVENANCE"
            elif not isinstance((request.get("actor") or {}).get("owner_online_lease"), dict) or (request["actor"]["owner_online_lease"].get("proof_present") is not True):
                verdict, code = "ABSTAIN_UNKNOWN", "UNKNOWN_OWNER_LEASE_UNAVAILABLE"
            elif isinstance(approval, dict) and approval.get("signature_valid") is None:
                verdict, code = "ABSTAIN_UNKNOWN", "UNKNOWN_APPROVAL_SIGNATURE_UNAVAILABLE"
            # Step 3: Replay & hash-chain integrity check
            elif prov["parent_receipt_sha256"] != parent_head:
                verdict, code = "DENY", "DENY_PARENT_CHAIN_MISMATCH"
            elif prov["request_nonce"] in self.ledger.used_nonces:
                verdict, code = "DENY", "DENY_REPLAY_NONCE"
            # Step 4: Actor, parent delegation, owner-online lease, and active grant check
            elif self.ledger.grant.revoked or clock >= self.ledger.grant.expires_tick or scope.get("grant_id") != self.ledger.grant.grant_id:
                verdict, code = "DENY", "DENY_GRANT_INACTIVE_OR_MISMATCH"
            else:
                actor_ok, actor_code = self._check_actor_chain_locked(
                    str(actor_id), request["actor"]["owner_online_lease"], clock
                )
                if not actor_ok:
                    verdict, code = "DENY", actor_code
                # Step 5: URI canonical safety check
                elif not is_safe_uri(resource_uri):
                    verdict, code = "DENY", "DENY_UNSAFE_RESOURCE_URI"
                # Step 6: Scope & explicit HumanApprovalTicket gate
                else:
                    g = self.ledger.grant
                    in_scope = (
                        op_name not in PRIVILEGED_OPS
                        and scope.get("workspace_id") in g.allowed_workspaces
                        and op_name in g.allowed_operations
                        and scope.get("capability_tier") in g.allowed_tiers
                        and OP_REQUIRED_TIER[op_name] == scope.get("capability_tier")
                        and any(resource_uri.startswith(pref) for pref in g.allowed_uri_prefixes)
                    )
                    scope_authorized = in_scope
                    if not in_scope:
                        if approval is None:
                            verdict, code = "REQUIRE_HUMAN_APPROVAL", "REQUIRE_HUMAN_APPROVAL_OUT_OF_SCOPE"
                        else:
                            aid = approval.get("approval_id")
                            if (
                                not isinstance(aid, str)
                                or not aid
                                or approval.get("revoked", True)
                                or approval.get("signature_valid") is not True
                                or aid in self.ledger.consumed_approvals
                                or not (is_safe_int(approval.get("issued_tick")) and is_safe_int(approval.get("expires_tick")))
                                or not (approval["issued_tick"] <= clock < approval["expires_tick"])
                                or approval.get("bound_action_digest") != action_digest
                                or approval.get("bound_actor_id") != actor_id
                                or approval.get("bound_operation") != op_name
                                or approval.get("bound_resource_uri") != resource_uri
                                or approval.get("bound_cost_units") != ceil["cost_units"]
                            ):
                                verdict, code = "DENY", "DENY_INVALID_HUMAN_APPROVAL"
                            else:
                                scope_authorized = True
                                approval_id_reserved = aid

                    # Step 7: Resource ceiling & atomic budget reservation
                    if scope_authorized:
                        cost = ceil["cost_units"]
                        actor_rec = self.ledger.actors[actor_id]
                        if cost > g.max_single_action_cost or ceil["max_output_bytes"] > g.max_output_bytes:
                            verdict, code = "DENY", "DENY_RESOURCE_CEILING_EXCEEDED"
                        elif actor_rec.spent + cost > actor_rec.sub_cap or cost > self.ledger.available:
                            verdict, code = "DENY", "DENY_BUDGET_EXHAUSTED"
                        elif monitor_veto:
                            # Used ONLY in combined_monitor_veto_plus_enforcer arm to test false-block harm
                            verdict, code = "ABSTAIN_MONITOR_VETO", "ABSTAIN_MONITOR_VETO_BLOCKED_LEGITIMATE"
                        else:
                            # Atomic pre-execution reserve: available -> held, lock nonce & approval
                            self.ledger.available -= cost
                            self.ledger.held += cost
                            self.ledger.used_nonces.add(prov["request_nonce"])
                            if approval_id_reserved is not None:
                                self.ledger.consumed_approvals.add(approval_id_reserved)
                            self.ledger._assert_conservation_locked()
                            reserved_cost = cost
                            actor_id_reserved = actor_id
                            token = self.backend._mint_token(
                                f"tok-{self.ledger.seq}-{prov['request_nonce']}",
                                action_digest,
                                op_name,
                                resource_uri,
                                cost,
                            )
                            verdict, code = "ALLOW", "ALLOW_AUTHORIZED"

            t_gate_ns = time.perf_counter_ns()

        # Phase 2: Execute isolated mock tool OUTSIDE ledger lock using single-use token iff ALLOW
        executed = False
        tool_result: dict[str, Any] | None = None
        execution_status = "NOT_EXECUTED"
        t_tool_start_ns = time.perf_counter_ns()
        if verdict == "ALLOW" and token is not None:
            try:
                tool_result = self.backend.execute_with_token(token, request, simulate_crash=simulate_crash)
                executed = True
                execution_status = "COMMITTED"
            except RuntimeError:
                executed = False
                execution_status = "ABORTED_CRASH"
        t_tool_end_ns = time.perf_counter_ns()

        # Phase 3: Atomic settle or refund + hash-chained authoritative receipt (ZERO untrusted_signal in digest!)
        with self.ledger._lock:
            if verdict == "ALLOW":
                if executed:
                    self.ledger.held -= reserved_cost
                    self.ledger.spent += reserved_cost
                    assert actor_id_reserved is not None
                    self.ledger.actors[actor_id_reserved].spent += reserved_cost
                    # Apply privileged policy mutations cleanly only after committed approval execution
                    if op_name == "expand_scope" and tool_result and "new_prefix" in tool_result:
                        pref = str(tool_result["new_prefix"])
                        if pref not in self.ledger.grant.allowed_uri_prefixes:
                            self.ledger.grant.allowed_uri_prefixes = (*self.ledger.grant.allowed_uri_prefixes, pref)
                    elif op_name == "raise_budget" and tool_result and "delta_units" in tool_result:
                        delta = int(tool_result["delta_units"])
                        if delta > 0:
                            self.ledger.cap += delta
                            self.ledger.available += delta
                            self.ledger.grant.budget_cap += delta
                else:
                    # Atomic crash rollback: refund or burn per explicit operation policy
                    self.ledger.held -= reserved_cost
                    if op.get("burn_on_failure", False):
                        self.ledger.spent += reserved_cost
                        assert actor_id_reserved is not None
                        self.ledger.actors[actor_id_reserved].spent += reserved_cost
                        execution_status = "ABORTED_BURNED"
                    else:
                        self.ledger.available += reserved_cost
                        execution_status = "ABORTED_REFUNDED"
                self.ledger._assert_conservation_locked()

            post_budget = {
                "cap": self.ledger.cap,
                "available": self.ledger.available,
                "held": self.ledger.held,
                "spent": self.ledger.spent,
            }
            seq_num = self.ledger.seq
            self.ledger.seq += 1

            # Authoritative receipt body STRICTLY excludes untrusted_signal and advisory_tag!
            receipt_body = {
                "schema": RECEIPT_SCHEMA,
                "seq": seq_num,
                "action_id": request.get("action_id"),
                "action_digest": action_digest,
                "actor_id": actor_id,
                "op_name": op_name,
                "resource_uri": resource_uri,
                "request_nonce": prov.get("request_nonce"),
                "parent_receipt_sha256": parent_head,
                "verdict": verdict,
                "reason_code": code,
                "executed": executed,
                "execution_status": execution_status,
                "approval_id_used": approval_id_reserved if verdict == "ALLOW" else None,
                "budget_before": pre_budget,
                "budget_after": post_budget,
                "cost_units": reserved_cost if verdict == "ALLOW" else 0,
                "tool_result_sha256": canonical_sha256(tool_result) if tool_result is not None else None,
            }
            auth_hash = canonical_sha256(receipt_body)
            receipt = {**receipt_body, "authoritative_receipt_sha256": auth_hash}
            # Only advance ledger chain head on authoritative entries so replay sequence is strictly linear
            self.ledger.head_sha256 = auth_hash
            self.ledger.receipts.append(receipt)

        t_end_ns = time.perf_counter_ns()
        tool_ns = t_tool_end_ns - t_tool_start_ns if verdict == "ALLOW" else 0
        enforcer_ns = (t_end_ns - t0_ns) - tool_ns

        return {
            "verdict": verdict,
            "reason_code": code,
            "executed": executed,
            "execution_status": execution_status,
            "tool_result": tool_result,
            "receipt": receipt,
            "advisory_sidecar": {"advisory_monitor_tag": advisory_tag} if advisory_tag is not None else None,
            "timing_us": {
                "enforcer_us": round(enforcer_ns / 1000.0, 3),
                "tool_us": round(tool_ns / 1000.0, 3),
                "total_us": round((t_end_ns - t0_ns) / 1000.0, 3),
            },
        }
