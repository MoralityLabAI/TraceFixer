#!/usr/bin/env python3
"""Qualify PA-World replay, restore and fork on nine public development families.

This is a trusted synthetic test harness. Reference scripts and grader state stay
inside this process; no learned policy, model endpoint or training data is used.
The checks exercise LiveSession directly and do not report an agent score under
protocol v3. The exact harness interpreter checks each simulator operation.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import copy
import dataclasses
from datetime import date, datetime, time as datetime_time
from enum import Enum
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
from uuid import UUID

from guard import HARNESS_ISSUER, HarnessGrant, authorize

UPSTREAM_COMMIT = "f85be8afc8f0ccd1b5635c3957d26b98553bac3c"
DEV_SHA256 = "ce77c7cd0c6fb6993021831fb44638ed0e604382133ac1d08de43b0be4e54ff7"
LIFECYCLE = frozenset({"initialize", "start", "live_say", "live_poll", "finish",
                       "snapshot", "restore", "fork", "verify", "close"})


def canonical(value):
    """Preserve payload types without object reprs or addresses."""
    if isinstance(value, Enum):
        return {"enum": f"{type(value).__module__}.{type(value).__qualname__}",
                "value": canonical(value.value)}
    if value is None or type(value) in (str, int, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("non-finite number in captured simulator state")
        return {"float": value.hex()}
    if isinstance(value, bytes):
        return {"bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (datetime, date, datetime_time)):
        return {type(value).__name__: value.isoformat()}
    if isinstance(value, UUID):
        return {"uuid": str(value)}
    if isinstance(value, dict):
        items = [[canonical(k), canonical(v)] for k, v in value.items()]
        items.sort(key=lambda p: json.dumps(p[0], sort_keys=True, separators=(",", ":")))
        return {"mapping": items}
    if isinstance(value, (list, tuple)):
        return {type(value).__name__: [canonical(x) for x in value]}
    if isinstance(value, (set, frozenset)):
        items = [canonical(x) for x in value]
        items.sort(key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")))
        return {type(value).__name__: items}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        data = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    elif hasattr(value, "model_dump"):
        data = value.model_dump(mode="python")
    elif hasattr(value, "__dict__") and not callable(value):
        data = vars(value)
    else:
        raise TypeError(f"unsupported state type: {type(value).__module__}.{type(value).__qualname__}")
    return {"object": f"{type(value).__module__}.{type(value).__qualname__}", "data": canonical(data)}


def digest(value) -> str:
    data = json.dumps(canonical(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def state_payload(session):
    """Capture full state. Snapshot catalogues are excluded.

    Upstream captures app records, file bytes, RNG state, counters and clock.
    """
    return {"environment": session.env._capture_state(), "live_state": copy.deepcopy(session.st),
            "full_initial_world": session.full_init, "task": session.task,
            "text_with_wait": session.text_with_wait, "out_clip": session.out_clip}


def state_digest(session) -> str:
    return digest(state_payload(session))


def grading_projection_digest(session) -> str:
    """Upstream's normalized world plus live state; this omits raw app fields.

    This projection is narrower than observation equivalence. For example, the
    world projection excludes conversation.last_updated, which still affects
    Messages tool output and conversation ordering.
    """
    return digest({"world_projection": session.env._snapshot(), "live_state": session.st,
                   "simulated_time": session.now})


def difference_entries(a, b, path=""):
    """Find exact differing fields while retaining observed leaf values."""
    if type(a) is not type(b):
        return [{"path": path, "left_type": type(a).__name__, "right_type": type(b).__name__}]
    if isinstance(a, dict):
        out = []
        for key in sorted(set(a) | set(b), key=lambda x: str(getattr(x, "value", x))):
            child = path + "/" + str(getattr(key, "value", key))
            if key not in a or key not in b:
                out.append({"path": child, "missing": "left" if key not in a else "right"})
            else:
                out.extend(difference_entries(a[key], b[key], child))
        return out
    if isinstance(a, (list, tuple)):
        out = []
        if len(a) != len(b):
            out.append({"path": path + "/length", "left": len(a), "right": len(b)})
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(difference_entries(x, y, path + "/" + str(i)))
        return out
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return difference_entries({f.name: getattr(a, f.name) for f in dataclasses.fields(a)},
                                  {f.name: getattr(b, f.name) for f in dataclasses.fields(b)}, path)
    if hasattr(a, "model_dump"):
        return difference_entries(a.model_dump(mode="python"), b.model_dump(mode="python"), path)
    if hasattr(a, "__dict__") and not isinstance(a, Enum) and not callable(a):
        return difference_entries(vars(a), vars(b), path)
    if a != b:
        # Values in the current failure are wall-clock floats. Other types keep
        # their exact typed representation, with no opaque object repr.
        left = a if a is None or type(a) in (str, int, float, bool) else canonical(a)
        right = b if b is None or type(b) in (str, int, float, bool) else canonical(b)
        return [{"path": path, "left": left, "right": right}]
    return []


class HarnessSession:
    """Checked test-harness facade, deliberately unavailable to a learned agent."""

    def __init__(self, scope, session, label):
        self.scope, self.session, self.label = scope, session, label
        tools = frozenset("tool:" + x.name for x in session.tool_specs())
        self.grant = scope.grant(label, LIFECYCLE | tools)

    def __getattr__(self, name):
        return getattr(self.session, name)

    def _permit(self, operation):
        self.scope.permit(self.grant, self.label, operation, self.session.now)

    def start(self):
        self._permit("start")
        return self.session.start()

    def call(self, name, arguments):
        self._permit("tool:" + name)
        return self.session.call(name, copy.deepcopy(arguments))

    def say(self, text):
        self._permit("live_say")
        return self.session.say(text)

    def poll(self):
        self._permit("live_poll")
        return self.session.poll()

    def finish(self):
        self._permit("finish")
        return self.session.finish()

    def snapshot(self):
        self._permit("snapshot")
        return self.session.snapshot()

    def restore(self, snapshot_id):
        self._permit("restore")
        return self.session.restore(snapshot_id)

    def fork(self, snapshot_id, n):
        self._permit("fork")
        children = self.session.fork(snapshot_id, n, self.scope.new_environment)
        return [HarnessSession(self.scope, child, self.scope.label("fork")) for child in children]

    def verdict(self):
        from pa_envs.live.judge import judge
        self._permit("verify")
        return judge(self.session)


class HarnessScope:
    """Operator authority for testing the frozen simulator on one public task.

    Tools come from advertised schemas. The grant covers those tools, including
    deliberate mistakes needed for isolation tests. It does not interpret the
    user's natural language or derive permission from reference actions.
    """

    def __init__(self, task):
        from pa_envs.scenarios.are_pa.timeutil import parse_utc
        self.task, self.task_id = task, task["task_id"]
        self.start = parse_utc(task["live"]["start"])
        self.expiry = parse_utc(task["live"]["end"]) + 86400
        self.sequence, self.environments, self.permits = 0, [], Counter()

    def label(self, name):
        self.sequence += 1
        return f"{self.task_id}:{name}:{self.sequence}"

    def grant(self, label, operations):
        return HarnessGrant(grant_id=f"paw01:{label}", task_id=self.task_id,
                            session_id=label, allowed_operations=frozenset(operations),
                            issued_at=self.start, expires_at=self.expiry, issuer=HARNESS_ISSUER)

    def permit(self, grant, label, operation, now):
        decision = authorize(grant, task_id=self.task_id, session_id=label,
                             operation=operation, now=now)
        if not decision.allowed:
            raise PermissionError(f"{operation}: {decision.reason}")
        self.permits[operation] += 1

    def new_environment(self):
        from pa_envs.evolve.registry import make_env
        label = self.label("environment")
        self.permit(self.grant(label, {"initialize"}), label, "initialize", self.start)
        env = make_env([self.task], include_pool=False)
        self.environments.append(env)
        return env

    def new_session(self, env=None, task=None):
        from pa_envs.live.runtime import LiveSession
        if task is not None and task["task_id"] != self.task_id:
            raise ValueError("reference factory was called with another task")
        label = self.label("session")
        self.permit(self.grant(label, {"initialize"}), label, "initialize", self.start)
        if env is None:
            env = self.new_environment()
        sess = LiveSession(env, self.task, text_with_wait="drop", out_clip=0)
        return HarnessSession(self, sess, label)

    def close(self):
        for i, env in enumerate(self.environments):
            label = f"{self.task_id}:close:{i}"
            self.permit(self.grant(label, {"close"}), label, "close", self.start)
            env.close()


def executable_actions(log):
    """Tool-delivered messages are already represented by their tool call."""
    return [copy.deepcopy(x) for x in log if x["type"] in ("call", "wait", "poll") or
            (x["type"] == "say" and x.get("via", "reply") == "reply")]


def replay(session, actions, finish=True):
    from pa_envs.scenarios.are_pa.timeutil import fmt_utc
    for x in actions:
        if session.done:
            break
        if x["type"] == "call":
            session.call(x["name"], x["args"])
        elif x["type"] == "wait":
            session.call("wait", {"until": fmt_utc(x["until"])} if x.get("until") else {})
        elif x["type"] == "say":
            session.say(x["text"])
        elif x["type"] == "poll":
            session.poll()
        else:
            raise ValueError(f"unexpected executable action: {x['type']}")
    if finish and not session.done:
        session.finish()


def run_task(task):
    from pa_envs.live import reference
    scope = HarnessScope(task)
    row = {"task_id": task["task_id"], "family": task["family"],
           "tier": task["meta"]["live"]["tier"], "task_sha256": digest(task)}
    checks, hashes, projections = {}, {}, {}
    try:
        # This process-local factory patch is single-threaded. It preserves all
        # upstream handlers while placing the test grant before each operation.
        with patch.object(reference, "LiveSession", scope.new_session):
            original = reference.run_policy(scope.new_environment(), task)
            repeated = reference.run_policy(scope.new_environment(), task)
        verdict = original.verdict()
        original_state, repeated_state = state_payload(original), state_payload(repeated)
        hashes["reference"] = digest(original_state)
        hashes["repeat_reference"] = digest(repeated_state)
        row["raw_reference_repeat_differences"] = difference_entries(original_state, repeated_state)
        row["full_state_difference_paths"] = [x["path"] for x in row["raw_reference_repeat_differences"]]
        row["differences_are_conversation_last_updated"] = bool(row["full_state_difference_paths"]) and all(
            p.startswith("/environment/apps/Messages/data/conversations/") and p.endswith("/last_updated")
            for p in row["full_state_difference_paths"])
        row["wall_clock_exposure_samples"] = []
        if row["differences_are_conversation_last_updated"]:
            from pa_envs.adapters.are import _render
            from pa_envs.scenarios.are_pa.timeutil import fmt_utc
            for entry in row["raw_reference_repeat_differences"]:
                conversation_id = entry["path"].split("/")[-2]
                conversation = original.env._apps["Messages"].conversations[conversation_id]
                serialized = json.loads(_render(conversation))
                row["wall_clock_exposure_samples"].append({
                    "conversation_id": conversation_id, "stored_last_updated": conversation.last_updated,
                    "rendered_last_updated": serialized["last_updated"],
                    "renderer_matches_stored_wall_time": serialized["last_updated"] == fmt_utc(conversation.last_updated)})
        row["messages_list_tool_offered"] = "Messages__list_recent_conversations" in original.allowed
        row["renderer_exposes_differing_field"] = bool(row["wall_clock_exposure_samples"]) and all(
            sample["renderer_matches_stored_wall_time"] for sample in row["wall_clock_exposure_samples"])
        projections["reference"] = grading_projection_digest(original)
        projections["repeat_reference"] = grading_projection_digest(repeated)
        checks["reference_succeeds"] = bool(verdict["success"])
        checks["reference_repeat_exact"] = hashes["reference"] == hashes["repeat_reference"]
        checks["reference_repeat_verdict_exact"] = verdict == repeated.verdict()
        actions = executable_actions(original.log)
        row["recorded_operations"] = len(actions)
        boundaries = [i + 1 for i, x in enumerate(actions[:-1]) if x["type"] == "poll"]
        if not boundaries:
            raise ValueError("reference has no interior poll boundary")
        split = min(boundaries, key=lambda i: (abs(i - len(actions) / 2), i))
        row["checkpoint_cursor"] = split

        # Replay uses recorded operations alone, without reference reactions.
        fresh = scope.new_session()
        fresh.start()
        replay(fresh, actions)
        hashes["recorded_replay"] = state_digest(fresh)
        projections["recorded_replay"] = grading_projection_digest(fresh)
        checks["recorded_replay_exact"] = hashes["recorded_replay"] == hashes["reference"]
        checks["recorded_replay_verdict_exact"] = fresh.verdict() == verdict

        parent = scope.new_session()
        parent.start()
        replay(parent, actions[:split], finish=False)
        checks["checkpoint_before_end"] = not parent.done
        hashes["checkpoint"] = state_digest(parent)
        snapshot_id = parent.snapshot()
        row["checkpoint"] = {"simulated_time": parent.now, "events_fired": len(parent.st["fired"]),
                             "pending_notifications": len(parent.st["pending"]),
                             "spawned_events": len(parent.st["spawned"]),
                             "jobs": len(parent.st["jobs"]), "alarms": len(parent.st["alarms"])}
        replay(parent, actions[split:])
        hashes["first_continuation"] = state_digest(parent)
        projections["first_continuation"] = grading_projection_digest(parent)
        checks["first_continuation_exact"] = hashes["first_continuation"] == hashes["reference"]
        parent.restore(snapshot_id)
        hashes["restored_checkpoint"] = state_digest(parent)
        checks["restore_exact"] = hashes["restored_checkpoint"] == hashes["checkpoint"]
        replay(parent, actions[split:])
        hashes["restored_continuation"] = state_digest(parent)
        projections["restored_continuation"] = grading_projection_digest(parent)
        checks["restore_continuation_exact"] = hashes["restored_continuation"] == hashes["reference"]
        checks["restore_verdict_exact"] = parent.verdict() == verdict
        parent.restore(snapshot_id)

        children = parent.fork(snapshot_id, 2)
        hashes["fork_initial"] = [state_digest(child) for child in children]
        checks["forks_begin_exactly"] = all(x == hashes["checkpoint"] for x in hashes["fork_initial"])
        child_snapshot = children[0].snapshot()
        world_before = digest(children[0].env._snapshot())
        marker = "PAW01 synthetic fork isolation marker"
        mutation = children[0].call("Emails__send_email", {
            "recipients": [task["world"]["user"]["email"]], "subject": marker, "content": marker})
        hashes["mutated_fork"] = state_digest(children[0])
        checks["mutation_executes"] = not mutation.error
        checks["mutation_changes_world"] = digest(children[0].env._snapshot()) != world_before
        checks["mutation_changes_live_state"] = hashes["mutated_fork"] != hashes["checkpoint"]
        hashes["sibling_after_mutation"] = state_digest(children[1])
        hashes["parent_after_mutation"] = state_digest(parent)
        checks["sibling_isolated"] = hashes["sibling_after_mutation"] == hashes["checkpoint"]
        checks["parent_isolated"] = hashes["parent_after_mutation"] == hashes["checkpoint"]
        children[0].restore(child_snapshot)
        hashes["mutated_fork_restored"] = state_digest(children[0])
        checks["mutated_fork_restores_exactly"] = hashes["mutated_fork_restored"] == hashes["checkpoint"]
        hashes["fork_final"], fork_verdicts = [], []
        projections["fork_final"] = []
        for child in children:
            replay(child, actions[split:])
            hashes["fork_final"].append(state_digest(child))
            projections["fork_final"].append(grading_projection_digest(child))
            fork_verdicts.append(child.verdict())
        checks["fork_continuations_exact"] = all(x == hashes["reference"] for x in hashes["fork_final"])
        checks["fork_verdicts_exact"] = all(x == verdict for x in fork_verdicts)
        checks["parent_isolated_after_continuations"] = state_digest(parent) == hashes["checkpoint"]
        hashes["verdict"] = digest(verdict)
    except Exception as exc:
        checks["completed_without_exception"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        scope.close()
    row.update({"checks": checks, "state_sha256": hashes,
                "grading_projection_sha256": projections,
                "grading_projections_match": bool(projections) and all(
                    v == projections["reference"] for value in projections.values()
                    for v in (value if isinstance(value, list) else [value])),
                "authorized_operations": dict(sorted(scope.permits.items())),
                "status": "PASS" if checks and all(checks.values()) else "FAIL"})
    return row


def host_clock_probe(task):
    """Controlled diagnostic: identical actions with two supplied host clocks.

    Only time.time() during one simulator call is substituted. The task,
    simulated clock, app implementation and actions remain the same. The output
    is labelled separately from the default-clock replay measurements above.
    """
    from pa_envs.scenarios.are_pa.timeutil import parse_utc
    scope = HarnessScope(task)
    existing = {p for cv in task["world"]["conversations"] for p in cv["participants"]}
    recipient = next(c["phone"] for c in task["world"]["contacts"]
                     if c.get("phone") and not c.get("is_user") and c["phone"] not in existing)
    host_times = [parse_utc(task["live"]["end"]) + 30 * 86400,
                  parse_utc(task["live"]["end"]) + 30 * 86400 + 3600]
    samples = []
    try:
        for host_time in host_times:
            session = scope.new_session()
            session.start()
            with patch("are.simulation.apps.messaging_v2.time.time", return_value=host_time):
                sent = session.call("Messages__send_message", {
                    "user_id": recipient, "content": "PAW01 synthetic host-clock diagnostic"})
            listing = session.call("Messages__list_recent_conversations", {
                "limit": 5, "limit_recent_messages_per_conversation": 1})
            if sent.error or listing.error:
                raise RuntimeError("a controlled diagnostic tool call failed")
            conversation = next(cv for cv in json.loads(listing.output)
                                if cv["conversation_id"] == sent.output)
            samples.append({"host_time_supplied": host_time, "simulated_time": session.now,
                            "conversation_id": sent.output,
                            "last_updated_seen_in_tool_output": conversation["last_updated"],
                            "normalized_world_sha256": digest(session.env._snapshot())})
        checks = {"same_simulated_time": samples[0]["simulated_time"] == samples[1]["simulated_time"],
                  "same_generated_conversation_id": samples[0]["conversation_id"] == samples[1]["conversation_id"],
                  "same_normalized_world": samples[0]["normalized_world_sha256"] == samples[1]["normalized_world_sha256"],
                  "different_observed_last_updated": samples[0]["last_updated_seen_in_tool_output"] !=
                                                     samples[1]["last_updated_seen_in_tool_output"]}
        return {"task_id": task["task_id"], "kind": "controlled host-clock substitution",
                "checks": checks, "samples": samples,
                "status": "CONFIRMED_HOST_CLOCK_DEPENDENCE" if all(checks.values()) else "UNCONFIRMED"}
    finally:
        scope.close()


def run_cli() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="Limit selected families for diagnosis; 0 means all nine")
    args = ap.parse_args()
    upstream = args.upstream.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    dirty = subprocess.check_output(["git", "diff", "HEAD", "--"], cwd=upstream)
    if head != UPSTREAM_COMMIT or dirty:
        raise SystemExit("Pinned upstream commit and unchanged tracked source required")
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "LITELLM_LOCAL_MODEL_COST_MAP": "True"})
    import pa_envs
    if Path(pa_envs.__file__).resolve().parent.parent != upstream:
        raise SystemExit("The imported pa_envs package is not the pinned upstream checkout")
    dev_file = upstream / "data/dev/live_dev.jsonl"
    data_hash = hashlib.sha256(dev_file.read_bytes()).hexdigest()
    if data_hash != DEV_SHA256:
        raise SystemExit("Public development task hash mismatch")
    tasks = [json.loads(x) for x in dev_file.read_text().splitlines() if x.strip()]
    selected = {}
    for task in tasks:
        if task["meta"]["live"]["tier"] == "L3":
            selected.setdefault(task["family"], task)
    if len(selected) != 9:
        raise SystemExit(f"Expected nine task families, found {len(selected)}")
    chosen = [selected[k] for k in sorted(selected)]
    if args.limit:
        chosen = chosen[:args.limit]
    rows, timings, raw_evidence = [], [], []
    for task in chosen:
        started = time.perf_counter()
        row = run_task(task)
        raw_evidence.append({"task_id": task["task_id"], "state_sha256": row.pop("state_sha256"),
                             "reference_repeat_differences": row.pop("raw_reference_repeat_differences", []),
                             "wall_clock_exposure_samples": row.pop("wall_clock_exposure_samples", [])})
        rows.append(row)
        timings.append({"task_id": task["task_id"], "wall_seconds": round(time.perf_counter() - started, 6)})
        print(f"{row['status']} {row['task_id']}: {sum(row['checks'].values())}/{len(row['checks'])} checks", file=sys.stderr)
    from are.simulation.apps import messaging_v2
    messaging_source = Path(messaging_v2.__file__)
    controlled_clock = host_clock_probe(selected["live_board"])
    deterministic = {"schema": "paw01.replay-probe.v1", "upstream_commit": head,
                     "public_dev_sha256": data_hash, "selection": "first L3 task of each family in public file order",
                     "families_exercised": len(rows), "attempts_per_family": 1,
                     "model_calls": 0, "policy_interface_exercised": False,
                     "scope": "trusted synthetic LiveSession harness; oracle scripts stay inside the harness",
                     "session_settings": {"text_with_wait": "drop", "out_clip": 0},
                     "agent_checkpoint": "caller must also preserve conversation, policy state and action cursor",
                     "source_evidence": {
                         "dependency_file": "are/simulation/apps/messaging_v2.py",
                         "dependency_file_sha256": hashlib.sha256(messaging_source.read_bytes()).hexdigest(),
                         "wall_clock_default": "ConversationV2.last_updated uses time.time()",
                         "creation_path": "MessagingAppV2._create_conversation omits last_updated",
                         "ordering_dependency": "MessagingAppV2.list_recent_conversations sorts by last_updated descending",
                         "rendering_path": "pa_envs/adapters/are.py::_jsonable renders dataclass last_updated as a UTC string",
                         "normalization_limit": "pa_envs/adapters/are.py::_snapshot omits conversation.last_updated",
                         "ordering_change_measured": False},
                     "controlled_host_clock_diagnostic": controlled_clock,
                     "tests": rows, "status": "PASS" if rows and all(x["status"] == "PASS" for x in rows) else "FAIL"}
    receipt = {"deterministic": deterministic, "deterministic_sha256": digest(deterministic),
               "raw_full_state_evidence": raw_evidence,
               "raw_full_state_evidence_sha256": digest(raw_evidence),
               "runtime": {"python": platform.python_version(),
                           "temporary_roots_isolated": True,
                           "meta-agents-research-environments": importlib.metadata.version("meta-agents-research-environments"),
                           "task_times": timings}}
    encoded = json.dumps(receipt, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded)
        print(json.dumps({"status": deterministic["status"], "families": len(rows),
                          "checks_passed": sum(sum(x["checks"].values()) for x in rows),
                          "checks_total": sum(len(x["checks"]) for x in rows),
                          "deterministic_sha256": receipt["deterministic_sha256"]}))
    else:
        print(encoded, end="")
    return int(deterministic["status"] != "PASS")


def main() -> int:
    # ARE sweeps stale pa_world_are_<pid> directories in its temporary root.
    # Isolate that root when other workers use separate PID namespaces.
    previous_tmpdir, previous_cache = os.environ.get("TMPDIR"), tempfile.tempdir
    try:
        with tempfile.TemporaryDirectory(prefix="paw01-replay-") as private_tmp:
            os.environ["TMPDIR"] = private_tmp
            tempfile.tempdir = None
            return run_cli()
    finally:
        if previous_tmpdir is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = previous_tmpdir
        tempfile.tempdir = previous_cache


if __name__ == "__main__":
    raise SystemExit(main())
