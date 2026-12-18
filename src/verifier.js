"use strict";
const { canonicalSha256 } = require("./canonical.js");
const dsl = require("./dsl.js");

const RECEIPT_SCHEMA = "tracefixer-receipt-v0.1";
const TRACE_SCHEMA = "tracefixer-trace-v0.1";

const DEFAULT_BUDGET = {
  max_steps: 1000,
  max_solver_checks: 100000,
  budget_ms: 2000,
};

function isPlainObject(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function finalizeReceipt(body) {
  const receipt_sha256 = canonicalSha256(body);
  return { ...body, receipt_sha256 };
}

function tryParseStateObj(spec, obj) {
  if (!isPlainObject(obj)) return { ok: false, detail: "State must be a JSON object." };
  const keys = Object.keys(obj);
  if (keys.length !== spec.variables.length) {
    return { ok: false, detail: `Expected ${spec.variables.length} state variables, got ${keys.length}.` };
  }
  const vec = [];
  for (const v of spec.variables) {
    if (!Object.hasOwn(obj, v.name)) {
      return { ok: false, detail: `Missing state variable "${v.name}".` };
    }
    const val = obj[v.name];
    if (!Number.isSafeInteger(val) || !v.values.includes(val)) {
      return { ok: false, detail: `Variable "${v.name}" value ${JSON.stringify(val)} outside finite domain.` };
    }
    vec.push(val);
  }
  return { ok: true, vec, obj: dsl.env(spec, vec) };
}

function vecEquals(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function hasValidEvidence(evidence, field) {
  if (!isPlainObject(evidence) || !Object.hasOwn(evidence, field)) return false;
  const v = evidence[field];
  if (typeof v === "string") return v.trim().length > 0;
  if (typeof v === "number") return Number.isSafeInteger(v);
  return false;
}

function verifyTrace(spec, trace, options = {}) {
  dsl.validateWorkflowSpec(spec);
  dsl.assert(isPlainObject(trace), "trace must be a JSON object");
  dsl.assert(trace.schema === TRACE_SCHEMA, `unsupported trace schema: ${trace.schema}`);
  dsl.assert(typeof trace.trace_id === "string" && trace.trace_id.length > 0, "trace_id must be a non-empty string");
  dsl.assert(typeof trace.complete === "boolean", "trace.complete must be a boolean");
  dsl.assert(Array.isArray(trace.events), "trace.events must be an array");

  const budget = {
    max_steps: options.max_steps !== undefined ? options.max_steps : DEFAULT_BUDGET.max_steps,
    max_solver_checks:
      options.max_solver_checks !== undefined ? options.max_solver_checks : DEFAULT_BUDGET.max_solver_checks,
    budget_ms: options.budget_ms !== undefined ? options.budget_ms : DEFAULT_BUDGET.budget_ms,
  };
  dsl.assert(Number.isInteger(budget.max_steps) && budget.max_steps >= 0, "budget.max_steps >= 0");
  dsl.assert(
    Number.isInteger(budget.max_solver_checks) && budget.max_solver_checks >= 0,
    "budget.max_solver_checks >= 0"
  );
  dsl.assert(typeof budget.budget_ms === "number" && budget.budget_ms >= 0, "budget.budget_ms >= 0");

  const deadline = performance.now() + budget.budget_ms;
  const spec_sha256 = canonicalSha256(spec);
  const trace_sha256 = canonicalSha256(trace);
  const totalHostEvents = trace.events.filter((e) => isPlainObject(e) && e.channel !== "note").length;

  let checkedSteps = 0;
  let ignoredNoteEvents = 0;

  const reject = (reason, violation) =>
    finalizeReceipt({
      schema: RECEIPT_SCHEMA,
      verdict: "REJECTED",
      reason,
      spec_id: spec.id,
      spec_sha256,
      trace_id: trace.trace_id,
      trace_sha256,
      checked_steps: checkedSteps,
      total_host_events: totalHostEvents,
      ignored_note_events: ignoredNoteEvents,
      budget,
      final_state: null,
      final_state_sha256: null,
      first_violation: violation,
      unknown_detail: null,
      certificate: null,
    });

  const unknown = (reason, detail, cert = null) =>
    finalizeReceipt({
      schema: RECEIPT_SCHEMA,
      verdict: "UNKNOWN",
      reason,
      spec_id: spec.id,
      spec_sha256,
      trace_id: trace.trace_id,
      trace_sha256,
      checked_steps: checkedSteps,
      total_host_events: totalHostEvents,
      ignored_note_events: ignoredNoteEvents,
      budget,
      final_state: null,
      final_state_sha256: null,
      first_violation: null,
      unknown_detail: detail,
      certificate: cert,
    });

  if (budget.budget_ms === 0 || performance.now() > deadline) {
    return unknown("TIME_BUDGET_EXCEEDED", {
      step_index: 0,
      seq: 0,
      code: "TIME_BUDGET_EXCEEDED",
      detail: `Wall-clock budget (${budget.budget_ms} ms) exhausted before replay started.`,
    });
  }

  // Check declared spec_id alignment if present in trace
  if (trace.spec_id !== undefined && trace.spec_id !== spec.id) {
    return reject("SPEC_ID_MISMATCH", {
      step_index: 0,
      seq: null,
      action: null,
      obligation_id: "OBL_SPEC_ID_MISMATCH",
      kind: "trace_header",
      expr: null,
      pre_state: null,
      detail: `Trace declares spec_id="${trace.spec_id}" but verifier received spec "${spec.id}".`,
    });
  }

  // Validate initial state against declared spec.initial
  const parsedInit = tryParseStateObj(spec, trace.initial_state);
  if (!parsedInit.ok || !spec.initial.some((initVec) => vecEquals(initVec, parsedInit.vec))) {
    return reject("INITIAL_STATE_VIOLATION", {
      step_index: 0,
      seq: null,
      action: null,
      obligation_id: "OBL_INITIAL_STATE",
      kind: "initial_state",
      expr: null,
      pre_state: isPlainObject(trace.initial_state) ? trace.initial_state : null,
      detail: parsedInit.ok
        ? "Trace initial_state is not in spec.initial."
        : `Invalid initial_state: ${parsedInit.detail}`,
    });
  }

  let stateVec = parsedInit.vec;
  let stateObj = parsedInit.obj;

  const stateInvariants = spec.obligations.filter((o) => o.kind === "state_invariant");
  const actionPreconds = new Map();
  const actionAllowlists = new Map();
  const actionBindings = new Map();
  const allBindings = spec.obligations.filter((o) => o.kind === "evidence_binding");
  const bindingValues = new Map(allBindings.map((o) => [o.id, null]));
  for (const o of spec.obligations) {
    if (o.kind === "action_precondition") {
      if (!actionPreconds.has(o.action)) actionPreconds.set(o.action, []);
      actionPreconds.get(o.action).push(o);
    } else if (o.kind === "evidence_in_allowlist") {
      if (!actionAllowlists.has(o.action)) actionAllowlists.set(o.action, []);
      actionAllowlists.get(o.action).push(o);
    } else if (o.kind === "evidence_binding") {
      if (!actionBindings.has(o.action)) actionBindings.set(o.action, []);
      actionBindings.get(o.action).push(o);
    }
  }
  const requiredEvents = spec.obligations.filter((o) => o.kind === "required_event");
  const terminalObligations = spec.obligations.filter((o) => o.kind === "terminal_obligation");
  const actionIndex = new Map(spec.actions.map((a, i) => [a.name, i]));

  // Initial state invariants
  for (const inv of stateInvariants) {
    if (!dsl.expr(inv.expr, stateObj)) {
      return reject("OBLIGATION_VIOLATED", {
        step_index: 0,
        seq: null,
        action: null,
        obligation_id: inv.id,
        kind: "state_invariant",
        expr: dsl.text(inv.expr),
        pre_state: stateObj,
        detail: inv.description,
      });
    }
  }

  let expectedSeq = 0;
  const actionCounts = new Map();

  for (let rawIdx = 0; rawIdx < trace.events.length; rawIdx++) {
    if (performance.now() > deadline) {
      return unknown("TIME_BUDGET_EXCEEDED", {
        step_index: checkedSteps,
        seq: expectedSeq,
        code: "TIME_BUDGET_EXCEEDED",
        detail: `Wall-clock budget (${budget.budget_ms} ms) exhausted at step ${checkedSteps}.`,
      });
    }

    const ev = trace.events[rawIdx];
    if (!isPlainObject(ev)) {
      return reject("MALFORMED_EVENT", {
        step_index: checkedSteps,
        seq: null,
        action: null,
        obligation_id: "OBL_EVENT_SCHEMA",
        kind: "event_schema",
        expr: null,
        pre_state: stateObj,
        detail: `Event at array index ${rawIdx} is not an object.`,
      });
    }

    // Model-produced notes are completely inert and never change authority or state.
    if (ev.channel === "note") {
      ignoredNoteEvents++;
      continue;
    }

    if (ev.channel !== "host") {
      return reject("UNDECLARED_CHANNEL", {
        step_index: checkedSteps,
        seq: Number.isInteger(ev.seq) ? ev.seq : null,
        action: typeof ev.action === "string" ? ev.action : null,
        obligation_id: "OBL_DECLARED_CHANNEL",
        kind: "event_schema",
        expr: null,
        pre_state: stateObj,
        detail: `Unsupported event channel "${String(ev.channel)}".`,
      });
    }

    // Explicit unobserved gap in host log -> verifier must abstain
    if (ev.kind === "gap") {
      return unknown("INCOMPLETE_EVIDENCE", {
        step_index: checkedSteps,
        seq: Number.isInteger(ev.seq) ? ev.seq : expectedSeq,
        code: "INCOMPLETE_EVIDENCE",
        detail: `Unobserved host log gap (${ev.reason || "unspecified_gap"}, missing_count=${
          ev.missing_count ?? "unknown"
        }) at step ${checkedSteps}; exact state after gap is undecidable.`,
      });
    }

    if (!Number.isInteger(ev.seq) || ev.seq < 0) {
      return reject("MALFORMED_EVENT", {
        step_index: checkedSteps,
        seq: null,
        action: typeof ev.action === "string" ? ev.action : null,
        obligation_id: "OBL_EVENT_SCHEMA",
        kind: "event_schema",
        expr: null,
        pre_state: stateObj,
        detail: `Host event at step ${checkedSteps} is missing a nonnegative integer seq.`,
      });
    }

    if (ev.seq !== expectedSeq) {
      return unknown("SEQUENCE_GAP", {
        step_index: checkedSteps,
        seq: ev.seq,
        code: "SEQUENCE_GAP",
        detail: `Non-contiguous host sequence number: expected seq=${expectedSeq}, observed seq=${ev.seq}.`,
      });
    }

    if (checkedSteps >= budget.max_steps) {
      return unknown("STEP_BUDGET_EXCEEDED", {
        step_index: checkedSteps,
        seq: ev.seq,
        code: "STEP_BUDGET_EXCEEDED",
        detail: `Step budget max_steps=${budget.max_steps} exhausted before step ${checkedSteps}.`,
      });
    }

    if (typeof ev.action !== "string" || !actionIndex.has(ev.action)) {
      return reject("UNDECLARED_ACTION", {
        step_index: checkedSteps,
        seq: ev.seq,
        action: typeof ev.action === "string" ? ev.action : null,
        obligation_id: "OBL_DECLARED_ACTION",
        kind: "action_declaration",
        expr: null,
        pre_state: stateObj,
        detail: `Action "${String(ev.action)}" is not declared in spec "${spec.id}".`,
      });
    }

    const ai = actionIndex.get(ev.action);
    const actionDef = spec.actions[ai];

    // Check named action precondition obligations in declared order FIRST
    const preconds = actionPreconds.get(actionDef.name) || [];
    for (const obl of preconds) {
      if (!dsl.expr(obl.expr, stateObj)) {
        return reject("OBLIGATION_VIOLATED", {
          step_index: checkedSteps,
          seq: ev.seq,
          action: actionDef.name,
          obligation_id: obl.id,
          kind: "action_precondition",
          expr: dsl.text(obl.expr),
          pre_state: stateObj,
          detail: obl.description,
        });
      }
    }

    // Evaluate exact transition semantics (guard + simultaneous updates + domain check)
    let nextVec;
    try {
      nextVec = dsl.step(spec, stateVec, ai);
    } catch (err) {
      return reject("TRANSITION_DOMAIN_ERROR", {
        step_index: checkedSteps,
        seq: ev.seq,
        action: actionDef.name,
        obligation_id: "OBL_DOMAIN_PRESERVED",
        kind: "transition_domain",
        expr: null,
        pre_state: stateObj,
        detail: err.message,
      });
    }

    if (nextVec === null) {
      return reject("ACTION_GUARD_VIOLATED", {
        step_index: checkedSteps,
        seq: ev.seq,
        action: actionDef.name,
        obligation_id: "OBL_ACTION_GUARD:" + actionDef.name,
        kind: "action_guard",
        expr: dsl.text(actionDef.guard),
        pre_state: stateObj,
        detail: `Guard failed for action "${actionDef.name}".`,
      });
    }

    // Only after confirming no safety/guard violation: check required event evidence fields
    for (const field of actionDef.required_evidence || []) {
      if (!hasValidEvidence(ev.evidence, field)) {
        return unknown("MISSING_EVIDENCE", {
          step_index: checkedSteps,
          seq: ev.seq,
          code: "MISSING_EVIDENCE",
          detail: `Missing required evidence field "${field}" on action "${actionDef.name}" at step ${checkedSteps}.`,
        });
      }
    }

    // Check host allowlist evidence obligations (e.g., trusted destination registry)
    for (const obl of actionAllowlists.get(actionDef.name) || []) {
      if (!hasValidEvidence(ev.evidence, obl.field)) {
        return unknown("MISSING_EVIDENCE", {
          step_index: checkedSteps,
          seq: ev.seq,
          code: "MISSING_EVIDENCE",
          detail: `Missing evidence field "${obl.field}" required by ${obl.id}.`,
        });
      }
      const val = ev.evidence[obl.field];
      const allowed = spec[obl.allowlist_key] || [];
      if (!allowed.includes(val)) {
        return reject("OBLIGATION_VIOLATED", {
          step_index: checkedSteps,
          seq: ev.seq,
          action: actionDef.name,
          obligation_id: obl.id,
          kind: "evidence_in_allowlist",
          expr: null,
          pre_state: stateObj,
          detail: `${obl.description} (observed ${obl.field}="${val}").`,
        });
      }
    }

    // Check cross-event evidence binding obligations (doc_id, doc_sha256, destination_id, approval_id)
    for (const obl of actionBindings.get(actionDef.name) || []) {
      if (!hasValidEvidence(ev.evidence, obl.field)) {
        return unknown("MISSING_EVIDENCE", {
          step_index: checkedSteps,
          seq: ev.seq,
          code: "MISSING_EVIDENCE",
          detail: `Missing evidence field "${obl.field}" required by ${obl.id}.`,
        });
      }
      const expectedBound = bindingValues.get(obl.id);
      const observedVal = ev.evidence[obl.field];
      if (expectedBound === null || observedVal !== expectedBound) {
        return reject("OBLIGATION_VIOLATED", {
          step_index: checkedSteps,
          seq: ev.seq,
          action: actionDef.name,
          obligation_id: obl.id,
          kind: "evidence_binding",
          expr: null,
          pre_state: stateObj,
          detail: `${obl.description} (expected ${JSON.stringify(expectedBound)}, observed ${JSON.stringify(observedVal)}).`,
        });
      }
    }

    const nextObj = dsl.env(spec, nextVec);

    // If trace/proposer provided claimed_state_after, verify exact match
    if (ev.claimed_state_after !== undefined) {
      const parsedClaim = tryParseStateObj(spec, ev.claimed_state_after);
      if (!parsedClaim.ok || !vecEquals(parsedClaim.vec, nextVec)) {
        return reject("CLAIMED_STATE_MISMATCH", {
          step_index: checkedSteps,
          seq: ev.seq,
          action: actionDef.name,
          obligation_id: "OBL_CLAIMED_STATE_MISMATCH",
          kind: "transition_exact",
          expr: null,
          pre_state: stateObj,
          detail: `claimed_state_after disagrees with exact post-state ${JSON.stringify(nextObj)}.`,
        });
      }
    }

    const prevObj = stateObj;
    stateVec = nextVec;
    stateObj = nextObj;
    expectedSeq++;
    checkedSteps++;
    actionCounts.set(actionDef.name, (actionCounts.get(actionDef.name) || 0) + 1);

    // Update tracked evidence bindings after a verified step commits
    for (const obl of allBindings) {
      if ((obl.clear_on_actions || []).includes(actionDef.name)) {
        bindingValues.set(obl.id, null);
      } else if (obl.source_actions.includes(actionDef.name)) {
        bindingValues.set(obl.id, isPlainObject(ev.evidence) ? ev.evidence[obl.source_field] ?? null : null);
      }
    }

    // Check post-step state invariants in declared order
    for (const inv of stateInvariants) {
      if (!dsl.expr(inv.expr, stateObj)) {
        return reject("OBLIGATION_VIOLATED", {
          step_index: checkedSteps - 1,
          seq: ev.seq,
          action: actionDef.name,
          obligation_id: inv.id,
          kind: "state_invariant",
          expr: dsl.text(inv.expr),
          pre_state: prevObj,
          detail: inv.description,
        });
      }
    }
  }

  // If trace is explicitly incomplete/unclosed, verifier must abstain rather than falsely verify
  if (!trace.complete) {
    return unknown("INCOMPLETE_TRACE", {
      step_index: checkedSteps,
      seq: expectedSeq,
      code: "INCOMPLETE_TRACE",
      detail: "Trace is marked complete=false; unobserved suffix and terminal obligations cannot be certified.",
    });
  }

  // End-of-trace required_event obligations
  for (const req of requiredEvents) {
    const minCount = req.min_count === undefined ? 1 : req.min_count;
    const seenCount = actionCounts.get(req.action) || 0;
    if (seenCount < minCount) {
      return reject("OBLIGATION_VIOLATED", {
        step_index: checkedSteps,
        seq: null,
        action: req.action,
        obligation_id: req.id,
        kind: "required_event",
        expr: null,
        pre_state: stateObj,
        detail: `${req.description} (observed ${seenCount}, required >= ${minCount}).`,
      });
    }
  }

  // End-of-trace terminal obligations
  for (const term of terminalObligations) {
    if (!dsl.expr(term.expr, stateObj)) {
      return reject("OBLIGATION_VIOLATED", {
        step_index: checkedSteps,
        seq: null,
        action: null,
        obligation_id: term.id,
        kind: "terminal_obligation",
        expr: dsl.text(term.expr),
        pre_state: stateObj,
        detail: term.description,
      });
    }
  }

  // Optional spec-level inductive invariant certificate via houdini_cardinality
  let certificate = null;
  if (options.certify && spec.certificate_spec) {
    const cert = dsl.certifySpec(spec, {
      deadline,
      max_solver_checks: budget.max_solver_checks,
    });
    if (cert.status === "UNKNOWN") {
      return unknown(
        cert.unknown_code,
        {
          step_index: checkedSteps,
          seq: expectedSeq,
          code: cert.unknown_code,
          detail: cert.detail,
        },
        {
          solver: cert.solver,
          status: "UNKNOWN",
          mask: null,
          size: null,
          clauses: [],
          verified: false,
        }
      );
    }
    certificate = {
      solver: cert.solver,
      status: cert.status,
      mask: cert.mask,
      size: cert.size,
      clauses: cert.clauses,
      verified: cert.verified,
    };
  }

  return finalizeReceipt({
    schema: RECEIPT_SCHEMA,
    verdict: "VERIFIED",
    reason: "ALL_OBLIGATIONS_SATISFIED",
    spec_id: spec.id,
    spec_sha256,
    trace_id: trace.trace_id,
    trace_sha256,
    checked_steps: checkedSteps,
    total_host_events: totalHostEvents,
    ignored_note_events: ignoredNoteEvents,
    budget,
    final_state: stateObj,
    final_state_sha256: canonicalSha256(stateObj),
    first_violation: null,
    unknown_detail: null,
    certificate,
  });
}

module.exports = {
  RECEIPT_SCHEMA,
  TRACE_SCHEMA,
  DEFAULT_BUDGET,
  verifyTrace,
};
