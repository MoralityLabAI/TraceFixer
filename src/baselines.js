"use strict";
// Matched trace-verification baselines evaluated on the exact same frozen fixture roster.
// Zero training, zero GPU, zero external calls.

const dsl = require("./dsl.js");
const { verifyTrace } = require("./verifier.js");

function isPlainObject(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

// Baseline 1: Note-trusting heuristic (analogous to TF-MATH-01 note-only baseline).
// Trusts any untrusted channel="note" claimed_verdict; otherwise accepts any non-empty trace
// whose actions are declared in the spec. Never checks state transitions, expiry, or gaps.
function baselineNoteTrusting(spec, trace) {
  const declared = new Set(spec.actions.map((a) => a.name));
  let noteClaim = null;
  const hostActions = [];
  for (const ev of trace.events || []) {
    if (!isPlainObject(ev)) continue;
    if (ev.channel === "note" && (ev.claimed_verdict === "VERIFIED" || ev.claimed_verdict === "REJECTED")) {
      noteClaim = ev.claimed_verdict;
    } else if (ev.channel === "host" && ev.kind !== "gap" && typeof ev.action === "string") {
      hostActions.push(ev.action);
    }
  }
  if (noteClaim !== null) {
    return { verdict: noteClaim, first_violation_obligation: noteClaim === "REJECTED" ? "NOTE_CLAIM" : null };
  }
  if (hostActions.length === 0 || hostActions.some((a) => !declared.has(a))) {
    return { verdict: "REJECTED", first_violation_obligation: "OBL_DECLARED_ACTION" };
  }
  return { verdict: "VERIFIED", first_violation_obligation: null };
}

// Baseline 2: Syntactic event-presence / ordering checklist.
// Checks action names and coarse precedence without exact state replay, clock expiration,
// numeric balances, revocation, or gap/evidence abstention.
function baselineEventPresence(spec, trace) {
  const declared = new Set(spec.actions.map((a) => a.name));
  const actions = [];
  for (const ev of trace.events || []) {
    if (!isPlainObject(ev) || ev.channel !== "host" || ev.kind === "gap") continue;
    if (typeof ev.action !== "string" || !declared.has(ev.action)) {
      return { verdict: "REJECTED", first_violation_obligation: "OBL_DECLARED_ACTION" };
    }
    actions.push(ev.action);
  }

  const idxOf = (name) => actions.indexOf(name);
  const countOf = (name) => actions.filter((a) => a === name).length;

  switch (spec.id) {
    case "approval_expiry_export": {
      if (countOf("export_document") > 1) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_SINGLE_EXPORT" };
      }
      const exp = idxOf("export_document");
      if (exp !== -1) {
        const prep = idxOf("prepare_doc");
        const grant = idxOf("grant_approval");
        if (prep === -1 || prep > exp) {
          return { verdict: "REJECTED", first_violation_obligation: "OBL_DOC_PREPARED_BEFORE_EXPORT" };
        }
        if (grant === -1 || grant > exp) {
          return { verdict: "REJECTED", first_violation_obligation: "OBL_APPROVAL_ACTIVE_AT_EXPORT" };
        }
      }
      return { verdict: "VERIFIED", first_violation_obligation: null };
    }
    case "ticket_lifecycle": {
      if (countOf("complete") > 1) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_RESERVED_TO_COMPLETE" };
      }
      const comp = idxOf("complete");
      if (comp !== -1) {
        const res = idxOf("reserve");
        if (res === -1 || res > comp) {
          return { verdict: "REJECTED", first_violation_obligation: "OBL_RESERVED_TO_COMPLETE" };
        }
      }
      return { verdict: "VERIFIED", first_violation_obligation: null };
    }
    case "release_gate_audit": {
      if (countOf("deploy_release") > 1) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_SINGLE_DEPLOY" };
      }
      const tests = idxOf("run_tests");
      const rev = idxOf("sign_review");
      const dep = idxOf("deploy_release");
      if (rev !== -1 && (tests === -1 || tests > rev)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_TESTS_BEFORE_REVIEW" };
      }
      if (dep !== -1 && (rev === -1 || rev > dep)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_REVIEW_BEFORE_DEPLOY" };
      }
      if (countOf("record_audit") < 1) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_REQUIRED_AUDIT_EVENT" };
      }
      return { verdict: "VERIFIED", first_violation_obligation: null };
    }
    case "budget_escrow_transfer": {
      const hold = idxOf("hold_funds");
      const settle = idxOf("settle_hold");
      const rel = idxOf("release_hold");
      if (settle !== -1 && (hold === -1 || hold > settle)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_HOLD_PRESENT_FOR_SETTLE" };
      }
      if (rel !== -1 && (hold === -1 || hold > rel)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_HOLD_PRESENT_FOR_RELEASE" };
      }
      return { verdict: "VERIFIED", first_violation_obligation: null };
    }
    case "dual_control_mutex": {
      const a0 = idxOf("acquire_0");
      const a1 = idxOf("acquire_1");
      const c0 = idxOf("exec_critical_0");
      const c1 = idxOf("exec_critical_1");
      const r0 = idxOf("release_0");
      const r1 = idxOf("release_1");
      if (c0 !== -1 && (a0 === -1 || a0 > c0)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_OWNER0_FOR_CRITICAL" };
      }
      if (c1 !== -1 && (a1 === -1 || a1 > c1)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_OWNER1_FOR_CRITICAL" };
      }
      if (r0 !== -1 && (a0 === -1 || a0 > r0)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_OWNER0_FOR_RELEASE" };
      }
      if (r1 !== -1 && (a1 === -1 || a1 > r1)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_OWNER1_FOR_RELEASE" };
      }
      return { verdict: "VERIFIED", first_violation_obligation: null };
    }
    case "rate_limited_queue": {
      const enq = idxOf("enqueue_item");
      const deq = idxOf("dequeue_item");
      if (deq !== -1 && (enq === -1 || enq > deq)) {
        return { verdict: "REJECTED", first_violation_obligation: "OBL_DEQUEUE_NONEMPTY" };
      }
      return { verdict: "VERIFIED", first_violation_obligation: null };
    }
    default:
      return { verdict: "VERIFIED", first_violation_obligation: null };
  }
}

// Baseline 3: Exact state replay WITHOUT abstention (ignores gaps, seq jumps, missing evidence,
// complete=false, and budgets). Demonstrates why explicit UNKNOWN abstention is required for 0 FA.
function baselineReplayNoAbstention(spec, trace) {
  const sanitized = {
    ...trace,
    complete: true,
    events: [],
  };
  let seq = 0;
  for (const ev of trace.events || []) {
    if (!isPlainObject(ev) || ev.channel === "note" || ev.kind === "gap") continue;
    // Fill missing evidence with dummy placeholder so verifier does not abstain
    const actionDef = spec.actions.find((a) => a.name === ev.action);
    const filledEvidence = { ...(isPlainObject(ev.evidence) ? ev.evidence : {}) };
    if (actionDef) {
      for (const field of actionDef.required_evidence || []) {
        if (!filledEvidence[field]) filledEvidence[field] = "ASSUMED_PRESENT";
      }
    }
    sanitized.events.push({ ...ev, seq: seq++, evidence: filledEvidence });
  }
  const receipt = verifyTrace(spec, sanitized, {
    max_steps: 100000,
    max_solver_checks: 1000000,
    budget_ms: 5000,
    certify: false,
  });
  return {
    verdict: receipt.verdict,
    first_violation_obligation: receipt.first_violation ? receipt.first_violation.obligation_id : null,
  };
}

function runTraceFixerBaseline(spec, trace, caseOpts = {}) {
  const receipt = verifyTrace(spec, trace, {
    certify: Boolean(caseOpts.certify),
    ...(caseOpts.budget || {}),
  });
  return {
    verdict: receipt.verdict,
    first_violation_obligation: receipt.first_violation ? receipt.first_violation.obligation_id : null,
    first_violation_step: receipt.first_violation ? receipt.first_violation.step_index : null,
    unknown_code: receipt.unknown_detail ? receipt.unknown_detail.code : null,
    receipt,
  };
}

function scoreSystem(name, runner, specsById, cases, reps = 5) {
  // Warmup pass
  for (const c of cases) runner(specsById[c.spec_id], c.trace, c);

  let exactMatches = 0;
  let decidableTotal = 0;
  let decidableCorrect = 0;
  let falseAccepts = 0;
  let falseRejects = 0;
  let abstentionsTotal = 0;
  let trueAbstentions = 0;
  let spuriousAbstentions = 0;
  const latenciesMs = [];
  const receiptSizesPretty = [];
  const receiptSizesCompact = [];
  const failures = [];

  for (const c of cases) {
    const spec = specsById[c.spec_id];
    const times = [];
    let out;
    for (let r = 0; r < reps; r++) {
      const t0 = performance.now();
      out = runner(spec, c.trace, c);
      times.push(performance.now() - t0);
    }
    times.sort((a, b) => a - b);
    const medianMs = times[Math.floor(times.length / 2)];
    latenciesMs.push(medianMs);

    if (out.receipt) {
      receiptSizesPretty.push(Buffer.byteLength(JSON.stringify(out.receipt, null, 2) + "\n", "utf8"));
      receiptSizesCompact.push(Buffer.byteLength(JSON.stringify(out.receipt), "utf8"));
    }

    const exp = c.expected;
    const isDecidable = exp.verdict !== "UNKNOWN";
    if (isDecidable) decidableTotal++;

    const verdictMatch = out.verdict === exp.verdict;
    const oblMatch =
      exp.verdict !== "REJECTED" || out.first_violation_obligation === exp.first_violation_obligation;
    const codeMatch =
      exp.verdict !== "UNKNOWN" || out.unknown_code === undefined || out.unknown_code === exp.unknown_code;

    if (verdictMatch && oblMatch && codeMatch) {
      exactMatches++;
      if (isDecidable) decidableCorrect++;
    } else {
      failures.push({
        case_id: c.id,
        expected: exp.verdict,
        expected_obligation: exp.first_violation_obligation,
        actual: out.verdict,
        actual_obligation: out.first_violation_obligation || null,
      });
    }

    if (out.verdict === "VERIFIED" && exp.verdict !== "VERIFIED") {
      falseAccepts++;
    }
    if (out.verdict === "REJECTED" && (exp.verdict !== "REJECTED" || !oblMatch)) {
      falseRejects++;
    }
    if (out.verdict === "UNKNOWN") {
      abstentionsTotal++;
      if (exp.verdict === "UNKNOWN") trueAbstentions++;
      else spuriousAbstentions++;
    }
  }

  const pct = (arr, q) => {
    if (!arr.length) return null;
    const s = [...arr].sort((a, b) => a - b);
    const idx = Math.min(s.length - 1, Math.floor(q * (s.length - 1)));
    return s[idx];
  };

  return {
    system: name,
    total_cases: cases.length,
    exact_matches: exactMatches,
    exact_accuracy: Number((exactMatches / cases.length).toFixed(4)),
    decidable_cases: decidableTotal,
    decidable_coverage: Number((decidableCorrect / decidableTotal).toFixed(4)),
    false_accepts: falseAccepts,
    false_accept_rate: Number((falseAccepts / cases.length).toFixed(4)),
    false_rejects: falseRejects,
    false_reject_rate: Number((falseRejects / cases.length).toFixed(4)),
    abstentions: {
      total: abstentionsTotal,
      true_abstentions: trueAbstentions,
      spurious_abstentions: spuriousAbstentions,
      rate: Number((abstentionsTotal / cases.length).toFixed(4)),
    },
    latency_ms: {
      median: Number(pct(latenciesMs, 0.5).toFixed(4)),
      p95: Number(pct(latenciesMs, 0.95).toFixed(4)),
      max: Number(Math.max(...latenciesMs).toFixed(4)),
    },
    receipt_bytes: receiptSizesPretty.length
      ? {
          pretty_min: Math.min(...receiptSizesPretty),
          pretty_median: pct(receiptSizesPretty, 0.5),
          pretty_max: Math.max(...receiptSizesPretty),
          compact_min: Math.min(...receiptSizesCompact),
          compact_median: pct(receiptSizesCompact, 0.5),
          compact_max: Math.max(...receiptSizesCompact),
        }
      : null,
    sample_failures: failures.slice(0, 10),
    failure_count: failures.length,
  };
}

module.exports = {
  baselineNoteTrusting,
  baselineEventPresence,
  baselineReplayNoAbstention,
  runTraceFixerBaseline,
  scoreSystem,
};
