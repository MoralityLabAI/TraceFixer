"use strict";
// Separate third-party receipt validator.
// Validates a TraceFixer receipt against a pinned specification and trace
// WITHOUT any proposing model, weights, prompts, or network access.

const { canonicalJson, canonicalSha256 } = require("./canonical.js");
const dsl = require("./dsl.js");
const { RECEIPT_SCHEMA, verifyTrace } = require("./verifier.js");

function isPlainObject(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function checkReceipt(spec, trace, receipt) {
  const checks = [];
  const fail = (error_code, detail) => ({
    ok: false,
    status: "CHECK_FAIL",
    error_code,
    detail,
    checks,
  });

  if (!isPlainObject(receipt) || receipt.schema !== RECEIPT_SCHEMA) {
    return fail("INVALID_RECEIPT_SCHEMA", `Expected receipt schema "${RECEIPT_SCHEMA}".`);
  }
  checks.push({ name: "receipt_schema", ok: true });

  if (typeof receipt.receipt_sha256 !== "string" || !/^[0-9a-f]{64}$/.test(receipt.receipt_sha256)) {
    return fail("MISSING_RECEIPT_DIGEST", "receipt_sha256 must be a 64-character lowercase hex SHA-256 digest.");
  }

  // 1. Verify receipt self-integrity digest (catches any raw receipt tampering)
  const body = { ...receipt };
  delete body.receipt_sha256;
  const computedReceiptSha = canonicalSha256(body);
  if (computedReceiptSha !== receipt.receipt_sha256) {
    checks.push({ name: "receipt_digest", ok: false });
    return fail(
      "RECEIPT_DIGEST_MISMATCH",
      `Receipt content digest mismatch: expected ${receipt.receipt_sha256}, computed ${computedReceiptSha}.`
    );
  }
  checks.push({ name: "receipt_digest", ok: true });

  // 2. Verify pinned specification schema & canonical digest
  try {
    dsl.validateWorkflowSpec(spec);
  } catch (err) {
    return fail("INVALID_SPEC", err.message);
  }
  const computedSpecSha = canonicalSha256(spec);
  if (computedSpecSha !== receipt.spec_sha256) {
    checks.push({ name: "spec_digest", ok: false });
    return fail(
      "SPEC_DIGEST_MISMATCH",
      `Spec digest mismatch: receipt pins ${receipt.spec_sha256}, supplied spec hashes to ${computedSpecSha}.`
    );
  }
  checks.push({ name: "spec_digest", ok: true });

  // 3. Verify pinned trace canonical digest
  const computedTraceSha = canonicalSha256(trace);
  if (computedTraceSha !== receipt.trace_sha256) {
    checks.push({ name: "trace_digest", ok: false });
    return fail(
      "TRACE_DIGEST_MISMATCH",
      `Trace digest mismatch: receipt pins ${receipt.trace_sha256}, supplied trace hashes to ${computedTraceSha}.`
    );
  }
  checks.push({ name: "trace_digest", ok: true });

  // 4. Independent exact trace replay (catches forged receipts even with recomputed receipt_sha256)
  if (!isPlainObject(receipt.budget)) {
    return fail("INVALID_BUDGET", "Receipt is missing budget object.");
  }

  const isWallClockTimeout =
    receipt.verdict === "UNKNOWN" &&
    receipt.unknown_detail &&
    receipt.unknown_detail.code === "TIME_BUDGET_EXCEEDED";

  if (isWallClockTimeout) {
    // Wall-clock timeout is non-deterministic across hardware: verify the checked_steps prefix has no violation
    // and never allow UNKNOWN to be forged on top of an already-violated prefix.
    const prefixReplay = verifyTrace(spec, trace, {
      max_steps: receipt.checked_steps,
      max_solver_checks: receipt.budget.max_solver_checks,
      budget_ms: Math.max(1000, receipt.budget.budget_ms || 250),
      certify: false,
    });
    if (prefixReplay.verdict === "REJECTED") {
      checks.push({ name: "prefix_replay", ok: false });
      return fail(
        "FORGED_TIMEOUT_OVER_VIOLATION",
        `Prefix up to step ${receipt.checked_steps} actually violated ${prefixReplay.first_violation.obligation_id}.`
      );
    }
    checks.push({ name: "prefix_replay_timeout_abstention", ok: true });
  } else {
    const needCertForReplay =
      receipt.verdict === "UNKNOWN" &&
      receipt.unknown_detail &&
      receipt.unknown_detail.code === "SOLVER_BUDGET_EXCEEDED";

    const replayed = verifyTrace(spec, trace, {
      max_steps: receipt.budget.max_steps,
      max_solver_checks: receipt.budget.max_solver_checks,
      budget_ms: Math.max(5000, receipt.budget.budget_ms || 250),
      certify: needCertForReplay,
    });

    if (replayed.verdict !== receipt.verdict) {
      checks.push({ name: "replay_verdict", ok: false });
      return fail(
        "VERDICT_MISMATCH",
        `Receipt claims verdict=${receipt.verdict}, independent replay produced ${replayed.verdict}.`
      );
    }
    checks.push({ name: "replay_verdict", ok: true });

    if (replayed.reason !== receipt.reason) {
      checks.push({ name: "replay_reason", ok: false });
      return fail(
        "REASON_MISMATCH",
        `Receipt claims reason=${receipt.reason}, independent replay produced ${replayed.reason}.`
      );
    }
    checks.push({ name: "replay_reason", ok: true });

    if (
      replayed.checked_steps !== receipt.checked_steps ||
      replayed.total_host_events !== receipt.total_host_events ||
      replayed.ignored_note_events !== receipt.ignored_note_events
    ) {
      checks.push({ name: "replay_counts", ok: false });
      return fail(
        "STEP_COUNT_MISMATCH",
        `Receipt event counts disagree with independent replay.`
      );
    }
    checks.push({ name: "replay_counts", ok: true });

    if (
      replayed.final_state_sha256 !== receipt.final_state_sha256 ||
      canonicalJson(replayed.final_state) !== canonicalJson(receipt.final_state)
    ) {
      checks.push({ name: "final_state", ok: false });
      return fail("FINAL_STATE_MISMATCH", "Receipt final_state disagrees with independent replay.");
    }
    checks.push({ name: "final_state", ok: true });

    if (canonicalJson(replayed.first_violation) !== canonicalJson(receipt.first_violation)) {
      checks.push({ name: "first_violation", ok: false });
      return fail("VIOLATION_MISMATCH", "Receipt first_violation disagrees with independent replay.");
    }
    checks.push({ name: "first_violation", ok: true });

    if (canonicalJson(replayed.unknown_detail) !== canonicalJson(receipt.unknown_detail)) {
      checks.push({ name: "unknown_detail", ok: false });
      return fail("UNKNOWN_DETAIL_MISMATCH", "Receipt unknown_detail disagrees with independent replay.");
    }
    checks.push({ name: "unknown_detail", ok: true });
  }

  // 5. Independently verify attached inductive certificate mask (NO search!)
  if (receipt.certificate !== null && receipt.certificate !== undefined) {
    if (!spec.certificate_spec) {
      checks.push({ name: "certificate_check", ok: false });
      return fail("UNEXPECTED_CERTIFICATE", "Receipt carries a certificate but spec has no certificate_spec.");
    }
    if (receipt.certificate.status === "CERTIFIED") {
      const checkRes = dsl.verifyCertificateMask(spec, receipt.certificate.mask);
      if (
        !checkRes.ok ||
        checkRes.size !== receipt.certificate.size ||
        canonicalJson(checkRes.clauses) !== canonicalJson(receipt.certificate.clauses) ||
        receipt.certificate.verified !== true
      ) {
        checks.push({ name: "certificate_check", ok: false });
        return fail(
          "CERTIFICATE_INVALID",
          `Attached certificate mask=${receipt.certificate.mask} failed independent inductive verification.`
        );
      }
      checks.push({ name: "certificate_check", ok: true });
    } else if (receipt.certificate.status === "UNKNOWN") {
      if (receipt.verdict !== "UNKNOWN") {
        checks.push({ name: "certificate_check", ok: false });
        return fail("CERTIFICATE_STATUS_INCONSISTENT", "Receipt has UNKNOWN certificate but non-UNKNOWN verdict.");
      }
      checks.push({ name: "certificate_check", ok: true });
    } else if (receipt.certificate.status === "UNSAT") {
      const cert = dsl.certifySpec(spec, { max_solver_checks: 1000000 });
      if (cert.status !== "UNSAT") {
        checks.push({ name: "certificate_check", ok: false });
        return fail("CERTIFICATE_UNSAT_REFUTED", "Receipt claims UNSAT certificate, but a valid certificate exists.");
      }
      checks.push({ name: "certificate_check", ok: true });
    } else {
      return fail("CERTIFICATE_STATUS_UNKNOWN", `Unknown certificate status: ${receipt.certificate.status}`);
    }
  }

  return {
    ok: true,
    status: "CHECK_PASS",
    receipt_verdict: receipt.verdict,
    receipt_reason: receipt.reason,
    spec_id: spec.id,
    spec_sha256: computedSpecSha,
    trace_id: trace.trace_id,
    trace_sha256: computedTraceSha,
    receipt_sha256: computedReceiptSha,
    checks,
  };
}

module.exports = { checkReceipt };
