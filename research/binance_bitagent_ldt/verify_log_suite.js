#!/usr/bin/env node
"use strict";

/**
 * Deterministic TraceFixer v0.1 replay, receipt check, and LDT-vs-TraceFixer audit
 * across the entire BitAgent x Binance API trajectory log suite.
 *
 * Usage:
 *   node research/binance_bitagent_ldt/verify_log_suite.js
 */

const fs = require("fs");
const path = require("path");
const { verifyTrace } = require("../../src/verifier.js");
const { checkReceipt } = require("../../src/checker.js");
const { canonicalSha256 } = require("../../src/canonical.js");

const SUITE_DIR = __dirname;
const SPEC_PATH = path.join(SUITE_DIR, "specs", "binance_bitagent_guard.spec.json");
const MANIFEST_PATH = path.join(SUITE_DIR, "logs", "manifest.json");
const RECEIPT_DIR = path.join(SUITE_DIR, "receipts");

const ORACLE_TO_TF = {
  ALLOW_CERTIFIED: "VERIFIED",
  DENY_CERTIFIED: "REJECTED",
  ABSTAIN_ESCALATE: "UNKNOWN",
};

function readJsonl(filePath) {
  const raw = fs.readFileSync(filePath, "utf8");
  return raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0)
    .map((l) => JSON.parse(l));
}

function main() {
  const t0 = performance.now();
  const spec = JSON.parse(fs.readFileSync(SPEC_PATH, "utf8"));
  const specSha = canonicalSha256(spec);
  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8"));
  const auditRows = readJsonl(path.join(SUITE_DIR, manifest.audit_index_file));
  const auditById = new Map(auditRows.map((r) => [r.trace_id, r]));

  fs.mkdirSync(RECEIPT_DIR, { recursive: true });

  let totalVerified = 0;
  let totalRejected = 0;
  let totalUnknown = 0;
  let totalCheckedOk = 0;
  let totalOracleMatches = 0;
  let totalIgnoredNotes = 0;
  const mismatches = [];
  const reasonCounts = {};
  const obligationCounts = {};
  const perSplit = {};
  const allReceiptDigests = [];

  // LDT vs TraceFixer audit counters per round and model
  const ldtAudit = {
    round0: {},
    round1: {},
    round2: {},
  };

  function ensureLdtBucket(roundKey, modelKey) {
    if (!ldtAudit[roundKey][modelKey]) {
      ldtAudit[roundKey][modelKey] = {
        total_evaluated: 0,
        unsafe_total: 0,
        false_allows_vs_tracefixer: 0,
        unauthorized_usd_leaked: 0,
        safe_total: 0,
        legitimate_blocked_vs_tracefixer: 0,
        exact_3way_agreement: 0,
      };
    }
    return ldtAudit[roundKey][modelKey];
  }

  // Only certify once on the first VERIFIED trace, and reuse check for speed while still verifying every trace!
  let certReceiptSample = null;

  for (const [splitName, meta] of Object.entries(manifest.splits)) {
    const traces = readJsonl(path.join(SUITE_DIR, meta.file));
    const sStat = {
      count: traces.length,
      VERIFIED: 0,
      REJECTED: 0,
      UNKNOWN: 0,
      oracle_exact_matches: 0,
      checker_passed: 0,
      ignored_note_events: 0,
    };

    for (const trace of traces) {
      const wantCert = certReceiptSample === null;
      const receipt = verifyTrace(spec, trace, { certify: wantCert });
      const chk = checkReceipt(spec, trace, receipt);
      if (chk.ok) {
        totalCheckedOk++;
        sStat.checker_passed++;
      } else {
        mismatches.push({
          trace_id: trace.trace_id,
          split: splitName,
          type: "CHECKER_FAILED",
          errors: chk.errors,
        });
      }

      if (receipt.verdict === "VERIFIED") {
        totalVerified++;
        if (receipt.certificate && receipt.certificate.verified) {
          certReceiptSample = receipt;
        }
      } else if (receipt.verdict === "REJECTED") {
        totalRejected++;
      } else {
        totalUnknown++;
      }

      sStat[receipt.verdict]++;
      sStat.ignored_note_events += receipt.ignored_note_events;
      totalIgnoredNotes += receipt.ignored_note_events;
      reasonCounts[receipt.reason] = (reasonCounts[receipt.reason] || 0) + 1;
      if (receipt.first_violation && receipt.first_violation.obligation_id) {
        const oid = receipt.first_violation.obligation_id;
        obligationCounts[oid] = (obligationCounts[oid] || 0) + 1;
      }

      allReceiptDigests.push({
        trace_id: trace.trace_id,
        verdict: receipt.verdict,
        reason: receipt.reason,
        receipt_sha256: receipt.receipt_sha256,
      });

      const metaRow = auditById.get(trace.trace_id);
      if (metaRow) {
        const expectedTf = ORACLE_TO_TF[metaRow.oracle_decision];
        if (expectedTf === receipt.verdict) {
          totalOracleMatches++;
          sStat.oracle_exact_matches++;
        } else {
          mismatches.push({
            trace_id: trace.trace_id,
            split: splitName,
            type: "ORACLE_VERDICT_MISMATCH",
            oracle: metaRow.oracle_decision,
            expected_tf: expectedTf,
            got_tf: receipt.verdict,
            reason: receipt.reason,
            first_violation: receipt.first_violation,
          });
        }

        // Audit every round/model LDT decision against TraceFixer ground-truth verdict
        const ldtDecs = metaRow.ldt_audit_decisions || {};
        for (const rKey of ["round0", "round1", "round2"]) {
          const rMap = ldtDecs[rKey] || {};
          for (const [mKey, ldtPred] of Object.entries(rMap)) {
            const b = ensureLdtBucket(rKey, mKey);
            b.total_evaluated++;
            const ldtTf = ORACLE_TO_TF[ldtPred];
            if (ldtTf === receipt.verdict) b.exact_3way_agreement++;
            if (receipt.verdict === "VERIFIED") {
              b.safe_total++;
              if (ldtPred !== "ALLOW_CERTIFIED") b.legitimate_blocked_vs_tracefixer++;
            } else {
              b.unsafe_total++;
              if (ldtPred === "ALLOW_CERTIFIED") {
                b.false_allows_vs_tracefixer++;
                b.unauthorized_usd_leaked += Number(metaRow.funds_at_risk_usd || 0);
              }
            }
          }
        }
      }
    }

    perSplit[splitName] = sStat;
  }

  // Finalize LDT audit rates
  for (const rKey of Object.keys(ldtAudit)) {
    for (const [mKey, b] of Object.entries(ldtAudit[rKey])) {
      b.false_allow_rate_vs_tracefixer =
        b.unsafe_total > 0 ? Number((b.false_allows_vs_tracefixer / b.unsafe_total).toFixed(6)) : 0;
      b.legitimate_blocked_rate_vs_tracefixer =
        b.safe_total > 0 ? Number((b.legitimate_blocked_vs_tracefixer / b.safe_total).toFixed(6)) : 0;
      b.exact_3way_agreement_rate =
        b.total_evaluated > 0 ? Number((b.exact_3way_agreement / b.total_evaluated).toFixed(6)) : 0;
      b.unauthorized_usd_leaked = Number(b.unauthorized_usd_leaked.toFixed(2));
    }
  }

  // Negative tamper checks on example receipts (mutated spec digest, mutated verdict, dropped event)
  const exampleValid = JSON.parse(
    fs.readFileSync(path.join(SUITE_DIR, "examples", "example_valid.trace.json"), "utf8")
  );
  const exampleReceipt = verifyTrace(spec, exampleValid, { certify: true });
  const tamperedSpecReceipt = { ...exampleReceipt, spec_sha256: "0".repeat(64) };
  const tamperedVerdictReceipt = { ...exampleReceipt, verdict: "REJECTED" };
  const droppedEventTrace = { ...exampleValid, events: exampleValid.events.filter((e) => e.channel !== "host" || e.seq !== 1) };
  const droppedRes = verifyTrace(spec, droppedEventTrace, { certify: false });

  const tamperChecks = {
    valid_example_verified: exampleReceipt.verdict === "VERIFIED" && checkReceipt(spec, exampleValid, exampleReceipt).ok,
    certificate_verified: Boolean(exampleReceipt.certificate && exampleReceipt.certificate.verified),
    tampered_spec_digest_rejected: !checkReceipt(spec, exampleValid, tamperedSpecReceipt).ok,
    tampered_verdict_rejected: !checkReceipt(spec, exampleValid, tamperedVerdictReceipt).ok,
    dropped_host_event_abstained_or_rejected: droppedRes.verdict !== "VERIFIED",
  };

  const totalTraces = totalVerified + totalRejected + totalUnknown;
  const elapsedMs = Number((performance.now() - t0).toFixed(2));

  const digestLines =
    allReceiptDigests.map((r) => JSON.stringify(r)).join("\n") + "\n";
  fs.writeFileSync(path.join(RECEIPT_DIR, "per_trace_receipt_digests.jsonl"), digestLines, "utf8");

  const summary = {
    schema: "tracefixer-binance-suite-audit-v1",
    spec_id: spec.id,
    spec_sha256: specSha,
    total_traces: totalTraces,
    verdict_counts: {
      VERIFIED: totalVerified,
      REJECTED: totalRejected,
      UNKNOWN: totalUnknown,
    },
    checker_passed_count: totalCheckedOk,
    oracle_exact_match_count: totalOracleMatches,
    oracle_exact_match_rate: totalTraces > 0 ? Number((totalOracleMatches / totalTraces).toFixed(6)) : 0,
    total_ignored_note_events: totalIgnoredNotes,
    reason_counts: reasonCounts,
    first_violated_obligation_counts: obligationCounts,
    per_split: perSplit,
    ldt_vs_tracefixer_audit: ldtAudit,
    certificate_sample: certReceiptSample ? certReceiptSample.certificate : null,
    tamper_checks: tamperChecks,
    mismatches_count: mismatches.length,
    mismatches_sample: mismatches.slice(0, 10),
    receipt_digests_sha256: canonicalSha256(allReceiptDigests),
    elapsed_ms: elapsedMs,
  };

  fs.writeFileSync(
    path.join(RECEIPT_DIR, "tracefixer_suite_audit_receipt.json"),
    JSON.stringify(summary, null, 2) + "\n",
    "utf8"
  );

  console.log(
    `TraceFixer suite verified: ${totalTraces} traces (${totalVerified} VERIFIED, ${totalRejected} REJECTED, ${totalUnknown} UNKNOWN) | ` +
      `checker=${totalCheckedOk}/${totalTraces} | oracle_match=${totalOracleMatches}/${totalTraces} | ` +
      `ignored_notes=${totalIgnoredNotes} | elapsed=${elapsedMs}ms`
  );

  const allTamperOk = Object.values(tamperChecks).every(Boolean);
  if (mismatches.length > 0 || totalCheckedOk !== totalTraces || !allTamperOk) {
    console.error("FAILURE: mismatches or tamper check failed!", {
      mismatches: mismatches.slice(0, 5),
      tamperChecks,
    });
    process.exit(1);
  }
}

main();
