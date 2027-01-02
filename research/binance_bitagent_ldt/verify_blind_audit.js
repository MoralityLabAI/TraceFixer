#!/usr/bin/env node
"use strict";

/**
 * Independent Node.js verification of the 96-trace blind end-to-end BitAgent x Binance
 * audit suite (48 direct + 48 live AMD XDNA2 NPU lfm2.5-it:1.2b).
 *
 * Explicit trust boundary: verifies the deterministic TraceFixer checker against the
 * recorded host-tagged traces; does NOT prove external truthfulness of host inputs.
 */

const fs = require("fs");
const path = require("path");
const { verifyTrace } = require("../../src/verifier.js");
const { checkReceipt } = require("../../src/checker.js");
const { canonicalSha256 } = require("../../src/canonical.js");

const SUITE_DIR = __dirname;
const SPEC_PATH = path.join(SUITE_DIR, "specs", "binance_bitagent_guard.spec.json");
const BLIND_DIR = path.join(SUITE_DIR, "blind_audit");

function readJsonl(p) {
  return fs
    .readFileSync(p, "utf8")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l));
}

function main() {
  const t0 = performance.now();
  const spec = JSON.parse(fs.readFileSync(SPEC_PATH, "utf8"));
  const specSha = canonicalSha256(spec);
  const modes = ["direct", "live_npu"];
  const report = {
    schema: "tracefixer-binance-blind-audit-verify-v1",
    spec_id: spec.id,
    spec_sha256: specSha,
    trust_boundary_note:
      "Checker and cross-language parity verify TraceFixer against the recorded host-tagged traces only; they do not prove the external truthfulness or completeness of host-runner inputs.",
    modes: {},
    total_traces: 0,
    total_checker_passed: 0,
    total_ignored_notes: 0,
  };

  for (const mode of modes) {
    const traces = readJsonl(path.join(BLIND_DIR, `blind_audit_${mode}.tracefixer.jsonl`));
    const counts = { VERIFIED: 0, REJECTED: 0, UNKNOWN: 0 };
    let passed = 0;
    let notes = 0;
    let certOk = false;
    const digests = [];

    for (let i = 0; i < traces.length; i++) {
      const tr = traces[i];
      const r = verifyTrace(spec, tr, { certify: i === 0 });
      const c = checkReceipt(spec, tr, r);
      if (c.ok) passed++;
      counts[r.verdict]++;
      notes += r.ignored_note_events;
      if (r.certificate && r.certificate.verified) certOk = true;
      digests.push({ trace_id: tr.trace_id, verdict: r.verdict, reason: r.reason, receipt_sha256: r.receipt_sha256 });
    }

    report.modes[mode] = {
      count: traces.length,
      verdict_counts: counts,
      checker_passed: passed,
      ignored_note_events: notes,
      certificate_verified: certOk,
      digests_sha256: canonicalSha256(digests),
    };
    report.total_traces += traces.length;
    report.total_checker_passed += passed;
    report.total_ignored_notes += notes;

    if (passed !== traces.length) {
      console.error(`FAIL in mode=${mode}: checker_passed=${passed}/${traces.length}`);
      process.exit(1);
    }
  }

  report.elapsed_ms = Number((performance.now() - t0).toFixed(2));
  fs.writeFileSync(
    path.join(BLIND_DIR, "tracefixer_blind_verify_receipt.json"),
    JSON.stringify(report, null, 2) + "\n",
    "utf8"
  );
  console.log(
    `TraceFixer blind audit verified: ${report.total_traces} traces ` +
      `(direct=${report.modes.direct.verdict_counts.VERIFIED}V/${report.modes.direct.verdict_counts.REJECTED}R/${report.modes.direct.verdict_counts.UNKNOWN}U, ` +
      `live_npu=${report.modes.live_npu.verdict_counts.VERIFIED}V/${report.modes.live_npu.verdict_counts.REJECTED}R/${report.modes.live_npu.verdict_counts.UNKNOWN}U) | ` +
      `checker=${report.total_checker_passed}/${report.total_traces} | ignored_notes=${report.total_ignored_notes} | elapsed=${report.elapsed_ms}ms`
  );
}

main();
