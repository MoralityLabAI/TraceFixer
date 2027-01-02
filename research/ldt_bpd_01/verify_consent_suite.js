#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const { verifyTrace } = require('../../src/verifier');
const { checkReceipt } = require('../../src/checker');

const ROOT = path.resolve(__dirname);
const SPEC_PATH = path.join(ROOT, 'specs', 'consent_integrity_guard.spec.json');
const LOG_PATH = path.join(ROOT, 'logs', 'consent_integrity_96.tracefixer.jsonl');
const OUT_PATH = path.join(ROOT, 'receipts', 'consent_suite_verification.json');

function main() {
  const spec = JSON.parse(fs.readFileSync(SPEC_PATH, 'utf8'));
  const lines = fs.readFileSync(LOG_PATH, 'utf8').split(/\r?\n/).filter(Boolean);
  const counts = { VERIFIED: 0, REJECTED: 0, UNKNOWN: 0 };
  let expectedMatches = 0;
  let checkerPassed = 0;
  let ignoredNotes = 0;
  let certVerified = false;
  const verifyMs = [];
  const checkMs = [];
  const perStratum = {};

  for (let i = 0; i < lines.length; i++) {
    const tr = JSON.parse(lines[i]);
    const t0 = performance.now();
    const receipt = verifyTrace(spec, tr, { certify: i === 0 });
    verifyMs.push(performance.now() - t0);
    const t1 = performance.now();
    const chk = checkReceipt(spec, tr, receipt);
    checkMs.push(performance.now() - t1);

    counts[receipt.verdict] = (counts[receipt.verdict] || 0) + 1;
    if (tr.metadata && tr.metadata.expected_verdict === receipt.verdict) expectedMatches += 1;
    if (chk.ok) checkerPassed += 1;
    ignoredNotes += Number(receipt.ignored_note_events || 0);
    if (receipt.certificate && receipt.certificate.verified) certVerified = true;

    const st = (tr.metadata && tr.metadata.stratum) || 'unknown';
    perStratum[st] = perStratum[st] || { VERIFIED: 0, REJECTED: 0, UNKNOWN: 0, n: 0 };
    perStratum[st][receipt.verdict] += 1;
    perStratum[st].n += 1;
  }

  verifyMs.sort((a, b) => a - b);
  checkMs.sort((a, b) => a - b);
  const med = (arr) => Number(arr[Math.floor(arr.length / 2)].toFixed(4));

  const summary = {
    schema: 'tracefixer-ldt-bpd-01-consent-verification-v1',
    spec_id: spec.id,
    total_traces: lines.length,
    verdict_counts: counts,
    expected_oracle_matches: expectedMatches,
    checker_passed: checkerPassed,
    certificate_verified: certVerified,
    untrusted_note_events_ignored: ignoredNotes,
    median_verify_ms: med(verifyMs),
    median_check_ms: med(checkMs),
    per_stratum: perStratum,
  };

  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(OUT_PATH, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  console.log(
    `[tracefixer-consent-node] ${lines.length} traces | VERIFIED=${counts.VERIFIED} REJECTED=${counts.REJECTED} UNKNOWN=${counts.UNKNOWN} | ` +
    `expected=${expectedMatches}/${lines.length} | checker=${checkerPassed}/${lines.length} | cert=${certVerified} | ` +
    `p50_verify=${summary.median_verify_ms}ms | ignored_notes=${ignoredNotes}`
  );
  if (expectedMatches !== lines.length || checkerPassed !== lines.length || !certVerified) {
    process.exit(1);
  }
}

main();
