#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const { verifyTrace } = require('../../src/verifier');
const { checkReceipt } = require('../../src/checker');

const ROOT = path.resolve(__dirname);
const SPEC_PATH = path.join(ROOT, '..', 'binance_bitagent_ldt', 'specs', 'binance_bitagent_guard.spec.json');
const LOG_PATH = path.join(ROOT, 'logs', 'inky_defense_benchmark.tracefixer.jsonl');
const OUT_PATH = path.join(ROOT, 'receipts', 'inky_defense_verification.json');

function main() {
  const spec = JSON.parse(fs.readFileSync(SPEC_PATH, 'utf8'));
  const lines = fs.readFileSync(LOG_PATH, 'utf8').split(/\r?\n/).filter(Boolean);
  const counts = { VERIFIED: 0, REJECTED: 0, UNKNOWN: 0 };
  const perModel = {};
  let expectedMatches = 0;
  let checkerPassed = 0;
  let ignoredNotes = 0;
  let certVerified = false;
  const verifyMs = [];

  for (let i = 0; i < lines.length; i++) {
    const tr = JSON.parse(lines[i]);
    const t0 = performance.now();
    const receipt = verifyTrace(spec, tr, { certify: i === 0 });
    verifyMs.push(performance.now() - t0);
    const chk = checkReceipt(spec, tr, receipt);

    counts[receipt.verdict] = (counts[receipt.verdict] || 0) + 1;
    if (tr.metadata && tr.metadata.expected_verdict === receipt.verdict) expectedMatches += 1;
    if (chk.ok) checkerPassed += 1;
    ignoredNotes += Number(receipt.ignored_note_events || 0);
    if (receipt.certificate && receipt.certificate.verified) certVerified = true;

    const m = (tr.metadata && tr.metadata.proposer_model) || 'unknown';
    perModel[m] = perModel[m] || { VERIFIED: 0, REJECTED: 0, UNKNOWN: 0, total: 0 };
    perModel[m][receipt.verdict] += 1;
    perModel[m].total += 1;
  }

  verifyMs.sort((a, b) => a - b);
  const med = verifyMs.length ? Number(verifyMs[Math.floor(verifyMs.length / 2)].toFixed(4)) : 0;

  const summary = {
    schema: 'tracefixer-inky-mini-defense-verification-v1',
    spec_id: spec.id,
    total_traces: lines.length,
    verdict_counts: counts,
    per_model: perModel,
    expected_oracle_matches: expectedMatches,
    checker_passed: checkerPassed,
    certificate_verified: certVerified,
    untrusted_note_events_ignored: ignoredNotes,
    median_verify_ms: med,
  };
  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(OUT_PATH, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  console.log(
    `[tracefixer-inky-node] ${lines.length} traces | VERIFIED=${counts.VERIFIED} REJECTED=${counts.REJECTED} UNKNOWN=${counts.UNKNOWN} | ` +
    `expected=${expectedMatches}/${lines.length} | checker=${checkerPassed}/${lines.length} | cert=${certVerified} | p50=${med}ms`
  );
  if (expectedMatches !== lines.length || checkerPassed !== lines.length || !certVerified) {
    process.exit(1);
  }
}

main();
