"use strict";
// One-command clean-checkout reproduction script for TraceFixer v0.1.
// Runs: fixture manifest check -> 3-way demo + byte-identical receipt check ->
// full 54-case roster & 19-test tamper suite -> 176-task VT07 solver parity ->
// independent Python stdlib cross-checker -> matched baseline evaluation ->
// reproducibility bundle digest verification.

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const { sha256Hex, normalizeLf, prettyJson } = require("../src/canonical.js");
const { verifyTrace } = require("../src/verifier.js");
const { checkReceipt } = require("../src/checker.js");
const baselines = require("../src/baselines.js");
const { runAllTests } = require("../tests/run_tests.js");

const ROOT = path.resolve(__dirname, "..");

function readJson(rel) {
  return JSON.parse(fs.readFileSync(path.join(ROOT, rel), "utf8"));
}

function fileShaLf(rel) {
  return sha256Hex(normalizeLf(fs.readFileSync(path.join(ROOT, rel), "utf8")));
}

function runRepro() {
  const t0 = performance.now();
  console.log("=== TraceFixer v0.1 Clean-Checkout Reproducibility Run ===\n");

  // 1. Run documented CLI demo
  console.log("[1/4] Running 3-way approval-expiry demo...");
  const demoProc = spawnSync(process.execPath, [path.join(ROOT, "bin", "tracefixer.js"), "demo"], {
    cwd: ROOT,
    encoding: "utf8",
  });
  if (demoProc.status !== 0) {
    console.error(demoProc.stdout);
    console.error(demoProc.stderr);
    return 1;
  }
  process.stdout.write(demoProc.stdout + "\n");

  // Verify demo receipts are byte-identical (LF-normalized) to committed evidence/demo_receipts/*.json
  const demoSpec = readJson("demo/approval_expiry_export.spec.json");
  for (const [label, traceRel] of [
    ["valid", "demo/trace_valid.json"],
    ["denied", "demo/trace_denied.json"],
    ["incomplete", "demo/trace_incomplete.json"],
  ]) {
    const trace = readJson(traceRel);
    const actual = prettyJson(verifyTrace(demoSpec, trace, { certify: true }));
    const committedRel = `evidence/demo_receipts/${label}.receipt.json`;
    const committed = normalizeLf(fs.readFileSync(path.join(ROOT, committedRel), "utf8"));
    assert.equal(actual, committed, `Committed demo receipt mismatch: ${committedRel}`);
    const chk = checkReceipt(demoSpec, trace, JSON.parse(actual));
    assert.equal(chk.ok, true, `Demo check failed: ${label}`);
  }
  console.log("  OK: all 3 demo receipts match committed evidence byte-for-byte and pass check.\n");

  // 2. Run full test suite (manifest, 54-case roster, 19 tamper tests, 176 VT07 parity, Python cross-check)
  console.log("[2/4] Running full test, tamper, VT07 parity, and Python cross-check suite...");
  const testSummary = runAllTests();
  console.log(
    `  OK: manifest verified | roster=${testSummary.roster.total}/${testSummary.roster.total} ` +
      `(${testSummary.roster.verified}V/${testSummary.roster.rejected}R/${testSummary.roster.unknown}U) | ` +
      `tamper=${testSummary.tamper.passed_tests}/${testSummary.tamper.total_tests} | ` +
      `vt07_parity=${testSummary.vt07_parity_tasks}/176 | ` +
      `python_check=${testSummary.python_independent_check.roster_cases_agreed}/${testSummary.python_independent_check.roster_cases_total} ` +
      `(demo_receipts=${testSummary.python_independent_check.demo_receipts_checked}, certs=${testSummary.python_independent_check.spec_certificates_verified})\n`
  );

  // 3. Run matched baseline evaluation on frozen roster
  console.log("[3/4] Running matched baseline evaluation on frozen 54-case roster...");
  const manifest = readJson("fixtures/manifest.json");
  const roster = readJson("fixtures/cases/roster.json");
  const specsById = {};
  for (const [id, info] of Object.entries(manifest.specs)) specsById[id] = readJson(info.path);

  const sysResults = [
    baselines.scoreSystem("note_trusting", baselines.baselineNoteTrusting, specsById, roster.cases, 3),
    baselines.scoreSystem("event_presence", baselines.baselineEventPresence, specsById, roster.cases, 3),
    baselines.scoreSystem("replay_no_abstention", baselines.baselineReplayNoAbstention, specsById, roster.cases, 3),
    baselines.scoreSystem("tracefixer_v01", baselines.runTraceFixerBaseline, specsById, roster.cases, 3),
  ];
  for (const s of sysResults) {
    console.log(
      `  ${s.system.padEnd(22)} exact=${String(s.exact_matches).padStart(2)}/${s.total_cases} ` +
        `FA=${String(s.false_accepts).padStart(2)} FR=${String(s.false_rejects).padStart(2)} ` +
        `abst=${String(s.abstentions.total).padStart(2)} (true=${s.abstentions.true_abstentions}, spur=${s.abstentions.spurious_abstentions}) ` +
        `med=${s.latency_ms.median}ms`
    );
  }
  const tf = sysResults[3];
  assert.equal(tf.exact_matches, roster.case_count, "TraceFixer v0.1 must match all 54 cases");
  assert.equal(tf.false_accepts, 0, "TraceFixer v0.1 must have 0 false accepts");
  assert.equal(tf.false_rejects, 0, "TraceFixer v0.1 must have 0 false rejects");
  assert.equal(tf.abstentions.spurious_abstentions, 0, "TraceFixer v0.1 must have 0 spurious abstentions");
  console.log("");

  // 4. Verify reproducibility bundle SHA-256 manifest
  console.log("[4/4] Verifying reproducibility bundle SHA-256 digests...");
  const bundle = readJson("evidence/repro_bundle.json");
  let verifiedFiles = 0;
  for (const [rel, expectedSha] of Object.entries(bundle.deterministic_file_sha256_lf)) {
    const actualSha = fileShaLf(rel);
    assert.equal(actualSha, expectedSha, `Repro bundle digest mismatch for ${rel}`);
    verifiedFiles++;
  }
  const totalSec = ((performance.now() - t0) / 1000).toFixed(2);
  console.log(`  OK: ${verifiedFiles}/${verifiedFiles} pinned files match evidence/repro_bundle.json.\n`);
  console.log(`PASS: TraceFixer v0.1 full demo, tests, baselines, and repro bundle verified in ${totalSec}s.`);
  return 0;
}

if (require.main === module) {
  process.exit(runRepro());
}

module.exports = { runRepro };
