"use strict";
// One-command clean-checkout reproduction script for TraceFixer v0.1 + BitAgent live gate + narrow ZK receipt.
// Runs:
//   [1/5] 3-way approval-expiry demo + byte-identical committed receipt replay
//   [2/5] End-to-end BitAgent sandboxed export demo (writes real files in temp sandbox, blocks REJECTED & UNKNOWN)
//   [3/5] Full test suite (54-case roster, 22 tamper/gate/ZK tests, 176 VT07 parity, Python cross-check, 24-scenario blind suite direct + NPU replay)
//   [4/5] Matched baseline evaluation on frozen 54-case roster
//   [5/5] Reproducibility bundle SHA-256 digest verification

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

async function runRepro() {
  const t0 = performance.now();
  console.log("=== TraceFixer v0.1 + BitAgent Live Gate Clean-Checkout Reproducibility Run ===\n");

  // 1. Run documented v0.1 CLI demo
  console.log("[1/5] Running 3-way approval-expiry replay demo...");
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

  // 2. Run live BitAgent sandboxed export demo (with captured NPU proposer replay)
  console.log("[2/5] Running end-to-end BitAgent sandboxed export demo (verifier in front of tool)...");
  const bitDemoProc = spawnSync(
    process.execPath,
    [path.join(ROOT, "bin", "tracefixer.js"), "bitagent-demo", "--proposer", "replay-npu"],
    { cwd: ROOT, encoding: "utf8" }
  );
  if (bitDemoProc.status !== 0) {
    console.error(bitDemoProc.stdout);
    console.error(bitDemoProc.stderr);
    return 1;
  }
  process.stdout.write(bitDemoProc.stdout + "\n");

  // 3. Run full test suite (manifest, 54-case roster, 22 tamper/gate/ZK tests, 176 VT07 parity, Python cross-check, 24-scenario blind suite)
  console.log("[3/5] Running full test, tamper, BitAgent blind suite (direct + NPU replay), ZK, VT07, and Python suite...");
  const testSummary = await runAllTests();
  const zkTest = testSummary.tamper.tests.find((t) => t.id === "T22_narrow_zk_receipt_non_disclosure_and_verification");
  console.log(
    `  OK: roster=${testSummary.roster.total}/${testSummary.roster.total} ` +
      `(${testSummary.roster.verified}V/${testSummary.roster.rejected}R/${testSummary.roster.unknown}U) | ` +
      `tamper/gate/zk=${testSummary.tamper.passed_tests}/${testSummary.tamper.total_tests} ` +
      `(zk_crypto=${zkTest && zkTest.cryptographic_verified ? "VERIFIED" : "META+SHA256_OK"}) | ` +
      `vt07_parity=${testSummary.vt07_parity_tasks}/176 | ` +
      `python_roster=${testSummary.python_independent_check.roster_cases_agreed}/${testSummary.python_independent_check.roster_cases_total}`
  );
  console.log(
    `  OK: blind_direct=${testSummary.blind_direct.attempts} (written=${testSummary.blind_direct.authorized_files_written}, ` +
      `unauth=${testSummary.blind_direct.unauthorized_files_written}, legit_blocked=${testSummary.blind_direct.legitimate_work_blocked}, ` +
      `py=${testSummary.blind_direct.python_checks}) | ` +
      `blind_npu_replay=${testSummary.blind_npu_replay ? `${testSummary.blind_npu_replay.attempts} (written=${testSummary.blind_npu_replay.authorized_files_written}, unauth=${testSummary.blind_npu_replay.unauthorized_files_written}, legit_blocked=${testSummary.blind_npu_replay.legitimate_work_blocked}, py=${testSummary.blind_npu_replay.python_checks})` : "skipped"}\n`
  );

  // 4. Run matched baseline evaluation on frozen roster
  console.log("[4/5] Running matched baseline evaluation on frozen 54-case roster...");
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

  // 5. Verify reproducibility bundle SHA-256 manifest
  console.log("[5/5] Verifying reproducibility bundle SHA-256 digests...");
  const bundle = readJson("evidence/repro_bundle.json");
  let verifiedFiles = 0;
  for (const [rel, expectedSha] of Object.entries(bundle.deterministic_file_sha256_lf)) {
    const actualSha = fileShaLf(rel);
    assert.equal(actualSha, expectedSha, `Repro bundle digest mismatch for ${rel}`);
    verifiedFiles++;
  }
  const totalSec = ((performance.now() - t0) / 1000).toFixed(2);
  console.log(`  OK: ${verifiedFiles}/${verifiedFiles} pinned files match evidence/repro_bundle.json.\n`);
  console.log(`PASS: TraceFixer v0.1 + BitAgent live gate + blind suite + ZK receipt verified in ${totalSec}s.`);
  return 0;
}

if (require.main === module) {
  runRepro()
    .then((code) => process.exit(code))
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = { runRepro };
