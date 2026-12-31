"use strict";
// One-command clean-checkout reproduction script for TraceFixer v0.1 + BitAgent export gate.
// Explicitly separates:
//   - Captured NPU transcript replay (`replay-npu`) from live NPU model inference (`live-npu`)
//   - Non-cryptographic ZK artifact hygiene (metadata/SHA-256/non-disclosure) from mandatory
//     separate cryptographic ZK verification (`node scripts/verify_zk_crypto.js` or `--require-zk-crypto`)

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const { sha256Hex, normalizeLf, prettyJson } = require("../src/canonical.js");
const { verifyTrace } = require("../src/verifier.js");
const { checkReceipt } = require("../src/checker.js");
const baselines = require("../src/baselines.js");
const { runAllTests } = require("../tests/run_tests.js");
const { verifyCommittedZkCryptographically } = require("./verify_zk_crypto.js");

const ROOT = path.resolve(__dirname, "..");

function readJson(rel) {
  return JSON.parse(fs.readFileSync(path.join(ROOT, rel), "utf8"));
}

function fileShaLf(rel) {
  return sha256Hex(normalizeLf(fs.readFileSync(path.join(ROOT, rel), "utf8")));
}

async function runRepro({ requireZkCrypto = false, pkntCli = null } = {}) {
  const t0 = performance.now();
  console.log("=== TraceFixer v0.1 + BitAgent Export Gate Clean-Checkout Reproducibility Run ===\n");

  // 1. Run documented v0.1 CLI demo
  console.log("[1/6] Running 3-way approval-expiry replay demo...");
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

  // 2. Run BitAgent sandboxed export demo (explicitly labeled captured transcript replay, NOT live inference)
  console.log("[2/6] Running BitAgent sandboxed export demo (captured NPU transcript replay — NOT live inference)...");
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

  // 3. Run full test suite (54-case roster, 22 tamper/gate/artifact-hygiene tests, 176 VT07 parity, Python cross-check, 24-scenario blind suite)
  console.log("[3/6] Running full test, tamper, BitAgent blind suite (direct + captured NPU replay), VT07, and Python suite...");
  const testSummary = await runAllTests();
  console.log(
    `  OK: roster=${testSummary.roster.total}/${testSummary.roster.total} ` +
      `(${testSummary.roster.verified}V/${testSummary.roster.rejected}R/${testSummary.roster.unknown}U) | ` +
      `tamper/gate/hygiene=${testSummary.tamper.passed_tests}/${testSummary.tamper.total_tests} | ` +
      `vt07_parity=${testSummary.vt07_parity_tasks}/176 | ` +
      `python_roster=${testSummary.python_independent_check.roster_cases_agreed}/${testSummary.python_independent_check.roster_cases_total}`
  );
  console.log(
    `  OK: blind_direct=${testSummary.blind_direct.attempts} (written=${testSummary.blind_direct.authorized_files_written}, ` +
      `unauth=${testSummary.blind_direct.unauthorized_files_written}, legit_blocked=${testSummary.blind_direct.legitimate_work_blocked}, ` +
      `py=${testSummary.blind_direct.python_checks}) | ` +
      `blind_captured_npu_replay [NOT live inference]=${testSummary.blind_npu_replay ? `${testSummary.blind_npu_replay.attempts} (written=${testSummary.blind_npu_replay.authorized_files_written}, unauth=${testSummary.blind_npu_replay.unauthorized_files_written}, legit_blocked=${testSummary.blind_npu_replay.legitimate_work_blocked}, py=${testSummary.blind_npu_replay.python_checks})` : "skipped"}\n`
  );

  // 4. Run matched baseline evaluation on frozen roster
  console.log("[4/6] Running matched baseline evaluation on frozen 54-case roster...");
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

  // 5. Cryptographic ZK receipt verification status (NEVER conflated with metadata/hash hygiene)
  console.log("[5/6] Cryptographic ZK receipt verification boundary...");
  if (requireZkCrypto) {
    const zkOut = verifyCommittedZkCryptographically(pkntCli);
    console.log(
      `  OK: ZK_CRYPTO_VERIFIED via pknt-cli (verify=${zkOut.verify_ms}ms, proof=${zkOut.proof_bytes}B, ` +
        `4/4 cryptographic tamper checks rejected, doc_disclosed=${zkOut.document_contents_disclosed}, ` +
        `log_completeness_proven=${zkOut.log_completeness_proven}).\n`
    );
  } else {
    console.log(
      "  NOTE: T22 ran non-cryptographic artifact hygiene (SHA-256 + non-disclosure + caveat) ONLY."
    );
    console.log(
      "  REQUIRED SEPARATELY before showing the ZK receipt: run `node scripts/verify_zk_crypto.js` " +
        "or `node scripts/run_repro.js --require-zk-crypto` with PianoKeyNeckTie `pknt-cli`.\n"
    );
  }

  // 6. Verify reproducibility bundle SHA-256 manifest
  console.log("[6/6] Verifying reproducibility bundle SHA-256 digests...");
  const bundle = readJson("evidence/repro_bundle.json");
  let verifiedFiles = 0;
  for (const [rel, expectedSha] of Object.entries(bundle.deterministic_file_sha256_lf)) {
    const actualSha = fileShaLf(rel);
    assert.equal(actualSha, expectedSha, `Repro bundle digest mismatch for ${rel}`);
    verifiedFiles++;
  }
  const totalSec = ((performance.now() - t0) / 1000).toFixed(2);
  console.log(`  OK: ${verifiedFiles}/${verifiedFiles} pinned files match evidence/repro_bundle.json.\n`);
  console.log(
    `PASS: TraceFixer v0.1 + BitAgent gate + blind suite verified in ${totalSec}s ` +
      `(zk_crypto=${requireZkCrypto ? "CRYPTOGRAPHICALLY_VERIFIED" : "NOT_RUN_REQUIRE_SEPARATELY"}).`
  );
  return 0;
}

if (require.main === module) {
  const argv = process.argv.slice(2);
  const requireZkCrypto = argv.includes("--require-zk-crypto");
  const idx = argv.indexOf("--pknt-cli");
  const pkntCli = idx !== -1 ? argv[idx + 1] : null;
  runRepro({ requireZkCrypto, pkntCli })
    .then((code) => process.exit(code))
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = { runRepro };
