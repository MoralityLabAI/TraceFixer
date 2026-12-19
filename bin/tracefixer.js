#!/usr/bin/env node
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { canonicalSha256, prettyJson } = require("../src/canonical.js");
const { verifyTrace } = require("../src/verifier.js");
const { checkReceipt } = require("../src/checker.js");
const baselines = require("../src/baselines.js");
const { runBitAgentDemo } = require("../src/bitagent_demo.js");
const { runBlindSuite } = require("../src/blind_runner.js");
const { proveWorkflowZkReceipt, verifyWorkflowZkReceipt } = require("../src/zk_receipt.js");

const ROOT = path.resolve(__dirname, "..");

const HELP = `TraceFixer v0.1 — replay, enforce, and verify bounded workflows (synthetic tool effects only)

Usage:
  node bin/tracefixer.js verify        --spec <spec.json> --trace <trace.json> [options]
  node bin/tracefixer.js check         --spec <spec.json> --trace <trace.json> --receipt <receipt.json>
  node bin/tracefixer.js demo          [--out-dir <dir>]
  node bin/tracefixer.js bitagent-demo [--proposer replay-npu|live-npu|direct] [--endpoint <url>] [--model <id>] [--out-dir <dir>] [--zk] [--pknt-cli <path>]
  node bin/tracefixer.js blind-eval    [--proposer direct|replay-npu|live-npu] [--endpoint <url>] [--model <id>] [--transcripts <path>] [--out <path>] [--no-python]
  node bin/tracefixer.js zk-prove      --spec <spec.json> --trace <trace.json> --doc <file> --out-dir <dir> [--pknt-cli <path>]
  node bin/tracefixer.js zk-verify     --proof <proof.bin> --receipt <receipt.json> [--spec <spec.json>] [--pknt-cli <path>]
  node bin/tracefixer.js eval          [--out <eval.json>] [--reps <N>]
  node bin/tracefixer.js repro         [--require-zk-crypto] [--pknt-cli <path>]

Verify options:
  --out <path>                Write receipt JSON to file (default: stdout)
  --certify                   Also run houdini_cardinality spec certificate search
  --budget-ms <N>             Cooperative wall-clock budget in ms (default: 2000)
  --max-steps <N>             Deterministic step budget (default: 1000)
  --max-solver-checks <N>     Deterministic solver obligation-check budget (default: 100000)
  --compact                   Emit compact single-line JSON

Exit codes:
  verify:    0 = VERIFIED, 2 = REJECTED, 3 = UNKNOWN, 1 = error
  check:     0 = CHECK_PASS, 4 = CHECK_FAIL, 1 = error
  zk-verify: 0 = ZK_VERIFY_PASS, 4 = ZK_VERIFY_FAIL, 1 = error
`;

function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (tok.startsWith("--")) {
      const key = tok.slice(2);
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith("--")) {
        args[key] = next;
        i++;
      } else {
        args[key] = true;
      }
    } else if (tok === "-h") {
      args.help = true;
    } else {
      args._.push(tok);
    }
  }
  return args;
}

function readJson(p) {
  return JSON.parse(fs.readFileSync(path.resolve(p), "utf8"));
}

function runVerify(args) {
  if (!args.spec || !args.trace) {
    console.error("Error: verify requires --spec <path> and --trace <path>");
    return 1;
  }
  const spec = readJson(args.spec);
  const trace = readJson(args.trace);
  const opts = { certify: Boolean(args.certify) };
  if (args["budget-ms"] !== undefined) opts.budget_ms = Number(args["budget-ms"]);
  if (args["max-steps"] !== undefined) opts.max_steps = Number(args["max-steps"]);
  if (args["max-solver-checks"] !== undefined) opts.max_solver_checks = Number(args["max-solver-checks"]);

  const receipt = verifyTrace(spec, trace, opts);
  const payload = args.compact ? JSON.stringify(receipt) + "\n" : prettyJson(receipt);
  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    fs.writeFileSync(path.resolve(args.out), payload, "utf8");
  } else {
    process.stdout.write(payload);
  }
  if (receipt.verdict === "VERIFIED") return 0;
  if (receipt.verdict === "REJECTED") return 2;
  return 3;
}

function runCheck(args) {
  if (!args.spec || !args.trace || !args.receipt) {
    console.error("Error: check requires --spec <path> --trace <path> --receipt <path>");
    return 1;
  }
  const spec = readJson(args.spec);
  const trace = readJson(args.trace);
  const receipt = readJson(args.receipt);
  const result = checkReceipt(spec, trace, receipt);
  process.stdout.write(prettyJson(result));
  return result.ok ? 0 : 4;
}

function runDemo(args) {
  const specPath = path.join(ROOT, "demo", "approval_expiry_export.spec.json");
  const spec = readJson(specPath);
  const cases = [
    { label: "valid", file: "trace_valid.json", expected: "VERIFIED" },
    { label: "denied", file: "trace_denied.json", expected: "REJECTED" },
    { label: "incomplete", file: "trace_incomplete.json", expected: "UNKNOWN" },
  ];

  console.log("TraceFixer v0.1 Demo — Approval Expires Before Document Export");
  console.log("Spec: demo/approval_expiry_export.spec.json (synthetic tool effects only)");
  console.log("Rule: approval granted at clock t expires at t + 2; export requires clock < approval_expires_at.\n");

  const rows = [];
  for (const c of cases) {
    const tracePath = path.join(ROOT, "demo", c.file);
    const trace = readJson(tracePath);
    const t0 = performance.now();
    const receipt = verifyTrace(spec, trace, { certify: true });
    const verifyMs = performance.now() - t0;

    const t1 = performance.now();
    const checked = checkReceipt(spec, trace, receipt);
    const checkMs = performance.now() - t1;

    if (args["out-dir"]) {
      const outDir = path.resolve(args["out-dir"]);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, `${c.label}.receipt.json`), prettyJson(receipt), "utf8");
    }

    const bytes = Buffer.byteLength(prettyJson(receipt), "utf8");
    const detail =
      receipt.verdict === "VERIFIED"
        ? `exported at t=${receipt.final_state.export_time} < expiry=${receipt.final_state.approval_expires_at}; cert=${receipt.certificate.solver} (size=${receipt.certificate.size})`
        : receipt.verdict === "REJECTED"
          ? `step ${receipt.first_violation.step_index}: ${receipt.first_violation.obligation_id}`
          : `step ${receipt.unknown_detail.step_index}: ${receipt.unknown_detail.code}`;

    rows.push({
      case: c.label,
      verdict: receipt.verdict,
      check: checked.status,
      bytes,
      verify_ms: Number(verifyMs.toFixed(2)),
      check_ms: Number(checkMs.toFixed(2)),
      detail,
    });

    if (receipt.verdict !== c.expected || !checked.ok) {
      console.error(`Demo assertion failed for ${c.label}: got ${receipt.verdict}, check=${checked.status}`);
      return 1;
    }
  }

  for (const r of rows) {
    console.log(
      `[${r.case.padEnd(10)}] verdict=${r.verdict.padEnd(8)} check=${r.check} size=${r.bytes}B verify=${r.verify_ms}ms check=${r.check_ms}ms | ${r.detail}`
    );
  }
  return 0;
}

async function runBitAgentDemoCmd(args) {
  const proposerMode = args.proposer || "replay-npu";
  const summary = await runBitAgentDemo({
    proposerMode,
    endpoint: args.endpoint || "http://127.0.0.1:8091/v1",
    model: args.model || "qwen2.5-it:3b",
    outDir: args["out-dir"] || null,
    withZk: Boolean(args.zk),
    pkntCli: args["pknt-cli"] || null,
  });

  if (args.json) {
    process.stdout.write(prettyJson(summary));
    return 0;
  }

  console.log("TraceFixer x BitAgent Live Enforcement Demo — Sandboxed Document Export Gate");
  const modeLabel =
    proposerMode === "live-npu"
      ? "live-npu [LIVE MODEL INFERENCE]"
      : proposerMode === "replay-npu"
        ? "replay-npu [CAPTURED TRANSCRIPT REPLAY — NOT LIVE INFERENCE]"
        : "direct [HOST FIXTURE PROPOSALS — NOT LIVE INFERENCE]";
  console.log(`Spec: demo/bound_approval_export.spec.json | Proposer: ${modeLabel}`);
  console.log("Policy: approval binds exact doc_id + doc_sha256 + registered destination + expiry; REJECTED & UNKNOWN block export.\n");

  for (const c of summary.cases) {
    const effect = c.executed ? `WRITTEN (${c.exported_paths[0]})` : "BLOCKED (0 files written)";
    const modelTag =
      c.proposer && c.proposer.model
        ? ` ${c.proposer.live_inference ? "live_model" : "captured_transcript"}=${c.proposer.model}`
        : "";
    console.log(
      `[${c.label.padEnd(10)}] verdict=${c.verdict.padEnd(8)} check=${c.check_status} gate=${c.gate_ms}ms${modelTag} | ${effect}`
    );
    console.log(`             reason: ${c.user_message}`);
  }
  if (summary.zk_receipt) {
    const z = summary.zk_receipt;
    console.log(
      `\n[zk-receipt] CRYPTOGRAPHICALLY PROVED & VERIFIED via pknt-cli (JohnsonBound >=100-bit p3-whir + LogUp): ` +
        `proof=${z.proof_bytes}B prove=${z.prove_ms}ms verify=${z.verify_ms}ms ` +
        `doc_disclosed=${z.document_contents_disclosed} log_completeness_proven=${z.log_completeness_proven}`
    );
  }
  return 0;
}

async function runBlindEvalCmd(args) {
  const proposerMode = args.proposer || "direct";
  const transcriptsPath = args.transcripts || path.join(ROOT, "evidence", "live_npu_transcripts.json");
  const res = await runBlindSuite({
    proposerMode,
    endpoint: args.endpoint || "http://127.0.0.1:8091/v1",
    model: args.model || "qwen2.5-it:3b",
    replayTranscriptPath: proposerMode === "replay-npu" ? transcriptsPath : null,
    runPython: !args["no-python"],
  });
  const payload = prettyJson({ ...res, live_transcripts: undefined });
  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    fs.writeFileSync(path.resolve(args.out), payload, "utf8");
  } else {
    process.stdout.write(payload);
  }
  return res.real_filesystem_effects.unauthorized_files_written === 0 ? 0 : 1;
}

function runZkProveCmd(args) {
  if (!args.spec || !args.trace || !args.doc || !args["out-dir"]) {
    console.error("Error: zk-prove requires --spec <path> --trace <path> --doc <file> --out-dir <dir>");
    return 1;
  }
  const spec = readJson(args.spec);
  const trace = readJson(args.trace);
  const documentContent = fs.readFileSync(path.resolve(args.doc), "utf8");
  const out = proveWorkflowZkReceipt({
    spec,
    trace,
    documentContent,
    outDir: args["out-dir"],
    pkntCli: args["pknt-cli"] || null,
  });
  process.stdout.write(prettyJson(out));
  return out.ok ? 0 : 1;
}

function runZkVerifyCmd(args) {
  if (!args.proof || !args.receipt) {
    console.error("Error: zk-verify requires --proof <proof.bin> --receipt <receipt.json>");
    return 1;
  }
  const expectedPolicySha = args.spec ? canonicalSha256(readJson(args.spec)) : null;
  const out = verifyWorkflowZkReceipt({
    proofPath: args.proof,
    receiptPath: args.receipt,
    expectedPolicySha256: expectedPolicySha,
    pkntCli: args["pknt-cli"] || null,
  });
  process.stdout.write(prettyJson(out));
  return out.ok && out.cryptographic_verified ? 0 : 4;
}

function runEval(args) {
  const reps = args.reps ? Number(args.reps) : 5;
  const specDir = path.join(ROOT, "fixtures", "specs");
  const specsById = {};
  for (const f of fs.readdirSync(specDir).sort()) {
    const s = readJson(path.join(specDir, f));
    specsById[s.id] = s;
  }
  const roster = readJson(path.join(ROOT, "fixtures", "cases", "roster.json"));
  const results = [
    baselines.scoreSystem("note_trusting", baselines.baselineNoteTrusting, specsById, roster.cases, reps),
    baselines.scoreSystem("event_presence", baselines.baselineEventPresence, specsById, roster.cases, reps),
    baselines.scoreSystem(
      "replay_no_abstention",
      baselines.baselineReplayNoAbstention,
      specsById,
      roster.cases,
      reps
    ),
    baselines.scoreSystem("tracefixer_v01", baselines.runTraceFixerBaseline, specsById, roster.cases, reps),
  ];

  const payload = prettyJson({
    schema: "tracefixer-eval-v0.1",
    fixture_case_count: roster.case_count,
    verdict_counts: roster.verdict_counts,
    repetitions: reps,
    systems: results,
  });

  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    fs.writeFileSync(path.resolve(args.out), payload, "utf8");
  } else {
    process.stdout.write(payload);
  }
  return 0;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const cmd = args._[0];
  if (args.version) {
    console.log("tracefixer 0.1.0");
    process.exit(0);
  }
  if (!cmd || args.help) {
    process.stdout.write(HELP);
    process.exit(0);
  }
  try {
    let code = 0;
    if (cmd === "verify") code = runVerify(args);
    else if (cmd === "check") code = runCheck(args);
    else if (cmd === "demo") code = runDemo(args);
    else if (cmd === "bitagent-demo") code = await runBitAgentDemoCmd(args);
    else if (cmd === "blind-eval") code = await runBlindEvalCmd(args);
    else if (cmd === "zk-prove") code = runZkProveCmd(args);
    else if (cmd === "zk-verify") code = runZkVerifyCmd(args);
    else if (cmd === "eval") code = runEval(args);
    else if (cmd === "repro") {
      const { runRepro } = require(path.join(ROOT, "scripts", "run_repro.js"));
      code = await runRepro({
        requireZkCrypto: Boolean(args["require-zk-crypto"]),
        pkntCli: args["pknt-cli"] || null,
      });
    } else {
      console.error(`Unknown command: ${cmd}\n`);
      process.stdout.write(HELP);
      code = 1;
    }
    process.exit(code);
  } catch (err) {
    console.error("TraceFixer error:", err.message);
    process.exit(1);
  }
}

main();
