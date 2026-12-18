#!/usr/bin/env node
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { prettyJson } = require("../src/canonical.js");
const { verifyTrace } = require("../src/verifier.js");
const { checkReceipt } = require("../src/checker.js");
const baselines = require("../src/baselines.js");

const ROOT = path.resolve(__dirname, "..");

const HELP = `TraceFixer v0.1 — replay and verify bounded workflows (synthetic tool effects only)

Usage:
  node bin/tracefixer.js verify --spec <spec.json> --trace <trace.json> [options]
  node bin/tracefixer.js check  --spec <spec.json> --trace <trace.json> --receipt <receipt.json>
  node bin/tracefixer.js demo   [--out-dir <dir>]
  node bin/tracefixer.js eval   [--out <eval.json>] [--reps <N>]
  node bin/tracefixer.js repro

Verify options:
  --out <path>                Write receipt JSON to file (default: stdout)
  --certify                   Also run houdini_cardinality spec certificate search
  --budget-ms <N>             Cooperative wall-clock budget in ms (default: 250)
  --max-steps <N>             Deterministic step budget (default: 1000)
  --max-solver-checks <N>     Deterministic solver obligation-check budget (default: 100000)
  --compact                   Emit compact single-line JSON

Exit codes:
  verify: 0 = VERIFIED, 2 = REJECTED, 3 = UNKNOWN, 1 = error
  check:  0 = CHECK_PASS, 4 = CHECK_FAIL, 1 = error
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

function main() {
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
    else if (cmd === "eval") code = runEval(args);
    else if (cmd === "repro") {
      const { runRepro } = require(path.join(ROOT, "scripts", "run_repro.js"));
      code = runRepro();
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
