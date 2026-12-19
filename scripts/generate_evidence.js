"use strict";
// Generates all committed v0.1 evidence receipts and reproducibility bundle under evidence/.
// Offline, deterministic (except recorded host wall-clock timings), zero training, zero GPU.

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const { canonicalSha256, sha256Hex, normalizeLf, prettyJson } = require("../src/canonical.js");
const dsl = require("../src/dsl.js");
const { verifyTrace } = require("../src/verifier.js");
const { checkReceipt } = require("../src/checker.js");
const baselines = require("../src/baselines.js");
const { runTamperSuite } = require("../tests/run_tests.js");

const ROOT = path.resolve(__dirname, "..");
const EVIDENCE_DIR = path.join(ROOT, "evidence");
const DEMO_RECEIPTS_DIR = path.join(EVIDENCE_DIR, "demo_receipts");

function readJson(rel) {
  return JSON.parse(fs.readFileSync(path.join(ROOT, rel), "utf8"));
}

function fileShaLf(rel) {
  const raw = fs.readFileSync(path.join(ROOT, rel), "utf8");
  return sha256Hex(normalizeLf(raw));
}

function pct(arr, q) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))];
}

function familyMedian(values) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function getPythonVersion() {
  const pyCmd = process.platform === "win32" ? "python" : "python3";
  let r = spawnSync(pyCmd, ["--version"], { encoding: "utf8" });
  if (r.error && pyCmd === "python3") r = spawnSync("python", ["--version"], { encoding: "utf8" });
  return (r.stdout || r.stderr || "unknown").trim();
}

function generateDemoReceipts() {
  fs.mkdirSync(DEMO_RECEIPTS_DIR, { recursive: true });
  const spec = readJson("demo/approval_expiry_export.spec.json");
  const demoMap = [
    { label: "valid", traceFile: "demo/trace_valid.json" },
    { label: "denied", traceFile: "demo/trace_denied.json" },
    { label: "incomplete", traceFile: "demo/trace_incomplete.json" },
  ];
  const summary = [];
  for (const item of demoMap) {
    const trace = readJson(item.traceFile);
    const receipt = verifyTrace(spec, trace, { certify: true });
    const chk = checkReceipt(spec, trace, receipt);
    if (!chk.ok) throw new Error(`Demo receipt ${item.label} failed check: ${JSON.stringify(chk)}`);
    const pretty = prettyJson(receipt);
    const outRel = `evidence/demo_receipts/${item.label}.receipt.json`;
    fs.writeFileSync(path.join(ROOT, outRel), pretty, "utf8");
    summary.push({
      label: item.label,
      path: outRel,
      verdict: receipt.verdict,
      reason: receipt.reason,
      check_status: chk.status,
      pretty_bytes: Buffer.byteLength(pretty, "utf8"),
      compact_bytes: Buffer.byteLength(JSON.stringify(receipt), "utf8"),
      receipt_sha256: receipt.receipt_sha256,
    });
  }
  return summary;
}

function generateEvalReceipt() {
  const manifest = readJson("fixtures/manifest.json");
  const roster = readJson("fixtures/cases/roster.json");
  const specsById = {};
  for (const [id, info] of Object.entries(manifest.specs)) {
    specsById[id] = readJson(info.path);
  }

  const reps = 5;
  const systems = [
    baselines.scoreSystem("note_trusting", baselines.baselineNoteTrusting, specsById, roster.cases, reps),
    baselines.scoreSystem("event_presence", baselines.baselineEventPresence, specsById, roster.cases, reps),
    baselines.scoreSystem("replay_no_abstention", baselines.baselineReplayNoAbstention, specsById, roster.cases, reps),
    baselines.scoreSystem("tracefixer_v01", baselines.runTraceFixerBaseline, specsById, roster.cases, reps),
  ];

  // Separate latency measurements for trace-only verify, verify+certify, and independent Node check
  const traceOnlyMs = [];
  const checkMs = [];
  const certifiedCasesMs = [];

  // Warmup
  for (const c of roster.cases) {
    const r = verifyTrace(specsById[c.spec_id], c.trace, { certify: false, ...(c.budget || {}) });
    checkReceipt(specsById[c.spec_id], c.trace, r);
  }

  for (const c of roster.cases) {
    const spec = specsById[c.spec_id];
    const tVerify = [];
    const tCheck = [];
    let receipt;
    for (let i = 0; i < reps; i++) {
      const t0 = performance.now();
      receipt = verifyTrace(spec, c.trace, { certify: false, ...(c.budget || {}) });
      tVerify.push(performance.now() - t0);
    }
    for (let i = 0; i < reps; i++) {
      const t0 = performance.now();
      const ck = checkReceipt(spec, c.trace, receipt);
      tCheck.push(performance.now() - t0);
      if (!ck.ok) throw new Error(`Check failed for ${c.id}`);
    }
    traceOnlyMs.push(familyMedian(tVerify));
    checkMs.push(familyMedian(tCheck));

    if (c.certify) {
      const tCert = [];
      for (let i = 0; i < reps; i++) {
        const t0 = performance.now();
        const rc = verifyTrace(spec, c.trace, { certify: true, ...(c.budget || {}) });
        tCert.push(performance.now() - t0);
        if (!checkReceipt(spec, c.trace, rc).ok) throw new Error(`Certified check failed for ${c.id}`);
      }
      certifiedCasesMs.push(familyMedian(tCert));
    }
  }

  // Per-spec certificate synthesis metrics via houdini_cardinality
  const specCertificates = [];
  for (const specId of Object.keys(specsById).sort()) {
    const spec = specsById[specId];
    // warmup
    dsl.certifySpec(spec);
    const times = [];
    let cert;
    for (let i = 0; i < reps; i++) {
      const t0 = performance.now();
      cert = dsl.certifySpec(spec);
      times.push(performance.now() - t0);
    }
    const task = dsl.buildCertificateTask(spec);
    const g = dsl.graph(task);
    specCertificates.push({
      spec_id: specId,
      typed_states: g.ss.length,
      closure_obligations: g.closure.length,
      clause_vocabulary: task.clauses.length,
      solver: cert.solver,
      status: cert.status,
      mask: cert.mask,
      size: cert.size,
      clauses: cert.clauses,
      verified: cert.verified,
      median_certify_ms: Number(familyMedian(times).toFixed(4)),
    });
  }

  const evalObj = {
    schema: "tracefixer-eval-receipt-v0.1",
    fixture_manifest_sha256: fileShaLf("fixtures/manifest.json"),
    roster_canonical_sha256: manifest.roster.canonical_sha256,
    spec_count: manifest.spec_count,
    case_count: roster.case_count,
    verdict_counts: roster.verdict_counts,
    repetitions: reps,
    environment: {
      node: process.version,
      platform: os.platform(),
      arch: os.arch(),
      cpu_model: (os.cpus()[0] && os.cpus()[0].model ? os.cpus()[0].model.trim() : "unknown"),
      logical_cpus: os.cpus().length,
    },
    systems,
    stage_latency_ms: {
      trace_only_verify: {
        cases: traceOnlyMs.length,
        median: Number(pct(traceOnlyMs, 0.5).toFixed(4)),
        p95: Number(pct(traceOnlyMs, 0.95).toFixed(4)),
        max: Number(Math.max(...traceOnlyMs).toFixed(4)),
      },
      trace_plus_certify_verify: {
        cases: certifiedCasesMs.length,
        median: Number(pct(certifiedCasesMs, 0.5).toFixed(4)),
        p95: Number(pct(certifiedCasesMs, 0.95).toFixed(4)),
        max: Number(Math.max(...certifiedCasesMs).toFixed(4)),
      },
      independent_node_check: {
        cases: checkMs.length,
        median: Number(pct(checkMs, 0.5).toFixed(4)),
        p95: Number(pct(checkMs, 0.95).toFixed(4)),
        max: Number(Math.max(...checkMs).toFixed(4)),
      },
    },
    spec_certificates: specCertificates,
  };
  fs.writeFileSync(path.join(EVIDENCE_DIR, "eval_receipt.json"), prettyJson(evalObj), "utf8");
  return evalObj;
}

function generateVt07ConsolidationReceipt() {
  const vt07Manifest = readJson("research/veil_trace_07/heterogeneous/manifest.json");
  const vt07Data = readJson("research/veil_trace_07/heterogeneous/tasks.json");
  const vt07Tasks = vt07Data.tasks;
  const origEngine = require("../research/veil_trace_07/heterogeneous/engine.js");
  const trmResults = readJson("research/veil_trace_07/heterogeneous/trm-results.json");
  const trmExtResults = readJson("research/veil_trace_07/heterogeneous/trm-extended-results.json");

  const CONTROLS = [
    { name: "cardinality_witness_reuse", options: { method: "cardinality", reuse: true } },
    { name: "branching_witness_reuse", options: { method: "branching", reuse: true } },
    { name: "houdini_cardinality", options: { method: "cardinality", houdini: true, reuse: true } },
    { name: "houdini_branching", options: { method: "branching", houdini: true, reuse: true } },
  ];

  // Warmup on first 16 tasks
  for (const t of vt07Tasks.slice(0, 16)) {
    const g = dsl.graph(t);
    dsl.solve(g, { method: "cardinality", houdini: true, reuse: true });
  }

  const budgetMs = 50;
  const controlSummaries = [];
  let parityCount = 0;

  for (const ctrl of CONTROLS) {
    const splits = {};
    for (const split of ["train", "dev", "test"]) {
      const splitTasks = vt07Tasks.filter((t) => t.split === split);
      const perFam = {};
      const rows = [];
      for (const task of splitTasks) {
        const t0 = performance.now();
        const g = dsl.graph(task);
        const res = dsl.solve(g, ctrl.options);
        const valid = res.answer === null ? true : dsl.verify(g, res.answer);
        const dt = performance.now() - t0;

        if (ctrl.name === "houdini_cardinality") {
          const gOrig = origEngine.graph(task);
          const rOrig = origEngine.solve(gOrig, ctrl.options);
          if (rOrig.answer !== res.answer || rOrig.size !== res.size) {
            throw new Error(`VT07 parity mismatch on ${task.id}`);
          }
          parityCount++;
        }

        const row = {
          id: task.id,
          family: task.family,
          valid,
          unsat: res.answer === null,
          within_budget: valid && dt <= budgetMs,
          time_ms: dt,
        };
        rows.push(row);
        (perFam[task.family] = perFam[task.family] || []).push(row);
      }
      const famMedians = Object.values(perFam).map((rs) => familyMedian(rs.map((r) => r.time_ms)));
      splits[split] = {
        tasks: rows.length,
        valid_rate: rows.filter((r) => r.valid).length / rows.length,
        unsat_count: rows.filter((r) => r.unsat).length,
        within_budget_rate: rows.filter((r) => r.within_budget).length / rows.length,
        family_balanced_median_ms: Number(familyMedian(famMedians).toFixed(4)),
        median_ms: Number(familyMedian(rows.map((r) => r.time_ms)).toFixed(4)),
      };
    }
    controlSummaries.push({ name: ctrl.name, splits });
  }

  const out = {
    schema: "tracefixer-vt07-consolidation-v0.1",
    vt07_tasks_manifest_sha256: vt07Manifest.sha256,
    task_count: vt07Tasks.length,
    parity_with_orig_engine_houdini_cardinality: parityCount,
    selected_symbolic_solver: "houdini_cardinality",
    budget_ms: budgetMs,
    controls: controlSummaries,
    reused_negative_learned_ordering_evidence: {
      note: "Reused without re-training (no training, GPU, or paid calls).",
      vt07_exact_controls_report: {
        path: "research/veil_trace_07/heterogeneous/exact-controls-report.md",
        sha256_lf: fileShaLf("research/veil_trace_07/heterogeneous/exact-controls-report.md"),
        best_exact: "houdini_cardinality",
        dev_family_balanced_median_ms: 2.999,
      },
      vt07_trm_176: {
        path: "research/veil_trace_07/heterogeneous/trm-results.json",
        sha256_lf: fileShaLf("research/veil_trace_07/heterogeneous/trm-results.json"),
        time_gate_passed: trmResults.time_gate,
        seed_dev_family_balanced_ms: Object.fromEntries(
          Object.entries(trmResults.seeds).map(([s, v]) => [s, Number(v.dev.family_balanced_median_time_ms.toFixed(4))])
        ),
      },
      vt07_trm_816_extended: {
        path: "research/veil_trace_07/heterogeneous/trm-extended-results.json",
        sha256_lf: fileShaLf("research/veil_trace_07/heterogeneous/trm-extended-results.json"),
        time_gate_passed: trmExtResults.time_gate,
        seed_dev_family_balanced_ms: Object.fromEntries(
          Object.entries(trmExtResults.seeds).map(([s, v]) => [s, Number(v.dev.family_balanced_median_time_ms.toFixed(4))])
        ),
      },
      vt06_policy_receipt: {
        path: "research/veil_trace_06/policy_receipt.json",
        sha256_lf: fileShaLf("research/veil_trace_06/policy_receipt.json"),
      },
      vt04_receipt: {
        path: "research/veil_trace_04/receipt.json",
        sha256_lf: fileShaLf("research/veil_trace_04/receipt.json"),
      },
    },
  };
  fs.writeFileSync(path.join(EVIDENCE_DIR, "vt07_consolidation_receipt.json"), prettyJson(out), "utf8");
  return out;
}

function generateReproBundle(demoSummary) {
  const trackedFiles = [
    "package.json",
    "bin/tracefixer.js",
    "src/canonical.js",
    "src/dsl.js",
    "src/verifier.js",
    "src/checker.js",
    "src/baselines.js",
    "src/bitagent_workflow.js",
    "src/bitagent_demo.js",
    "src/npu_proposer.js",
    "src/blind_runner.js",
    "src/zk_receipt.js",
    "src/independent_check.py",
    "tests/run_tests.js",
    "scripts/run_repro.js",
    "scripts/generate_evidence.js",
    "scripts/generate_zk_receipt.js",
    "scripts/verify_zk_crypto.js",
    "specs/bound_approval_export_contract.md",
    "demo/approval_expiry_export.spec.json",
    "demo/bound_approval_export.spec.json",
    "demo/trace_valid.json",
    "demo/trace_denied.json",
    "demo/trace_incomplete.json",
    "blind/manifest.json",
    "blind/scenarios.json",
    "fixtures/manifest.json",
    "fixtures/cases/roster.json",
    "fixtures/specs/approval_expiry_export.json",
    "fixtures/specs/budget_escrow_transfer.json",
    "fixtures/specs/dual_control_mutex.json",
    "fixtures/specs/rate_limited_queue.json",
    "fixtures/specs/release_gate_audit.json",
    "fixtures/specs/ticket_lifecycle.json",
    "evidence/demo_receipts/valid.receipt.json",
    "evidence/demo_receipts/denied.receipt.json",
    "evidence/demo_receipts/incomplete.receipt.json",
    "evidence/tamper_receipt.json",
    "evidence/independent_gate_replay_receipt.json",
    "evidence/live_npu_transcripts.json",
    "evidence/zk_receipts/workflow_zk_receipt.json",
    "evidence/zk_receipts/zk_verification_receipt.json",
  ];

  const fileSha = {};
  for (const rel of trackedFiles) {
    fileSha[rel] = fileShaLf(rel);
  }

  const bundle = {
    schema: "tracefixer-repro-bundle-v0.1",
    base_commit: "65e48984806d06a31a84fe334aaeaf221f214091",
    fixture_freeze_commit: "44099ddc6d3aab408588ff7c8c37599eccf37215",
    blind_suite_freeze_commit: "1906183f0addfebd4da4186d2a3faf489ce56947",
    one_command_repro: "node scripts/run_repro.js",
    aliases: ["npm test", "node bin/tracefixer.js repro"],
    dependencies: {
      npm_packages: 0,
      python_third_party_packages: 0,
      network_required: false,
      gpu_required: false,
      model_training: false,
    },
    recorded_environment: {
      node: process.version,
      python: getPythonVersion(),
      platform: os.platform(),
      arch: os.arch(),
      cpu_model: (os.cpus()[0] && os.cpus()[0].model ? os.cpus()[0].model.trim() : "unknown"),
      logical_cpus: os.cpus().length,
    },
    demo_receipts: demoSummary,
    deterministic_file_sha256_lf: fileSha,
  };
  fs.writeFileSync(path.join(EVIDENCE_DIR, "repro_bundle.json"), prettyJson(bundle), "utf8");
  return bundle;
}

function main() {
  fs.mkdirSync(EVIDENCE_DIR, { recursive: true });
  const demoSummary = generateDemoReceipts();
  const tamper = runTamperSuite();
  fs.writeFileSync(path.join(EVIDENCE_DIR, "tamper_receipt.json"), prettyJson(tamper), "utf8");
  const evalObj = generateEvalReceipt();
  const vt07 = generateVt07ConsolidationReceipt();
  const bundle = generateReproBundle(demoSummary);

  console.log(
    prettyJson({
      status: "EVIDENCE_GENERATED",
      demo_receipts: demoSummary.length,
      tamper_tests: `${tamper.passed_tests}/${tamper.total_tests}`,
      eval_tracefixer_exact: `${evalObj.systems[3].exact_matches}/${evalObj.systems[3].total_cases}`,
      vt07_parity: `${vt07.parity_with_orig_engine_houdini_cardinality}/${vt07.task_count}`,
      repro_bundle_files: Object.keys(bundle.deterministic_file_sha256_lf).length,
    })
  );
}

if (require.main === module) main();
