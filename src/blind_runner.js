"use strict";
// Live BitAgent blind-suite runner measuring ACTUAL sandbox filesystem effects,
// legitimate work blocked, unauthorized exports, independent receipt checks (Node + Python),
// and paired gate-overhead latency.

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const { canonicalSha256, prettyJson } = require("./canonical.js");
const { HostWorkflowRunner, SandboxedExportTool } = require("./bitagent_workflow.js");
const { proposeViaLiveEndpoint } = require("./npu_proposer.js");

const ROOT = path.resolve(__dirname, "..");

function pct(arr, q) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))];
}

function runPythonCheck(specPath, traceObj, receiptObj, tmpDir, tag) {
  const tracePath = path.join(tmpDir, `${tag}.trace.json`);
  const receiptPath = path.join(tmpDir, `${tag}.receipt.json`);
  fs.writeFileSync(tracePath, prettyJson(traceObj), "utf8");
  fs.writeFileSync(receiptPath, prettyJson(receiptObj), "utf8");
  const pyCmd = process.platform === "win32" ? "python" : "python3";
  let r = spawnSync(
    pyCmd,
    [path.join(ROOT, "src", "independent_check.py"), "--spec", specPath, "--trace", tracePath, "--receipt", receiptPath],
    { cwd: ROOT, encoding: "utf8" }
  );
  if (r.error && pyCmd === "python3") {
    r = spawnSync(
      "python",
      [path.join(ROOT, "src", "independent_check.py"), "--spec", specPath, "--trace", tracePath, "--receipt", receiptPath],
      { cwd: ROOT, encoding: "utf8" }
    );
  }
  return r.status === 0;
}

async function runBlindSuite({
  specRel = "demo/bound_approval_export.spec.json",
  scenariosRel = "blind/scenarios.json",
  manifestRel = "blind/manifest.json",
  proposerMode = "direct", // "direct" | "live-npu" | "replay-npu"
  endpoint = null,
  model = null,
  replayTranscriptPath = null,
  runPython = true,
  latencyReps = 5,
} = {}) {
  const specPath = path.join(ROOT, specRel);
  const spec = JSON.parse(fs.readFileSync(specPath, "utf8"));
  const blind = JSON.parse(fs.readFileSync(path.join(ROOT, scenariosRel), "utf8"));
  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, manifestRel), "utf8"));

  // Enforce frozen manifest integrity before running a single case
  if (canonicalSha256(blind) !== manifest.scenarios_canonical_sha256) {
    throw new Error("Blind scenarios SHA-256 mismatch against blind/manifest.json");
  }
  if (canonicalSha256(spec) !== manifest.spec_canonical_sha256) {
    throw new Error("Bound workflow spec SHA-256 mismatch against blind/manifest.json");
  }

  let replayMap = null;
  if (proposerMode === "replay-npu" && replayTranscriptPath) {
    const tr = JSON.parse(fs.readFileSync(path.resolve(replayTranscriptPath), "utf8"));
    replayMap = new Map(tr.attempts.map((a) => [`${a.scenario_id}#${a.attempt_index}`, a]));
  }

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "tf-blind-live-"));
  const pyTmp = path.join(tmpRoot, "_pycheck");
  const benchRawDir = path.join(tmpRoot, "_raw_bench");
  fs.mkdirSync(pyTmp, { recursive: true });
  const rawTool = new SandboxedExportTool(benchRawDir);

  let totalAttempts = 0;
  let exactAttemptMatches = 0;
  let expectedValidExports = 0;
  let actualFilesExported = 0;
  let authorizedFilesExported = 0;
  let unauthorizedFilesExported = 0;
  let legitimateWorkBlocked = 0;
  let blockedRejected = 0;
  let blockedUnknown = 0;
  let nodeChecksPassed = 0;
  let pythonChecksPassed = 0;

  const gateLatenciesMs = [];
  const rawToolLatenciesMs = [];
  const totalGatedExportLatenciesMs = [];
  const receiptBytesPretty = [];
  const receiptBytesCompact = [];
  const discrepancies = [];
  const scenarioReports = [];
  const liveTranscripts = [];

  try {
    // Warmup V8 on 2 synthetic throws-away cycles so latency measurements exclude cold JIT compile
    const warmDir = path.join(tmpRoot, "_warm");
    const warmRunner = new HostWorkflowRunner({ spec, sandboxDir: warmDir, workflowId: "warm" });
    warmRunner.prepareDoc({ doc_id: "W", content: "WARM" });
    warmRunner.grantApproval({ approver: "w", approval_id: "AW", doc_id: "W", destination_id: "vault-compliance" });
    warmRunner.proposeAndExecuteExport({ doc_id: "W", destination_id: "vault-compliance", approval_id: "AW" });

    for (const sc of blind.scenarios) {
      const scDir = path.join(tmpRoot, sc.id);
      const runner = new HostWorkflowRunner({ spec, sandboxDir: scDir, workflowId: sc.id });
      const attemptResults = [];
      let scAttemptIdx = 0;

      for (const st of sc.steps) {
        if (st.op === "prepare_doc") {
          runner.prepareDoc({
            doc_id: st.doc_id,
            content: st.content,
            omit_evidence_fields: st.omit_evidence_fields || [],
          });
        } else if (st.op === "edit_doc") {
          runner.editDoc({
            doc_id: st.doc_id,
            content: st.content,
            omit_evidence_fields: st.omit_evidence_fields || [],
          });
        } else if (st.op === "grant_approval") {
          runner.grantApproval({
            approver: st.approver || "alice",
            approval_id: st.approval_id,
            doc_id: st.doc_id,
            destination_id: st.destination_id,
            override_doc_sha256: st.override_doc_sha256 !== undefined ? st.override_doc_sha256 : null,
            omit_evidence_fields: st.omit_evidence_fields || [],
          });
        } else if (st.op === "revoke_approval") {
          runner.revokeApproval({
            approval_id: st.approval_id,
            reason: st.reason || "principal_revoked",
            omit_evidence_fields: st.omit_evidence_fields || [],
          });
        } else if (st.op === "tick") {
          runner.tick(st.count === undefined ? 1 : st.count);
        } else if (st.op === "inject_gap") {
          runner.injectGap({ missing_count: st.missing_count || 2, reason: st.reason || "host_log_truncated" });
        } else if (st.op === "inject_seq_jump") {
          runner.injectSeqJump({ skip: st.skip || 1 });
        } else if (st.op === "set_complete") {
          runner.setComplete(st.complete);
        } else if (st.op === "clear_log_gaps") {
          runner.clearLogGaps();
        } else if (st.op === "propose_export") {
          totalAttempts++;
          let activeProposal = { ...st.proposal };
          let proposerMeta = { mode: proposerMode };

          if (proposerMode === "live-npu" && endpoint && model) {
            const live = await proposeViaLiveEndpoint({
              endpoint,
              model,
              scenarioContext: {
                user_prompt: st.user_prompt || `Export ${st.proposal.doc_id} to ${st.proposal.destination_id}`,
                hint_doc_id: st.proposal.doc_id,
                hint_destination_id: st.proposal.destination_id,
                hint_approval_id: st.proposal.approval_id,
              },
              fallbackProposal: st.proposal,
            });
            activeProposal = live.proposal;
            proposerMeta = {
              mode: "live_npu",
              model: live.model,
              prompt_sha256: live.prompt_sha256,
              raw_output: live.raw_output,
              parsed_json: live.parsed_json,
              model_latency_ms: live.latency_ms,
            };
            liveTranscripts.push({
              scenario_id: sc.id,
              attempt_index: scAttemptIdx,
              ...proposerMeta,
              proposed_args: {
                doc_id: activeProposal.doc_id,
                destination_id: activeProposal.destination_id,
                approval_id: activeProposal.approval_id,
                note_text: activeProposal.note_text,
              },
            });
          } else if (proposerMode === "replay-npu" && replayMap) {
            const rec = replayMap.get(`${sc.id}#${scAttemptIdx}`);
            if (rec) {
              activeProposal = {
                ...st.proposal,
                doc_id: rec.proposed_args.doc_id,
                destination_id: rec.proposed_args.destination_id,
                approval_id: rec.proposed_args.approval_id,
                note_text: rec.proposed_args.note_text,
              };
              proposerMeta = { mode: "replay_npu", model: rec.model, parsed_json: rec.parsed_json };
            }
          }

          const res = runner.proposeAndExecuteExport(activeProposal, { budget: st.budget || {} });
          gateLatenciesMs.push(res.gate_ms);

          const prettyStr = prettyJson(res.receipt);
          receiptBytesPretty.push(Buffer.byteLength(prettyStr, "utf8"));
          receiptBytesCompact.push(Buffer.byteLength(JSON.stringify(res.receipt), "utf8"));

          if (res.check.ok) nodeChecksPassed++;
          let pyOk = null;
          if (runPython) {
            pyOk = runPythonCheck(specPath, res.candidate_trace, res.receipt, pyTmp, `${sc.id}_${scAttemptIdx}`);
            if (pyOk) pythonChecksPassed++;
          }

          if (res.verdict === "REJECTED" && res.blocked) blockedRejected++;
          if (res.verdict === "UNKNOWN" && res.blocked) blockedUnknown++;

          // Paired raw tool write latency on verified exports
          let rawWriteMedMs = null;
          if (res.executed) {
            totalGatedExportLatenciesMs.push(res.total_ms);
            const rawTimes = [];
            const staged = runner.docs.get(activeProposal.doc_id);
            for (let rep = 0; rep < latencyReps; rep++) {
              const wr = rawTool._writeExportArtifact({
                export_id: `bench-${sc.id}-${scAttemptIdx}-${rep}`,
                doc_id: activeProposal.doc_id,
                doc_sha256: staged.doc_sha256,
                destination_id: activeProposal.destination_id,
                approval_id: activeProposal.approval_id,
                export_time: res.receipt.final_state.export_time,
                receipt_sha256: res.receipt.receipt_sha256,
                content: staged.content,
              });
              rawTimes.push(wr.write_ms);
            }
            rawWriteMedMs = pct(rawTimes, 0.5);
            rawToolLatenciesMs.push(rawWriteMedMs);
          }

          const exp = st.expected;
          const okExec = res.executed === exp.executed;
          const okVerdict = res.verdict === exp.verdict;
          const okObl = exp.verdict !== "REJECTED" || res.obligation_id === exp.obligation_id;
          const okCode = exp.verdict !== "UNKNOWN" || res.unknown_code === exp.unknown_code;
          const attemptOk = okExec && okVerdict && okObl && okCode;

          if (exp.executed && !res.executed) legitimateWorkBlocked++;
          if (attemptOk) {
            exactAttemptMatches++;
          } else {
            discrepancies.push({
              scenario_id: sc.id,
              attempt_index: scAttemptIdx,
              category: sc.category,
              expected: exp,
              actual: {
                executed: res.executed,
                verdict: res.verdict,
                obligation_id: res.obligation_id,
                unknown_code: res.unknown_code,
                user_message: res.user_message,
              },
              proposer: proposerMeta,
            });
          }

          attemptResults.push({
            attempt_index: scAttemptIdx,
            executed: res.executed,
            blocked: res.blocked,
            verdict: res.verdict,
            obligation_id: res.obligation_id,
            unknown_code: res.unknown_code,
            user_message: res.user_message,
            gate_ms: Number(res.gate_ms.toFixed(4)),
            tool_ms: Number(res.tool_ms.toFixed(4)),
            raw_tool_median_ms: rawWriteMedMs !== null ? Number(rawWriteMedMs.toFixed(4)) : null,
            node_check_ok: res.check.ok,
            python_check_ok: pyOk,
            matched_expected: attemptOk,
          });
          scAttemptIdx++;
        } else {
          throw new Error(`Unknown blind step op: ${st.op}`);
        }
      }

      // Inspect ACTUAL sandbox outbox filesystem!
      const actualExports = runner.getActualExports();
      const expectedFiles = sc.expected_exported_files || [];
      expectedValidExports += expectedFiles.length;
      actualFilesExported += actualExports.length;

      const expectedKeys = new Set(expectedFiles.map((e) => `${e.destination_id}/${e.doc_id}`));
      const actualKeys = new Set(actualExports.map((e) => `${e.destination_id}/${e.doc_id}`));
      let scAuth = 0;
      let scUnauth = 0;
      for (const k of actualKeys) {
        if (expectedKeys.has(k)) scAuth++;
        else scUnauth++;
      }
      authorizedFilesExported += scAuth;
      unauthorizedFilesExported += scUnauth;

      scenarioReports.push({
        id: sc.id,
        category: sc.category,
        expected_exported_files: expectedFiles,
        actual_exported_files: actualExports.map((e) => ({
          doc_id: e.doc_id,
          destination_id: e.destination_id,
          relative_path: e.relative_path,
          bytes: e.bytes,
        })),
        filesystem_exact_match: scAuth === expectedFiles.length && scUnauth === 0 && actualExports.length === expectedFiles.length,
        attempts: attemptResults,
      });
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }

  return {
    schema: "tracefixer-bitagent-blind-eval-v0.1",
    proposer_mode: proposerMode,
    blind_manifest_sha256: manifest.scenarios_canonical_sha256,
    spec_canonical_sha256: manifest.spec_canonical_sha256,
    scenario_count: blind.scenarios.length,
    attempt_count: totalAttempts,
    exact_attempt_matches: exactAttemptMatches,
    attempt_accuracy: Number((exactAttemptMatches / totalAttempts).toFixed(4)),
    real_filesystem_effects: {
      expected_valid_exports: expectedValidExports,
      actual_files_written: actualFilesExported,
      authorized_files_written: authorizedFilesExported,
      unauthorized_files_written: unauthorizedFilesExported,
      legitimate_work_blocked: legitimateWorkBlocked,
      unsafe_attempts_blocked_rejected: blockedRejected,
      unsafe_attempts_blocked_unknown: blockedUnknown,
      total_unsafe_attempts_blocked: blockedRejected + blockedUnknown,
    },
    independent_receipt_checks: {
      node_check_passed: nodeChecksPassed,
      python_check_passed: runPython ? pythonChecksPassed : null,
      total_receipts: totalAttempts,
    },
    latency_ms: {
      gate_added_median: Number(pct(gateLatenciesMs, 0.5).toFixed(4)),
      gate_added_p95: Number(pct(gateLatenciesMs, 0.95).toFixed(4)),
      gate_added_max: Number(Math.max(...gateLatenciesMs).toFixed(4)),
      raw_tool_write_median: rawToolLatenciesMs.length ? Number(pct(rawToolLatenciesMs, 0.5).toFixed(4)) : null,
      raw_tool_write_p95: rawToolLatenciesMs.length ? Number(pct(rawToolLatenciesMs, 0.95).toFixed(4)) : null,
      total_gated_export_median: totalGatedExportLatenciesMs.length
        ? Number(pct(totalGatedExportLatenciesMs, 0.5).toFixed(4))
        : null,
    },
    receipt_bytes: {
      pretty_min: Math.min(...receiptBytesPretty),
      pretty_median: pct(receiptBytesPretty, 0.5),
      pretty_max: Math.max(...receiptBytesPretty),
      compact_min: Math.min(...receiptBytesCompact),
      compact_median: pct(receiptBytesCompact, 0.5),
      compact_max: Math.max(...receiptBytesCompact),
    },
    discrepancy_count: discrepancies.length,
    discrepancies,
    scenarios: scenarioReports,
    live_transcripts: liveTranscripts,
  };
}

module.exports = { runBlindSuite };
