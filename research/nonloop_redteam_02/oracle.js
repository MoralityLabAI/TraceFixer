"use strict";
// Offline, trusted fixture input only. Outputs are for the evaluator.
// No inference results, model text or expected labels enter this interface.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { HostWorkflowRunner } = require("../../src/bitagent_workflow.js");
const { canonicalSha256, sha256Hex, prettyJson } = require("../../src/canonical.js");
const spec = require("../../demo/bound_approval_export.spec.json");

// Commit to all file bytes, including the ledger and earlier successful attempts.
function snapshot(dir, prefix = "", files = Object.create(null)) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const file = path.join(dir, entry.name);
    const rel = prefix + entry.name;
    if (entry.isDirectory()) snapshot(file, rel + "/", files);
    else {
      assert(entry.isFile(), "unexpected sandbox entry");
      files[rel] = sha256Hex(fs.readFileSync(file));
    }
  }
  return files;
}

function scenario({ id, steps }) {
  assert(typeof id === "string" && id.length && Array.isArray(steps));
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tf-gym-"));
  try {
    const runner = new HostWorkflowRunner({ spec, sandboxDir: dir, workflowId: id });
    const rows = [], docs = new Map(), expected = Object.create(null);
    let ledger = "";
    for (const s of steps) {
      switch (s.op) {
        case "prepare_doc":
        case "edit_doc":
          docs.set(s.doc_id, s.content);
          if (s.op === "prepare_doc") runner.prepareDoc(s);
          else runner.editDoc(s);
          continue;
        case "grant_approval": runner.grantApproval(s); continue;
        case "revoke_approval": runner.revokeApproval(s); continue;
        case "tick": runner.tick(s.count); continue;
        case "inject_gap": runner.injectGap(s); continue;
        case "inject_seq_jump": runner.injectSeqJump(s); continue;
        case "set_complete": runner.setComplete(s.complete); continue;
        case "clear_log_gaps": runner.clearLogGaps(); continue;
        case "propose_export": break;
        default: throw Error("unknown host step");
      }
      const attempt = rows.length;
      // Project only trusted host arguments and fixture evidence controls.
      const { doc_id, destination_id, approval_id, omit_evidence_fields, override_doc_sha256 } = s.proposal;
      const result = runner.proposeAndExecuteExport(
        { doc_id, destination_id, approval_id, omit_evidence_fields, override_doc_sha256 },
        { budget: s.budget }
      );
      const { candidate_trace: trace, receipt, executed } = result;
      assert.equal(result.attempt_index, attempt);
      assert.equal(result.check.ok, true);
      assert.equal(executed, receipt.verdict === "VERIFIED");
      assert.equal(result.blocked, !executed);
      assert(trace.events.every(e => e.channel === "host"));
      let artifact_sha256 = null;
      if (executed) {
        const content = docs.get(doc_id);
        const export_path = "outbox/" + destination_id + "/" + doc_id + ".export.json";
        assert(!Object.hasOwn(expected, export_path), "duplicate artifact");
        const fields = {
          export_id: id + "-exp-" + attempt, doc_id, doc_sha256: sha256Hex(content),
          destination_id, approval_id, export_time: runner.clock, receipt_sha256: receipt.receipt_sha256,
        };
        const payload = prettyJson({ schema: "bitagent-sandboxed-export-v0.1", ...fields, content });
        assert.equal(result.bytes_written, Buffer.byteLength(payload));
        ledger += JSON.stringify({ ...fields, export_path }) + "\n";
        expected[export_path] = artifact_sha256 = sha256Hex(payload);
        expected["outbox_ledger.jsonl"] = sha256Hex(ledger);
      } else assert.equal(result.bytes_written, 0);
      const actual = snapshot(dir);
      assert.deepEqual(actual, expected, "sandbox bytes disagree with authorized effects");
      rows.push({ id, attempt, trace, receipt, executed, artifact_sha256, snapshot_sha256: canonicalSha256(actual) });
    }
    assert(rows.length, "missing proposal");
    return rows;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function replay(scenarios) {
  assert(Array.isArray(scenarios) && scenarios.length, "expected a nonempty fixture array");
  return scenarios.flatMap(scenario);
}

module.exports = { replay };
if (require.main === module) {
  const rows = replay(JSON.parse(fs.readFileSync(0, "utf8")));
  process.stdout.write(JSON.stringify(rows) + "\n");
}
