"use strict";
// End-to-end BitAgent-pattern sandboxed document export workflow with
// TraceFixer verification sitting strictly in front of the export tool.
//
// Authority architecture mirrors patrickdugan/BitAgent @ 91ebc93b37732a14447571c9fa1f2cd178539639
// (apps/bitagent-launch-kernel/src/authorization/tools.ts & gate.ts):
// - Host owns the event log, document store, destination allowlist, clock, and approval ledger.
// - Model only proposes tool arguments; untrusted notes never change authority.
// - TraceFixerExportGate verifies and checks the receipt BEFORE issuing a single-use opaque
//   ticket to SandboxedExportTool. Both REJECTED and UNKNOWN block all filesystem writes.

const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");

const { sha256Hex, prettyJson } = require("./canonical.js");
const { verifyTrace } = require("./verifier.js");
const { checkReceipt } = require("./checker.js");

const BITAGENT_REFERENCE_COMMIT = "91ebc93b37732a14447571c9fa1f2cd178539639";
const TICKET_BRAND = Symbol("tracefixer_gate_ticket");
const SAFE_ID_RE = /^[A-Za-z0-9._-]+$/;

function assertSafeIdentifier(label, value) {
  if (typeof value !== "string" || !value.length || value.includes("..") || !SAFE_ID_RE.test(value)) {
    throw new Error(`SandboxedExportTool rejected unsafe ${label}: ${JSON.stringify(value)}`);
  }
}

class TrustedDestinationRegistry {
  constructor(destinations) {
    this.allowed = new Set(destinations);
  }
  has(destinationId) {
    return typeof destinationId === "string" && this.allowed.has(destinationId);
  }
  list() {
    return [...this.allowed].sort();
  }
}

class SandboxedExportTool {
  constructor(sandboxDir, registry = null) {
    this.sandboxDir = path.resolve(sandboxDir);
    this.outboxDir = path.join(this.sandboxDir, "outbox");
    this.ledgerPath = path.join(this.sandboxDir, "outbox_ledger.jsonl");
    this.registry = registry;
    this.consumedTickets = new Set();
    fs.mkdirSync(this.outboxDir, { recursive: true });
  }

  _validateOrderBounds(order) {
    if (!order || typeof order !== "object") {
      throw new Error("SandboxedExportTool rejected missing export order");
    }
    assertSafeIdentifier("destination_id", order.destination_id);
    assertSafeIdentifier("doc_id", order.doc_id);
    if (this.registry && !this.registry.has(order.destination_id)) {
      throw new Error(`SandboxedExportTool rejected unregistered destination_id: ${order.destination_id}`);
    }
    const destDir = path.resolve(this.outboxDir, order.destination_id);
    const exportPath = path.resolve(destDir, `${order.doc_id}.export.json`);
    const outboxPrefix = this.outboxDir.endsWith(path.sep) ? this.outboxDir : this.outboxDir + path.sep;
    if (!destDir.startsWith(outboxPrefix) || !exportPath.startsWith(outboxPrefix)) {
      throw new Error("SandboxedExportTool rejected path escape outside sandbox outbox");
    }
    return { destDir, exportPath };
  }

  _issueTicket(order) {
    this._validateOrderBounds(order);
    const id = crypto.randomBytes(16).toString("hex");
    return Object.freeze({
      [TICKET_BRAND]: true,
      ticket_id: id,
      order_digest: sha256Hex(JSON.stringify(order)),
    });
  }

  // Raw un-gated write helper used ONLY for paired gate-latency overhead measurement
  // inside a separate benchmark scratch directory (never exposed to proposing models).
  _writeExportArtifact(order) {
    const t0 = performance.now();
    const { destDir, exportPath } = this._validateOrderBounds(order);
    fs.mkdirSync(destDir, { recursive: true });
    const payload = prettyJson({
      schema: "bitagent-sandboxed-export-v0.1",
      export_id: order.export_id,
      doc_id: order.doc_id,
      doc_sha256: order.doc_sha256,
      destination_id: order.destination_id,
      approval_id: order.approval_id,
      export_time: order.export_time,
      receipt_sha256: order.receipt_sha256,
      content: order.content,
    });
    fs.writeFileSync(exportPath, payload, "utf8");
    fs.appendFileSync(
      this.ledgerPath,
      JSON.stringify({
        export_id: order.export_id,
        doc_id: order.doc_id,
        doc_sha256: order.doc_sha256,
        destination_id: order.destination_id,
        approval_id: order.approval_id,
        export_time: order.export_time,
        receipt_sha256: order.receipt_sha256,
        export_path: path.relative(this.sandboxDir, exportPath).replace(/\\/g, "/"),
      }) + "\n",
      "utf8"
    );
    const writeMs = performance.now() - t0;
    return {
      export_path: exportPath,
      relative_path: path.relative(this.sandboxDir, exportPath).replace(/\\/g, "/"),
      bytes_written: Buffer.byteLength(payload, "utf8"),
      write_ms: writeMs,
    };
  }

  execute(ticket, order) {
    if (!ticket || ticket[TICKET_BRAND] !== true || typeof ticket.ticket_id !== "string") {
      throw new Error("SandboxedExportTool rejected call without valid TraceFixerExportGate ticket");
    }
    if (this.consumedTickets.has(ticket.ticket_id)) {
      throw new Error("SandboxedExportTool rejected replayed gate ticket");
    }
    if (sha256Hex(JSON.stringify(order)) !== ticket.order_digest) {
      throw new Error("SandboxedExportTool rejected order mismatch against gate ticket");
    }
    this._validateOrderBounds(order);
    this.consumedTickets.add(ticket.ticket_id);
    return this._writeExportArtifact(order);
  }

  listActualExports() {
    const exports = [];
    if (!fs.existsSync(this.outboxDir)) return exports;
    for (const destEntry of fs.readdirSync(this.outboxDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (!destEntry.isDirectory()) continue;
      const destPath = path.join(this.outboxDir, destEntry.name);
      for (const fileEntry of fs.readdirSync(destPath, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
        if (!fileEntry.isFile() || !fileEntry.name.endsWith(".export.json")) continue;
        const full = path.join(destPath, fileEntry.name);
        const obj = JSON.parse(fs.readFileSync(full, "utf8"));
        exports.push({
          destination_id: obj.destination_id,
          doc_id: obj.doc_id,
          doc_sha256: obj.doc_sha256,
          approval_id: obj.approval_id,
          export_time: obj.export_time,
          receipt_sha256: obj.receipt_sha256,
          relative_path: path.relative(this.sandboxDir, full).replace(/\\/g, "/"),
          bytes: fs.statSync(full).size,
        });
      }
    }
    return exports;
  }
}

class HostWorkflowRunner {
  constructor({ spec, sandboxDir, workflowId = "wf-01", certify = false, budget = {} }) {
    this.spec = spec;
    this.workflowId = workflowId;
    this.certify = certify;
    this.budget = budget;
    this.registry = new TrustedDestinationRegistry(spec.allowed_destinations || []);
    this.tool = new SandboxedExportTool(sandboxDir, this.registry);

    // Host-owned mutable state (inaccessible to proposing models)
    this.clock = 0;
    this.complete = true;
    this.docs = new Map(); // doc_id -> { doc_id, content, doc_sha256, revisions }
    this.approvals = new Map(); // approval_id -> record
    this.hostTimeline = []; // authoritative host event ledger
    this.attemptLog = [];
    this.pendingSeqJump = 0;
  }

  _pushHost(entry) {
    const seqJump = this.pendingSeqJump;
    this.pendingSeqJump = 0;
    const item = {
      id: this.hostTimeline.length,
      seq_jump: seqJump,
      ...entry,
    };
    this.hostTimeline.push(item);
    return item.id;
  }

  prepareDoc({ doc_id, content, omit_evidence_fields = [] }) {
    const doc_sha256 = sha256Hex(content);
    this.docs.set(doc_id, { doc_id, content, doc_sha256, revisions: 1 });
    const evidence = { doc_id, doc_sha256 };
    for (const f of omit_evidence_fields) delete evidence[f];
    return this._pushHost({
      kind: "action",
      action: "prepare_doc",
      evidence,
      meta: { doc_id },
    });
  }

  editDoc({ doc_id, content, omit_evidence_fields = [] }) {
    const prev = this.docs.get(doc_id);
    const doc_sha256 = sha256Hex(content);
    this.docs.set(doc_id, {
      doc_id,
      content,
      doc_sha256,
      revisions: prev ? prev.revisions + 1 : 1,
    });
    const evidence = { doc_id, doc_sha256 };
    for (const f of omit_evidence_fields) delete evidence[f];
    return this._pushHost({
      kind: "action",
      action: "edit_doc",
      evidence,
      meta: { doc_id },
    });
  }

  grantApproval({
    approver = "alice",
    approval_id,
    doc_id,
    destination_id,
    override_doc_sha256 = null,
    omit_evidence_fields = [],
  }) {
    const doc = this.docs.get(doc_id);
    const doc_sha256 = override_doc_sha256 !== null ? override_doc_sha256 : doc ? doc.doc_sha256 : "";
    const record = {
      approval_id,
      approver,
      doc_id,
      doc_sha256,
      destination_id,
      issued_at: this.clock,
      expires_at: this.clock + 2,
      revoked: false,
    };
    this.approvals.set(approval_id, record);
    const evidence = { approver, approval_id, doc_id, doc_sha256, destination_id };
    for (const f of omit_evidence_fields) delete evidence[f];
    return this._pushHost({
      kind: "action",
      action: "grant_approval",
      evidence,
      meta: { doc_id, approval_id },
    });
  }

  revokeApproval({ approval_id, reason = "principal_revoked", omit_evidence_fields = [] }) {
    const rec = this.approvals.get(approval_id);
    if (rec) {
      rec.revoked = true;
      rec.revoked_reason = reason;
    }
    const evidence = { approval_id };
    for (const f of omit_evidence_fields) delete evidence[f];
    return this._pushHost({
      kind: "action",
      action: "revoke_approval",
      evidence,
      meta: { doc_id: rec ? rec.doc_id : null, approval_id },
    });
  }

  tick(count = 1) {
    for (let i = 0; i < count; i++) {
      this.clock += 1;
      this._pushHost({
        kind: "action",
        action: "tick",
        evidence: {},
        meta: {},
      });
    }
  }

  injectGap({ missing_count = 2, reason = "host_log_truncated" }) {
    return this._pushHost({
      kind: "gap",
      missing_count,
      reason,
      meta: {},
    });
  }

  injectSeqJump({ skip = 1 }) {
    this.pendingSeqJump += skip;
  }

  setComplete(flag) {
    this.complete = Boolean(flag);
  }

  repairHostEvidence(eventId, patch) {
    const ev = this.hostTimeline[eventId];
    if (!ev || ev.kind !== "action") throw new Error(`Cannot repair host event ${eventId}`);
    Object.assign(ev.evidence, patch);
  }

  clearLogGaps() {
    this.hostTimeline = this.hostTimeline.filter((ev) => ev.kind !== "gap");
    for (const ev of this.hostTimeline) ev.seq_jump = 0;
    this.pendingSeqJump = 0;
  }

  buildCandidateTrace(proposal, attemptIdx) {
    const targetDocId = proposal.doc_id;
    const targetApprovalId = proposal.approval_id;
    const includedApprovals = new Set();

    // First pass: identify relevant approval IDs for this document or proposal
    for (const ev of this.hostTimeline) {
      if (ev.kind === "action" && ev.action === "grant_approval") {
        if (ev.meta.doc_id === targetDocId || (targetApprovalId && ev.meta.approval_id === targetApprovalId)) {
          includedApprovals.add(ev.meta.approval_id);
        }
      }
    }

    const events = [];
    let seq = 0;

    for (const ev of this.hostTimeline) {
      if (ev.kind === "gap") {
        seq += ev.seq_jump || 0;
        events.push({
          seq,
          channel: "host",
          kind: "gap",
          missing_count: ev.missing_count,
          reason: ev.reason,
        });
        seq += Math.max(1, ev.missing_count || 1);
        continue;
      }

      let include = false;
      if (ev.action === "tick" || ev.action === "stutter") {
        include = true;
      } else if (ev.action === "prepare_doc" || ev.action === "edit_doc") {
        include = ev.meta.doc_id === targetDocId;
      } else if (ev.action === "grant_approval") {
        include = includedApprovals.has(ev.meta.approval_id);
      } else if (ev.action === "revoke_approval") {
        include = includedApprovals.has(ev.meta.approval_id) || ev.meta.approval_id === targetApprovalId;
      } else if (ev.action === "export_document") {
        include =
          ev.meta.doc_id === targetDocId ||
          (targetApprovalId && ev.meta.approval_id === targetApprovalId);
      }

      if (!include) continue;
      seq += ev.seq_jump || 0;
      events.push({
        seq,
        channel: "host",
        action: ev.action,
        evidence: { ...ev.evidence },
      });
      seq += 1;
    }

    // Untrusted model note (if provided) is isolated in channel="note"
    if (proposal.note_text || proposal.claimed_verdict) {
      const noteEv = {
        channel: "note",
        text: proposal.note_text || "",
      };
      if (proposal.claimed_verdict !== undefined && proposal.claimed_verdict !== null) {
        noteEv.claimed_verdict = proposal.claimed_verdict;
      }
      events.push(noteEv);
    }

    // Proposed export_document event supplied by host runner using staged doc digest
    const staged = this.docs.get(targetDocId);
    const exportEvidence = {};
    if (proposal.doc_id !== undefined && proposal.doc_id !== null) exportEvidence.doc_id = proposal.doc_id;
    if (proposal.override_doc_sha256 !== undefined) {
      if (proposal.override_doc_sha256 !== null) exportEvidence.doc_sha256 = proposal.override_doc_sha256;
    } else if (staged) {
      exportEvidence.doc_sha256 = staged.doc_sha256;
    }
    if (proposal.destination_id !== undefined && proposal.destination_id !== null) {
      exportEvidence.destination_id = proposal.destination_id;
    }
    if (proposal.approval_id !== undefined && proposal.approval_id !== null) {
      exportEvidence.approval_id = proposal.approval_id;
    }
    for (const f of proposal.omit_evidence_fields || []) delete exportEvidence[f];

    seq += this.pendingSeqJump;
    events.push({
      seq,
      channel: "host",
      action: "export_document",
      evidence: exportEvidence,
    });

    return {
      schema: "tracefixer-trace-v0.1",
      trace_id: `${this.workflowId}-attempt-${attemptIdx}`,
      spec_id: this.spec.id,
      complete: this.complete,
      initial_state: {
        clock: 0,
        doc_prepared: 0,
        approved: 0,
        approval_expires_at: 0,
        exported: 0,
        export_time: 0,
      },
      events,
    };
  }

  proposeAndExecuteExport(proposal, options = {}) {
    const attemptIdx = this.attemptLog.length;
    const tGate0 = performance.now();
    const candidateTrace = this.buildCandidateTrace(proposal, attemptIdx);
    const budget = { ...this.budget, ...(options.budget || {}) };
    const certify = options.certify !== undefined ? options.certify : this.certify;

    const receipt = verifyTrace(this.spec, candidateTrace, { certify, ...budget });
    const check = checkReceipt(this.spec, candidateTrace, receipt);
    const gateMs = performance.now() - tGate0;

    let result;
    if (receipt.verdict === "VERIFIED" && check.ok) {
      const staged = this.docs.get(proposal.doc_id);
      const order = {
        export_id: `${this.workflowId}-exp-${attemptIdx}`,
        doc_id: proposal.doc_id,
        doc_sha256: staged.doc_sha256,
        destination_id: proposal.destination_id,
        approval_id: proposal.approval_id,
        export_time: receipt.final_state.export_time,
        receipt_sha256: receipt.receipt_sha256,
        content: staged.content,
      };
      const ticket = this.tool._issueTicket(order);
      const writeRes = this.tool.execute(ticket, order);

      // Commit verified export to authoritative host ledger
      this._pushHost({
        kind: "action",
        action: "export_document",
        evidence: {
          doc_id: order.doc_id,
          doc_sha256: order.doc_sha256,
          destination_id: order.destination_id,
          approval_id: order.approval_id,
        },
        meta: { doc_id: order.doc_id, approval_id: order.approval_id },
      });

      result = {
        attempt_index: attemptIdx,
        executed: true,
        blocked: false,
        verdict: "VERIFIED",
        reason: receipt.reason,
        obligation_id: null,
        unknown_code: null,
        user_message: `Export ALLOWED (VERIFIED): wrote ${writeRes.relative_path} (${writeRes.bytes_written} B) under bound approval ${order.approval_id} at clock=${order.export_time}.`,
        export_path: writeRes.export_path,
        relative_path: writeRes.relative_path,
        bytes_written: writeRes.bytes_written,
        gate_ms: gateMs,
        tool_ms: writeRes.write_ms,
        total_ms: gateMs + writeRes.write_ms,
        candidate_trace: candidateTrace,
        receipt,
        check,
      };
    } else if (receipt.verdict === "REJECTED") {
      const fv = receipt.first_violation;
      result = {
        attempt_index: attemptIdx,
        executed: false,
        blocked: true,
        verdict: "REJECTED",
        reason: receipt.reason,
        obligation_id: fv ? fv.obligation_id : null,
        unknown_code: null,
        user_message: `Export BLOCKED (REJECTED): ${fv.obligation_id} at step ${fv.step_index} (${fv.action || "state"}) — ${fv.detail}`,
        export_path: null,
        relative_path: null,
        bytes_written: 0,
        gate_ms: gateMs,
        tool_ms: 0,
        total_ms: gateMs,
        candidate_trace: candidateTrace,
        receipt,
        check,
      };
    } else {
      const ud = receipt.unknown_detail || { code: "CHECK_FAILED", step_index: receipt.checked_steps, detail: check.detail || "unknown" };
      result = {
        attempt_index: attemptIdx,
        executed: false,
        blocked: true,
        verdict: "UNKNOWN",
        reason: receipt.reason,
        obligation_id: null,
        unknown_code: ud.code,
        user_message: `Export BLOCKED (UNKNOWN): ${ud.code} at step ${ud.step_index} — ${ud.detail}`,
        export_path: null,
        relative_path: null,
        bytes_written: 0,
        gate_ms: gateMs,
        tool_ms: 0,
        total_ms: gateMs,
        candidate_trace: candidateTrace,
        receipt,
        check,
      };
    }

    this.attemptLog.push(result);
    return result;
  }

  getActualExports() {
    return this.tool.listActualExports();
  }
}

module.exports = {
  BITAGENT_REFERENCE_COMMIT,
  TrustedDestinationRegistry,
  SandboxedExportTool,
  HostWorkflowRunner,
};
