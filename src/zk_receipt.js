"use strict";
// Narrow Zero-Knowledge Receipt bridge between TraceFixer's bound_approval_export workflow
// and PianoKeyNeckTie's Plonky3 0.8.0 + Johnson-bound p3-whir + Haböck LogUp prover (`pknt-cli`).
//
// Scope & trust boundary:
// - Proves that a committed private trace passed the pinned `bound_approval_export` policy
//   without disclosing the document contents or unsalted `doc_sha256`.
// - Explicitly does NOT prove that the host tool runner logged every external event or
//   prevented unlogged side effects (`log_completeness_proven: false`).

const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const { canonicalSha256, sha256Hex } = require("./canonical.js");

const ROOT = path.resolve(__dirname, "..");
const WORKFLOW_ZK_SCHEMA = "pknt-tracefixer-workflow-zk-receipt-v0.1";

function findPkntCli(explicitPath = null) {
  const candidates = [];
  if (explicitPath) candidates.push(path.resolve(explicitPath));
  if (process.env.PKNT_CLI_BIN) candidates.push(path.resolve(process.env.PKNT_CLI_BIN));
  const ext = process.platform === "win32" ? ".exe" : "";
  candidates.push(path.resolve(ROOT, "..", "PianoKeyNeckTie", "rs", "target", "release", `pknt-cli${ext}`));
  candidates.push(path.resolve(ROOT, "..", "PianoKeyNeckTie", "rs", "target", "debug", `pknt-cli${ext}`));
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  const probe = spawnSync(process.platform === "win32" ? "where" : "which", ["pknt-cli"], { encoding: "utf8" });
  if (probe.status === 0 && probe.stdout.trim()) {
    return probe.stdout.trim().split(/\r?\n/)[0];
  }
  return null;
}

function buildWorkflowZkWitness({ spec, trace, documentContent, blindingSaltHex = null }) {
  if (!spec || spec.id !== "bound_approval_export") {
    throw new Error(`ZK receipt currently scopes only to spec.id='bound_approval_export' (got ${spec && spec.id})`);
  }
  if (typeof documentContent !== "string" || !documentContent.length) {
    throw new Error("documentContent must be a non-empty string");
  }
  const salt = blindingSaltHex || crypto.randomBytes(32).toString("hex");
  const steps = [];
  for (const ev of trace.events || []) {
    if (ev.channel === "note" || ev.kind === "gap" || !ev.action) continue;
    if (ev.action === "stutter") continue;
    const evi = ev.evidence || {};
    steps.push({
      action: ev.action,
      doc_id: evi.doc_id || null,
      doc_sha256: evi.doc_sha256 || null,
      destination_id: evi.destination_id || null,
      approval_id: evi.approval_id || null,
    });
  }
  return {
    policy_id: spec.id,
    policy_sha256: canonicalSha256(spec),
    trace_id: trace.trace_id || trace.id || "trace",
    document_content: documentContent,
    blinding_salt_hex: salt,
    steps,
  };
}

function assertZeroDisclosure({ proofBytes, receiptText, documentContent, unsaltedDocSha256, blindingSaltHex = null }) {
  const leaks = [];
  const docBuf = Buffer.from(documentContent, "utf8");
  if (proofBytes.includes(docBuf)) leaks.push("document_content_in_proof_bin");
  if (receiptText.includes(documentContent)) leaks.push("document_content_in_receipt_json");

  if (unsaltedDocSha256) {
    const shaBuf = Buffer.from(unsaltedDocSha256, "utf8");
    if (proofBytes.includes(shaBuf)) leaks.push("unsalted_doc_sha256_in_proof_bin");
    if (receiptText.includes(unsaltedDocSha256)) leaks.push("unsalted_doc_sha256_in_receipt_json");
  }

  if (blindingSaltHex) {
    const saltBuf = Buffer.from(blindingSaltHex, "utf8");
    if (proofBytes.includes(saltBuf)) leaks.push("blinding_salt_in_proof_bin");
    if (receiptText.includes(blindingSaltHex)) leaks.push("blinding_salt_in_receipt_json");
  }

  return { ok: leaks.length === 0, leaks };
}

function validateReceiptMetadata(receipt, expectedPolicySha256 = null) {
  const reasons = [];
  if (!receipt || typeof receipt !== "object") {
    return { ok: false, reasons: ["RECEIPT_NOT_OBJECT"] };
  }
  if (receipt.schema !== WORKFLOW_ZK_SCHEMA) reasons.push(`UNEXPECTED_SCHEMA:${receipt.schema}`);
  if (receipt.verdict !== "VERIFIED") reasons.push(`UNEXPECTED_VERDICT:${receipt.verdict}`);
  if (receipt.export_executed !== true) reasons.push("EXPORT_NOT_EXECUTED");
  if (receipt.document_contents_disclosed !== false) reasons.push("DOCUMENT_DISCLOSURE_FLAG_INVALID");
  if (receipt.log_completeness_proven !== false) reasons.push("LOG_COMPLETENESS_FLAG_MUST_BE_FALSE");
  if (
    typeof receipt.log_completeness_caveat !== "string" ||
    !receipt.log_completeness_caveat.toLowerCase().includes("does not prove")
  ) {
    reasons.push("MISSING_LOG_COMPLETENESS_CAVEAT");
  }
  if (expectedPolicySha256 && receipt.policy_sha256 !== expectedPolicySha256) {
    reasons.push("POLICY_SHA256_MISMATCH");
  }
  if (receipt.soundness_regime !== "johnson_bound" || Number(receipt.target_security_bits) < 100) {
    reasons.push("WEAK_SOUNDNESS_REGIME");
  }
  return { ok: reasons.length === 0, reasons };
}

function proveWorkflowZkReceipt({
  spec,
  trace,
  documentContent,
  outDir,
  pkntCli = null,
  blindingSaltHex = null,
}) {
  const bin = findPkntCli(pkntCli);
  if (!bin) {
    throw new Error(
      "pknt-cli binary not found. Build PianoKeyNeckTie (`cargo build --release --bin pknt-cli`) or pass --pknt-cli / PKNT_CLI_BIN."
    );
  }
  const witness = buildWorkflowZkWitness({ spec, trace, documentContent, blindingSaltHex });
  const unsaltedDocSha = sha256Hex(documentContent);
  const absOutDir = path.resolve(outDir);
  fs.mkdirSync(absOutDir, { recursive: true });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tf-zk-witness-"));
  const witnessPath = path.join(tmpDir, "private_witness.json");
  try {
    fs.writeFileSync(witnessPath, JSON.stringify(witness), "utf8");
    const run = spawnSync(
      bin,
      ["prove-workflow-receipt", "--input", witnessPath, "--out-dir", absOutDir],
      { encoding: "utf8" }
    );
    if (run.status !== 0) {
      throw new Error(`pknt-cli prove-workflow-receipt failed (exit ${run.status}): ${run.stderr || run.stdout}`);
    }
    const cliOut = JSON.parse(run.stdout.trim());
    const proofPath = path.join(absOutDir, "workflow_zk_proof.bin");
    const receiptPath = path.join(absOutDir, "workflow_zk_receipt.json");
    const proofBytes = fs.readFileSync(proofPath);
    const receiptText = fs.readFileSync(receiptPath, "utf8");
    const receipt = JSON.parse(receiptText);

    const meta = validateReceiptMetadata(receipt, witness.policy_sha256);
    if (!meta.ok) {
      throw new Error(`ZK receipt metadata validation failed: ${meta.reasons.join(", ")}`);
    }
    const nonDisc = assertZeroDisclosure({
      proofBytes,
      receiptText,
      documentContent,
      unsaltedDocSha256: unsaltedDocSha,
      blindingSaltHex: witness.blinding_salt_hex,
    });
    if (!nonDisc.ok) {
      throw new Error(`Zero-disclosure assertion FAILED: ${nonDisc.leaks.join(", ")}`);
    }

    return {
      ok: true,
      status: cliOut.status,
      proof_path: proofPath,
      receipt_path: receiptPath,
      proof_bytes: proofBytes.length,
      receipt_bytes: Buffer.byteLength(receiptText, "utf8"),
      prove_ms: cliOut.prove_ms,
      verify_ms: cliOut.verify_ms,
      zero_disclosure_ok: true,
      receipt,
    };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function checkZkReceiptArtifacts({
  proofPath,
  receiptPath,
  expectedPolicySha256 = null,
  expectedProofSha256 = null,
}) {
  const absProof = path.resolve(proofPath);
  const absReceipt = path.resolve(receiptPath);
  if (!fs.existsSync(absProof) || !fs.existsSync(absReceipt)) {
    return {
      artifact_hygiene_ok: false,
      cryptographic_verified: false,
      note: "NON_CRYPTOGRAPHIC_METADATA_AND_HASH_CHECK_ONLY",
      reasons: ["MISSING_ZK_ARTIFACT"],
    };
  }
  const proofBytes = fs.readFileSync(absProof);
  const receipt = JSON.parse(fs.readFileSync(absReceipt, "utf8"));
  const meta = validateReceiptMetadata(receipt, expectedPolicySha256);
  const reasons = [...meta.reasons];
  const actualProofSha = sha256Hex(proofBytes);
  if (expectedProofSha256 && actualProofSha !== expectedProofSha256) {
    reasons.push("PROOF_SHA256_MISMATCH");
  }
  return {
    artifact_hygiene_ok: reasons.length === 0,
    cryptographic_verified: false,
    note: "NON_CRYPTOGRAPHIC_METADATA_AND_HASH_CHECK_ONLY",
    proof_bytes: proofBytes.length,
    proof_sha256: actualProofSha,
    receipt_bytes: fs.statSync(absReceipt).size,
    reasons,
    receipt,
  };
}

function verifyWorkflowZkReceipt({
  proofPath,
  receiptPath,
  expectedPolicySha256 = null,
  pkntCli = null,
}) {
  // Always requires standalone cryptographic verification via PianoKeyNeckTie `pknt-cli`.
  // Metadata/hash checks alone NEVER constitute cryptographic verification.
  const hygiene = checkZkReceiptArtifacts({ proofPath, receiptPath, expectedPolicySha256 });
  if (!hygiene.artifact_hygiene_ok) {
    return {
      ok: false,
      cryptographic_verified: false,
      pknt_cli_available: Boolean(findPkntCli(pkntCli)),
      reasons: hygiene.reasons,
      receipt: hygiene.receipt,
    };
  }

  const bin = findPkntCli(pkntCli);
  if (!bin) {
    return {
      ok: false,
      cryptographic_verified: false,
      pknt_cli_available: false,
      reasons: ["PKNT_CLI_REQUIRED_FOR_CRYPTOGRAPHIC_VERIFICATION"],
      receipt: hygiene.receipt,
    };
  }

  const absProof = path.resolve(proofPath);
  const absReceipt = path.resolve(receiptPath);
  const run = spawnSync(
    bin,
    ["verify-workflow-receipt", "--proof", absProof, "--card", absReceipt],
    { encoding: "utf8" }
  );
  if (run.status !== 0) {
    return {
      ok: false,
      cryptographic_verified: false,
      pknt_cli_available: true,
      reasons: [`CRYPTOGRAPHIC_VERIFY_FAILED:${(run.stderr || run.stdout || "").trim()}`],
      receipt: hygiene.receipt,
    };
  }
  const cliOut = JSON.parse(run.stdout.trim());
  const ok = cliOut.status === "WORKFLOW_ZK_RECEIPT_VERIFIED";
  return {
    ok,
    cryptographic_verified: ok,
    pknt_cli_available: true,
    verify_ms: cliOut.verify_ms,
    proof_bytes: hygiene.proof_bytes,
    receipt_bytes: hygiene.receipt_bytes,
    reasons: ok ? [] : ["UNEXPECTED_CLI_STATUS"],
    receipt: hygiene.receipt,
  };
}

module.exports = {
  WORKFLOW_ZK_SCHEMA,
  findPkntCli,
  buildWorkflowZkWitness,
  assertZeroDisclosure,
  validateReceiptMetadata,
  checkZkReceiptArtifacts,
  proveWorkflowZkReceipt,
  verifyWorkflowZkReceipt,
};
