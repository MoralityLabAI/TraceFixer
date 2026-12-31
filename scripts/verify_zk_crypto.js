#!/usr/bin/env node
"use strict";
// Mandatory standalone cryptographic verification gate for the committed narrow ZK receipt.
// Requires PianoKeyNeckTie's `pknt-cli` binary (Plonky3 0.8.0 + Johnson-bound p3-whir + LogUp).
// Fails closed if `pknt-cli` is unavailable — metadata/hash checks alone are NEVER accepted here.

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const { canonicalSha256, sha256Hex, prettyJson } = require("../src/canonical.js");
const { DEMO_SECRET_CONTENT } = require("../src/bitagent_demo.js");
const { findPkntCli, assertZeroDisclosure, verifyWorkflowZkReceipt } = require("../src/zk_receipt.js");

const ROOT = path.resolve(__dirname, "..");

function verifyCommittedZkCryptographically(explicitPkntCli = null) {
  const bin = findPkntCli(explicitPkntCli);
  if (!bin) {
    throw new Error(
      "Cryptographic ZK verification REQUIRED but `pknt-cli` was not found. " +
        "Build PianoKeyNeckTie (`cargo build --release --bin pknt-cli`) or set PKNT_CLI_BIN / --pknt-cli. " +
        "Metadata/hash checks do NOT substitute for cryptographic verification."
    );
  }

  const spec = JSON.parse(fs.readFileSync(path.join(ROOT, "demo", "bound_approval_export.spec.json"), "utf8"));
  const expectedPolicySha = canonicalSha256(spec);
  const proofPath = path.join(ROOT, "evidence", "zk_receipts", "workflow_zk_proof.bin");
  const receiptPath = path.join(ROOT, "evidence", "zk_receipts", "workflow_zk_receipt.json");

  // 1. Standalone cryptographic proof verification via pknt-cli
  const ver = verifyWorkflowZkReceipt({
    proofPath,
    receiptPath,
    expectedPolicySha256: expectedPolicySha,
    pkntCli: bin,
  });
  assert.equal(ver.ok && ver.cryptographic_verified, true, `Cryptographic ZK verification failed: ${JSON.stringify(ver)}`);

  // 2. Non-disclosure assertion on committed artifacts
  const proofBytes = fs.readFileSync(proofPath);
  const receiptText = fs.readFileSync(receiptPath, "utf8");
  const ndFull = assertZeroDisclosure({
    proofBytes,
    receiptText,
    documentContent: DEMO_SECRET_CONTENT,
    unsaltedDocSha256: sha256Hex(DEMO_SECRET_CONTENT),
  });
  const ndNonce = assertZeroDisclosure({
    proofBytes,
    receiptText,
    documentContent: "SYNTH-NONCE-7F9A3C21",
    unsaltedDocSha256: sha256Hex(DEMO_SECRET_CONTENT),
  });
  assert.equal(ndFull.ok && ndNonce.ok, true, "Zero-disclosure check failed");

  // 3. Cryptographic negative tamper matrix via pknt-cli
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tf-zk-crypto-tamper-"));
  try {
    const card = ver.receipt;
    const badPolicyPath = path.join(tmpDir, "bad_policy.json");
    fs.writeFileSync(badPolicyPath, JSON.stringify({ ...card, policy_sha256: "f".repeat(64) }), "utf8");
    const tPolicy = verifyWorkflowZkReceipt({ proofPath, receiptPath: badPolicyPath, pkntCli: bin });

    const badRootPath = path.join(tmpDir, "bad_root.json");
    fs.writeFileSync(badRootPath, JSON.stringify({ ...card, trace_whir_root: "0x" + "11".repeat(32) }), "utf8");
    const tRoot = verifyWorkflowZkReceipt({ proofPath, receiptPath: badRootPath, pkntCli: bin });

    const flipped = Buffer.from(proofBytes);
    flipped[Math.min(1024, flipped.length - 1)] ^= 0x80;
    const flippedPath = path.join(tmpDir, "flipped.bin");
    fs.writeFileSync(flippedPath, flipped);
    const tFlip = verifyWorkflowZkReceipt({ proofPath: flippedPath, receiptPath, pkntCli: bin });

    const truncPath = path.join(tmpDir, "trunc.bin");
    fs.writeFileSync(truncPath, proofBytes.subarray(0, Math.max(1, proofBytes.length - 64)));
    const tTrunc = verifyWorkflowZkReceipt({ proofPath: truncPath, receiptPath, pkntCli: bin });

    assert.equal(tPolicy.ok, false, "Tampered policy_sha256 MUST fail cryptographic verification");
    assert.equal(tRoot.ok, false, "Tampered trace_whir_root MUST fail cryptographic verification");
    assert.equal(tFlip.ok, false, "Flipped proof byte MUST fail cryptographic verification");
    assert.equal(tTrunc.ok, false, "Truncated proof MUST fail cryptographic verification");

    return {
      status: "CRYPTOGRAPHIC_ZK_VERIFIED",
      cryptographic_verified: true,
      policy_id: card.policy_id,
      policy_sha256: card.policy_sha256,
      proof_bytes: ver.proof_bytes,
      receipt_bytes: ver.receipt_bytes,
      verify_ms: ver.verify_ms,
      document_contents_disclosed: card.document_contents_disclosed,
      log_completeness_proven: card.log_completeness_proven,
      zero_disclosure_ok: true,
      tamper_matrix_rejected: {
        mutated_policy_sha256: !tPolicy.ok,
        mutated_trace_whir_root: !tRoot.ok,
        flipped_proof_byte: !tFlip.ok,
        truncated_proof: !tTrunc.ok,
      },
    };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

if (require.main === module) {
  const idx = process.argv.indexOf("--pknt-cli");
  const explicit = idx !== -1 ? process.argv[idx + 1] : null;
  try {
    const out = verifyCommittedZkCryptographically(explicit);
    process.stdout.write(prettyJson(out));
    process.exit(0);
  } catch (err) {
    console.error("CRYPTOGRAPHIC_ZK_VERIFY_ERROR:", err.message);
    process.exit(4);
  }
}

module.exports = { verifyCommittedZkCryptographically };
