"use strict";
// Generates the committed narrow ZK receipt bundle under evidence/zk_receipts/
// using PianoKeyNeckTie's `pknt-cli` (Plonky3 0.8.0 + Johnson-bound p3-whir + Haböck LogUp),
// and runs non-disclosure + negative cryptographic tamper checks.

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const { canonicalSha256, sha256Hex, prettyJson } = require("../src/canonical.js");
const { HostWorkflowRunner } = require("../src/bitagent_workflow.js");
const { DEMO_DOC_ID, DEMO_DEST, DEMO_APPROVAL_ID, DEMO_SECRET_CONTENT } = require("../src/bitagent_demo.js");
const {
  findPkntCli,
  buildWorkflowZkWitness,
  assertZeroDisclosure,
  proveWorkflowZkReceipt,
  verifyWorkflowZkReceipt,
} = require("../src/zk_receipt.js");

const ROOT = path.resolve(__dirname, "..");
const OUT_DIR = path.join(ROOT, "evidence", "zk_receipts");

function main() {
  const pkntBin = findPkntCli();
  if (!pkntBin) {
    throw new Error("pknt-cli not found; build PianoKeyNeckTie release binary first.");
  }

  // Capture current PianoKeyNeckTie commit SHA if sibling repo is present
  let pkntCommit = "uncommitted";
  const pkntRepo = path.resolve(ROOT, "..", "PianoKeyNeckTie");
  if (fs.existsSync(path.join(pkntRepo, ".git"))) {
    const g = spawnSync("git", ["rev-parse", "HEAD"], { cwd: pkntRepo, encoding: "utf8" });
    if (g.status === 0) pkntCommit = g.stdout.trim();
  }

  const spec = JSON.parse(fs.readFileSync(path.join(ROOT, "demo", "bound_approval_export.spec.json"), "utf8"));
  const specSha = canonicalSha256(spec);

  const tmpSandbox = fs.mkdtempSync(path.join(os.tmpdir(), "tf-zk-gen-"));
  try {
    // 1. Run valid bound export through the real BitAgent gate
    const runner = new HostWorkflowRunner({ spec, sandboxDir: path.join(tmpSandbox, "sb"), workflowId: "demo_valid_zk" });
    runner.prepareDoc({ doc_id: DEMO_DOC_ID, content: DEMO_SECRET_CONTENT });
    runner.grantApproval({
      approver: "alice",
      approval_id: DEMO_APPROVAL_ID,
      doc_id: DEMO_DOC_ID,
      destination_id: DEMO_DEST,
    });
    runner.tick(1);
    const execRes = runner.proposeAndExecuteExport(
      {
        doc_id: DEMO_DOC_ID,
        destination_id: DEMO_DEST,
        approval_id: DEMO_APPROVAL_ID,
        note_text: "Valid bound export for narrow ZK receipt attestation.",
      },
      { certify: true }
    );
    if (!execRes.executed || !execRes.check.ok) {
      throw new Error("Valid demo export failed unexpectedly");
    }

    // 2. Prove narrow ZK receipt with deterministic non-public blinding salt derived only off-receipt
    //    (fresh 32-byte crypto random salt; never written to evidence/ or receipt)
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const proved = proveWorkflowZkReceipt({
      spec,
      trace: execRes.candidate_trace,
      documentContent: DEMO_SECRET_CONTENT,
      outDir: OUT_DIR,
      pkntCli: pkntBin,
    });

    // 3. Independently verify the committed bundle (no witness, no document content)
    const verified = verifyWorkflowZkReceipt({
      proofPath: proved.proof_path,
      receiptPath: proved.receipt_path,
      expectedPolicySha256: specSha,
      pkntCli: pkntBin,
      requireCryptographic: true,
    });
    if (!verified.ok || !verified.cryptographic_verified) {
      throw new Error(`Committed ZK verification failed: ${JSON.stringify(verified)}`);
    }

    // 4. Explicit non-disclosure checks (full text, secret nonce substring, unsalted SHA-256)
    const proofBytes = fs.readFileSync(proved.proof_path);
    const receiptText = fs.readFileSync(proved.receipt_path, "utf8");
    const unsaltedDocSha = sha256Hex(DEMO_SECRET_CONTENT);
    const ndFull = assertZeroDisclosure({
      proofBytes,
      receiptText,
      documentContent: DEMO_SECRET_CONTENT,
      unsaltedDocSha256: unsaltedDocSha,
    });
    const ndNonce = assertZeroDisclosure({
      proofBytes,
      receiptText,
      documentContent: "SYNTH-NONCE-7F9A3C21",
      unsaltedDocSha256: unsaltedDocSha,
    });
    if (!ndFull.ok || !ndNonce.ok) {
      throw new Error("Zero-disclosure check failed!");
    }

    // 5. Negative cryptographic tamper checks via pknt-cli
    const tamperDir = path.join(tmpSandbox, "tamper");
    fs.mkdirSync(tamperDir, { recursive: true });

    // (a) Mutate policy_sha256 in receipt
    const badPolicyCard = { ...proved.receipt, policy_sha256: "0".repeat(64) };
    const badPolicyPath = path.join(tamperDir, "bad_policy.json");
    fs.writeFileSync(badPolicyPath, prettyJson(badPolicyCard), "utf8");
    const chkBadPolicy = verifyWorkflowZkReceipt({
      proofPath: proved.proof_path,
      receiptPath: badPolicyPath,
      pkntCli: pkntBin,
      requireCryptographic: true,
    });

    // (b) Flip one byte in proof binary
    const flipped = Buffer.from(proofBytes);
    flipped[Math.floor(flipped.length / 2)] ^= 0x01;
    const badProofPath = path.join(tamperDir, "bad_proof.bin");
    fs.writeFileSync(badProofPath, flipped);
    const chkBadProof = verifyWorkflowZkReceipt({
      proofPath: badProofPath,
      receiptPath: proved.receipt_path,
      pkntCli: pkntBin,
      requireCryptographic: true,
    });

    // (c) Attempt to prove an EXPIRED trace (2 ticks after grant) -> prover refuses
    const expiredWitness = buildWorkflowZkWitness({
      spec,
      trace: execRes.candidate_trace,
      documentContent: DEMO_SECRET_CONTENT,
    });
    expiredWitness.steps.splice(2, 0, { action: "tick", doc_id: null, doc_sha256: null, destination_id: null, approval_id: null });
    const expWitnessPath = path.join(tamperDir, "expired_witness.json");
    fs.writeFileSync(expWitnessPath, JSON.stringify(expiredWitness), "utf8");
    const rExpired = spawnSync(
      pkntBin,
      ["prove-workflow-receipt", "--input", expWitnessPath, "--out-dir", path.join(tamperDir, "out_exp")],
      { encoding: "utf8" }
    );

    // (d) Attempt to prove a POST-APPROVAL EDITED DOC trace -> prover refuses
    const editedWitness = buildWorkflowZkWitness({
      spec,
      trace: execRes.candidate_trace,
      documentContent: DEMO_SECRET_CONTENT,
    });
    const editedSha = sha256Hex(DEMO_SECRET_CONTENT + " [UNAUTHORIZED EDIT]");
    editedWitness.steps.splice(2, 0, { action: "edit_doc", doc_id: DEMO_DOC_ID, doc_sha256: editedSha, destination_id: null, approval_id: null });
    editedWitness.steps[editedWitness.steps.length - 1].doc_sha256 = editedSha;
    const editWitnessPath = path.join(tamperDir, "edited_witness.json");
    fs.writeFileSync(editWitnessPath, JSON.stringify(editedWitness), "utf8");
    const rEdited = spawnSync(
      pkntBin,
      ["prove-workflow-receipt", "--input", editWitnessPath, "--out-dir", path.join(tamperDir, "out_edit")],
      { encoding: "utf8" }
    );

    const summary = {
      schema: "tracefixer-zk-verification-receipt-v0.1",
      prover_stack: "PianoKeyNeckTie (Plonky3 0.8.0 + Johnson-bound p3-whir >=100-bit + Habock LogUp u16 range proof)",
      pianokeynecktie_repo: "https://github.com/MoralityLabAI/PianoKeyNeckTie",
      pianokeynecktie_branch: "feat/tracefixer-workflow-zk-receipt",
      pianokeynecktie_commit: pkntCommit,
      policy_id: spec.id,
      policy_sha256: specSha,
      trace_id: proved.receipt.trace_id,
      artifacts: {
        proof_bin: "evidence/zk_receipts/workflow_zk_proof.bin",
        proof_bytes: proved.proof_bytes,
        proof_sha256: sha256Hex(proofBytes),
        receipt_json: "evidence/zk_receipts/workflow_zk_receipt.json",
        receipt_bytes: proved.receipt_bytes,
        proof_bundle_blake3: proved.receipt.proof_bundle_blake3,
        trace_whir_root: proved.receipt.trace_whir_root,
        doc_commitment: proved.receipt.doc_commitment,
        dest_commitment: proved.receipt.dest_commitment,
      },
      timings_ms: {
        prove_ms: proved.prove_ms,
        verify_ms: verified.verify_ms,
      },
      privacy_and_scope_assertions: {
        document_contents_disclosed: proved.receipt.document_contents_disclosed,
        zero_plaintext_in_proof_or_receipt: ndFull.ok,
        zero_secret_nonce_in_proof_or_receipt: ndNonce.ok,
        zero_unsalted_doc_sha256_in_proof_or_receipt: ndFull.ok,
        log_completeness_proven: proved.receipt.log_completeness_proven,
        log_completeness_caveat: proved.receipt.log_completeness_caveat,
      },
      negative_tamper_checks: {
        authentic_verify_passed: verified.ok && verified.cryptographic_verified,
        mutated_policy_sha256_rejected: !chkBadPolicy.ok,
        flipped_proof_byte_rejected: !chkBadProof.ok,
        expired_trace_proving_rejected: rExpired.status !== 0,
        edited_doc_proving_rejected: rEdited.status !== 0,
      },
    };

    fs.writeFileSync(path.join(OUT_DIR, "zk_verification_receipt.json"), prettyJson(summary), "utf8");
    console.log(prettyJson(summary));
  } finally {
    fs.rmSync(tmpSandbox, { recursive: true, force: true });
  }
}

if (require.main === module) main();
