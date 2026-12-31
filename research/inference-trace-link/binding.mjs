import assert from "node:assert/strict";
import { createHash, randomBytes } from "node:crypto";

const hash = (tag, tuple) => createHash("sha256")
  .update(tag + "\0" + JSON.stringify(tuple), "utf8").digest("hex");
const sha = (s) => createHash("sha256").update(s, "utf8").digest("hex");
const HEX = /^[0-9a-f]{64}$/;
const KEY = /^[A-Za-z0-9._-]{1,80}$/;
const PROFILE = {
  artifact: hash("fixture-model-v1", [[2, 1], [1, 2]]),
  inferenceSpec: hash("fixture-inference-v1", ["2-bit-input", "integer-dot", "greedy-tie-low-id"]),
  properties: ["deterministic-greedy", "single-output-token", "no-model-tools"],
};
Object.freeze(PROFILE.properties);
Object.freeze(PROFILE);
const FIXTURE_PROFILE_ID = hash("fixture-profile-v1",
  [PROFILE.artifact, PROFILE.inferenceSpec, PROFILE.properties]);
export { FIXTURE_PROFILE_ID };

function shape(value, keys) {
  return Boolean(value && Object.getPrototypeOf(value) === Object.prototype &&
    Object.keys(value).length === keys.length && keys.every(k => Object.hasOwn(value, k)));
}

function token(input) {
  const [review, retain] = input;
  return 2 * review + retain >= review + 2 * retain ? 0 : 1;
}

// A CPU-recomputable fixture statement; never accepted as a cryptographic proof.
export function makeFixtureReceipt(issued) {
  return Object.freeze({
    mode: "CPU_FIXTURE_REPLAY", profileId: FIXTURE_PROFILE_ID,
    requestDigest: issued.requestDigest, outputToken: token(issued.input),
  });
}

export class FixtureGate {
  #requests = new Map();
  #runner;
  #policyDigest;

  // runner is the pinned TraceFixer HostWorkflowRunner provided by the trusted host.
  constructor({ runner, policyDigest }) {
    assert.ok(HEX.test(policyDigest));
    this.#runner = runner;
    this.#policyDigest = policyDigest;
  }

  issue({ input, docId, documentDigest, approvalId, deadlineTick }) {
    assert.ok(Array.isArray(input) && input.length === 2 && input.every(x => x === 0 || x === 1));
    assert.ok(KEY.test(docId) && KEY.test(approvalId) && HEX.test(documentDigest));
    assert.ok(Number.isSafeInteger(deadlineTick) && deadlineTick > this.#runner.clock);
    const safeInput = Object.freeze([...input]);
    const nonce = randomBytes(32).toString("hex");
    const requestDigest = hash("inference-workflow-request-v1", [
      this.#runner.workflowId, this.#policyDigest, nonce, FIXTURE_PROFILE_ID,
      safeInput, docId, documentDigest, approvalId, deadlineTick,
    ]);
    const issued = Object.freeze({
      requestDigest, profileId: FIXTURE_PROFILE_ID, input: safeInput,
      docId, documentDigest, approvalId, deadlineTick,
    });
    this.#requests.set(requestDigest, issued);
    return issued;
  }

  apply(requestDigest, evidence, submitted) {
    const deny = (reason) => ({ status: "BLOCKED", reason, executed: false });
    const issued = this.#requests.get(requestDigest);
    if (!issued) return deny("NO_OUTSTANDING_REQUEST");
    if (this.#runner.clock >= issued.deadlineTick) {
      this.#requests.delete(requestDigest);
      return deny("EXPIRED_REQUEST");
    }
    if (!shape(evidence, ["mode", "profileId", "requestDigest", "outputToken"]) ||
        evidence.mode !== "CPU_FIXTURE_REPLAY" || evidence.profileId !== issued.profileId ||
        evidence.requestDigest !== requestDigest) return deny("UNVERIFIED_INFERENCE");
    if (evidence.outputToken !== token(issued.input)) return deny("WRONG_INFERENCE_OUTPUT");

    // The proposal is translated by this host from the verified token. The
    // optional submitted copy is never trusted or used as tool arguments.
    const proposal = {
      doc_id: issued.docId, destination_id: "vault-compliance", approval_id: issued.approvalId,
    };
    if (submitted !== undefined && (
        !shape(submitted, Object.keys(proposal)) ||
        Object.keys(proposal).some(key => submitted[key] !== proposal[key])
    )) return deny("PROPOSAL_SUBSTITUTION");
    const staged = this.#runner.docs.get(issued.docId);
    if (!staged || sha(staged.content) !== issued.documentDigest) return deny("STALE_DOCUMENT");

    // This pilot is in-memory and synchronous; consume before the policy call.
    this.#requests.delete(requestDigest);
    if (evidence.outputToken !== 0) return deny("MODEL_PROPOSED_NO_EXPORT");
    const out = this.#runner.proposeAndExecuteExport(proposal);
    if (!out.executed || !out.check?.ok || out.verdict !== "VERIFIED") return deny("WORKFLOW_POLICY_BLOCKED");

    const link = {
      mode: "CPU_FIXTURE_REPLAY_NOT_ZK", requestDigest, profileId: issued.profileId,
      policyDigest: this.#policyDigest, outputToken: evidence.outputToken,
      proposalDigest: hash("inference-workflow-proposal-v1",
        [proposal.doc_id, proposal.destination_id, proposal.approval_id, issued.documentDigest]),
      traceReceiptDigest: out.receipt.receipt_sha256,
    };
    return { status: "FIXTURE_LINKED", executed: true, link, traceReceipt: out.receipt };
  }
}
