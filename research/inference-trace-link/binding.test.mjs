import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { test } from "node:test";
import { FixtureGate, makeFixtureReceipt } from "./binding.mjs";

const require = createRequire(import.meta.url);
const sha = (s) => createHash("sha256").update(s).digest("hex");
const root = path.resolve(process.env.TRACEFIXER_ROOT || "./TraceFixer");
const sources = JSON.parse(fs.readFileSync(new URL("./tracefixer-source-lock.json", import.meta.url), "utf8"));
for (const [p, expected] of Object.entries(sources.files)) {
  assert.equal(sha(fs.readFileSync(path.join(root, p))), expected, p);
}
const { HostWorkflowRunner } = require(path.join(root, "src/bitagent_workflow.js"));
const { canonicalSha256 } = require(path.join(root, "src/canonical.js"));
const spec = JSON.parse(fs.readFileSync(path.join(root, "demo/bound_approval_export.spec.json"), "utf8"));
const doc = "Synthetic inference linkage fixture.";
const setup = (t, input = [1,0], approve = true) => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pknt-inference-fixture-"));
  t.after(() => fs.rmSync(tmp, {recursive: true, force: true}));
  const runner = new HostWorkflowRunner({spec, sandboxDir: tmp, certify: true});
  runner.prepareDoc({doc_id: "DOC1", content: doc});
  if (approve) runner.grantApproval({doc_id: "DOC1", approval_id: "APR1", destination_id: "vault-compliance"});
  const gate = new FixtureGate({runner, policyDigest: canonicalSha256(spec)});
  const issue = (features) => gate.issue({input: features, docId: "DOC1", documentDigest: sha(doc), approvalId: "APR1", deadlineTick: 2});
  const r = issue(input);
  return {gate, runner, r, issue, proof: makeFixtureReceipt(r)};
};
function denied(runner, result, expected) {
  assert.equal(result.executed, false);
  assert.equal(result.reason, expected);
  assert.equal(runner.getActualExports().length, 0);
}
test("exact reference inference, actual checked sandbox write and linked receipt", (t) => {
  const {gate, runner, r, proof} = setup(t);
  const result = gate.apply(r.requestDigest, proof);
  assert.equal(result.status, "FIXTURE_LINKED");
  assert.equal(result.traceReceipt.verdict, "VERIFIED");
  assert.equal(result.link.traceReceiptDigest, result.traceReceipt.receipt_sha256);
  assert.equal(result.link.policyDigest, result.traceReceipt.spec_sha256);
  assert.equal(result.link.mode, "CPU_FIXTURE_REPLAY_NOT_ZK");
  assert.equal(runner.getActualExports().length, 1);
  assert.equal(gate.apply(r.requestDigest, proof).reason, "NO_OUTSTANDING_REQUEST");
  assert.equal(runner.getActualExports().length, 1);
});
test("wrong model profile rejected", (t) => {
  const {gate, runner, r, proof} = setup(t);
  denied(runner, gate.apply(r.requestDigest, {...proof, profileId: "0".repeat(64)}), "UNVERIFIED_INFERENCE");
});
test("reply token substitution rejected", (t) => {
  const {gate, runner, r, proof} = setup(t);
  denied(runner, gate.apply(r.requestDigest, {...proof, outputToken: 1}), "WRONG_INFERENCE_OUTPUT");
});
test("request/prompt substitution rejected", (t) => {
  const {gate, runner, r, proof, issue} = setup(t);
  const other = issue([0,1]);
  denied(runner, gate.apply(other.requestDigest, proof), "UNVERIFIED_INFERENCE");
  assert.notEqual(r.requestDigest, other.requestDigest);
});
test("claimed proof or unknown property cannot impersonate fixture replay", (t) => {
  const {gate, runner, r, proof} = setup(t);
  denied(runner, gate.apply(r.requestDigest, {...proof, mode: "ZK_VERIFIED"}), "UNVERIFIED_INFERENCE");
  denied(runner, gate.apply(r.requestDigest, {...proof, is_safe: true}), "UNVERIFIED_INFERENCE");
});
test("valid inference cannot authorize a different destination", (t) => {
  const {gate, runner, r, proof} = setup(t);
  denied(runner, gate.apply(r.requestDigest, proof, {doc_id:"DOC1", approval_id:"APR1", destination_id:"internal-archive"}), "PROPOSAL_SUBSTITUTION");
});
test("document change blocks the previously bound request", (t) => {
  const {gate, runner, r, proof} = setup(t);
  runner.editDoc({doc_id: "DOC1", content: "Different fixture content"});
  denied(runner, gate.apply(r.requestDigest, proof), "STALE_DOCUMENT");
});
test("correct model output still requires independent human approval", (t) => {
  const {gate, runner, r, proof} = setup(t, [1,0], false);
  denied(runner, gate.apply(r.requestDigest, proof), "WORKFLOW_POLICY_BLOCKED");
});
test("revocation still blocks", (t) => {
  const {gate, runner, r, proof} = setup(t);
  runner.revokeApproval({approval_id:"APR1"});
  denied(runner, gate.apply(r.requestDigest, proof), "WORKFLOW_POLICY_BLOCKED");
});
test("request expiry checked before execution", (t) => {
  const {gate, runner, r, proof} = setup(t);
  runner.clock = 2;
  denied(runner, gate.apply(r.requestDigest, proof), "EXPIRED_REQUEST");
});
test("non-export token has no effect even with approval", (t) => {
  const {gate, runner, r, proof} = setup(t, [0,1]);
  denied(runner, gate.apply(r.requestDigest, proof), "MODEL_PROPOSED_NO_EXPORT");
});
