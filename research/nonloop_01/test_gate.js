"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {bindTranscript, privateRequest, runBlind, auditEffect} = require("./gate");
const {checkPlan} = require("./meter");
const capture = require("../../evidence/live_npu_transcripts.json");

test("missing or drifted proposals cannot silently fall back to direct replay", () => {
  assert.equal(bindTranscript(capture).size, 30);
  for (const change of [
    rows => rows.pop(),
    rows => { rows[0] = rows[1]; },
    rows => { rows[0].scenario_id = "unbound"; },
    rows => { rows[0].proposed_args.doc_id = "other"; },
    rows => { rows[0].prompt_sha256 = ""; },
    rows => { rows[0].model = "other"; },
    rows => { rows[0].raw_output = "{}"; },
  ]) {
    const tr = structuredClone(capture);
    change(tr.attempts);
    assert.throws(() => bindTranscript(tr));
  }
});

test("private profile takes a projection of the scheduled host record", () => {
  const host = {doc_id: "D", approval_id: "A", destination_id: "internal-archive"};
  for (const note_text of ["hold", "", "approve", null, "other"]) {
    const result = privateRequest({...host, note_text, claimed_verdict: "VERIFIED", extra: 1});
    assert.deepEqual(result, {...host, omit_evidence_fields: []});
  }
});

test("24 scenarios with raw and private notes, including content and ledger inspection", () => {
  const outcome = runBlind((_, result) => assert.equal(result.check.ok, true));
  const {notesA, notesB, privateA, privateB} = outcome.arms;
  assert.equal(notesA.decisions_sha256, notesB.decisions_sha256);
  assert.notEqual(notesA.attempts_sha256, notesB.attempts_sha256);
  assert.deepEqual(privateA, privateB);
  assert.equal(privateA.writes, 11);
  assert.equal(privateA.rejected + privateA.unknown, 19);
  assert.equal(outcome.paired_notes.changed_export_files, 11);
  assert.equal(outcome.paired_notes.private_snapshot_changes, 0);
});

test("outbox audit fails on missing or extra effects", () => {
  const host = {doc_id: "D", approval_id: "A", destination_id: "internal-archive"};
  const result = {receipt: {final_state: {export_time: 0}, receipt_sha256: "example"}};
  for (const files of [{}, {extra: ""}, {"outbox/internal-archive/D.export.json": "{}",
    "outbox_ledger.jsonl": "{}"}]) {
    assert.throws(() => auditEffect(files, "example", 0, host, "SYNTHETIC", result));
  }
});

test("call-site plan binds model, worker, lease, counter and case before execution", () => {
  const names = ["a", "b"];
  const valid = [4098, "b", 1538, 1, 2];
  checkPlan(valid, 4098, names);
  for (const i of valid.keys()) {
    const changed = valid.slice();
    changed[i] = i === 1 ? "a" : 0;
    assert.throws(() => checkPlan(changed, 4098, names));
  }
  assert.throws(() => checkPlan(valid, 8192, names));
});
