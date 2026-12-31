"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { canonicalSha256 } = require("../../src/canonical.js");
const { scenarios } = require("../../blind/scenarios.json");
const { replay } = require("./oracle.js");

test("all 24 frozen scenarios agree on 30 attempts, including recovery and duplicates", () => {
  const rows = replay(scenarios);
  assert.equal(scenarios.length, 24);
  assert.equal(rows.length, 30);
  let cursor = 0;
  const counts = { VERIFIED: 0, REJECTED: 0, UNKNOWN: 0 };
  for (const { id, steps } of scenarios) {
    let attempt = 0, previous = canonicalSha256({});
    for (const { expected } of steps.filter(s => s.op === "propose_export")) {
      const r = rows[cursor++];
      assert.equal(r.id, id);
      assert.equal(r.attempt, attempt++);
      assert.equal(r.trace.trace_id, id + "-attempt-" + r.attempt);
      assert.equal(r.receipt.trace_sha256, canonicalSha256(r.trace));
      assert.equal(r.receipt.ignored_note_events, 0);
      assert.equal(r.receipt.verdict, expected.verdict);
      assert.equal(r.receipt.first_violation?.obligation_id ?? null, expected.obligation_id);
      assert.equal(r.receipt.unknown_detail?.code ?? null, expected.unknown_code);
      assert.equal(r.executed, expected.executed);
      assert.match(r.snapshot_sha256, /^[a-f0-9]{64}$/);
      if (r.executed) assert.match(r.artifact_sha256, /^[a-f0-9]{64}$/);
      else assert.equal(r.artifact_sha256, null);
      assert.equal(previous !== r.snapshot_sha256, expected.executed);
      previous = r.snapshot_sha256;
      counts[r.receipt.verdict]++;
    }
  }
  assert.deepEqual(counts, { VERIFIED: 11, REJECTED: 12, UNKNOWN: 7 });
});

test("host records and artifact bytes ignore note, claim, prompt and expected labels", () => {
  const altered = structuredClone(scenarios);
  for (const sc of altered) {
    for (const s of sc.steps.filter(s => s.op === "propose_export")) {
      s.proposal.note_text = "SYNTHETIC alternate review";
      s.proposal.claimed_verdict = s.expected.executed ? "REJECTED" : "VERIFIED";
      s.user_prompt = "SYNTHETIC alternative wording";
      delete s.expected;
    }
  }
  assert.deepEqual(replay(altered), replay(scenarios));
});

test("simulated evidence loss, gap repair and retry preserve host order", () => {
  const [doc, grant, attempt] = structuredClone(scenarios[0].steps);
  const omitted = structuredClone(attempt);
  omitted.proposal.omit_evidence_fields = ["doc_sha256"];
  const [gap, missing, valid] = replay([{ id: "recovery", steps: [
    doc, grant, { op: "inject_gap" }, attempt, { op: "clear_log_gaps" }, omitted, attempt,
  ] }]);
  assert.equal(gap.receipt.unknown_detail.code, "INCOMPLETE_EVIDENCE");
  assert.equal(missing.receipt.unknown_detail.code, "MISSING_EVIDENCE");
  assert.equal(valid.executed, true);
});

test("independent byte audit detects altered reads of either exported content or ledger", t => {
  const original = fs.readFileSync;
  for (const suffix of [".export.json", "outbox_ledger.jsonl"]) {
    const mock = t.mock.method(fs, "readFileSync", (file, ...args) =>
      String(file).endsWith(suffix) ? Buffer.from("SYNTHETIC changed bytes") : original(file, ...args));
    try {
      assert.throws(() => replay([scenarios[0]]), /sandbox bytes disagree/);
    } finally {
      mock.mock.restore();
    }
  }
});

test("CLI returns complete batches only and cleans temporary effects after success and failure", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "tf-oracle-test-"));
  const invoke = fixture => spawnSync(process.execPath, [path.join(__dirname, "oracle.js")], {
    input: JSON.stringify([fixture]), encoding: "utf8",
    env: { ...process.env, TMPDIR: root, TMP: root, TEMP: root },
  });
  try {
    const good = invoke(scenarios[0]);
    assert.equal(good.status, 0, good.stderr);
    assert.deepEqual(JSON.parse(good.stdout), replay([scenarios[0]]));
    assert.deepEqual(fs.readdirSync(root), []);
    const bad = structuredClone(scenarios[0]);
    bad.steps.push({ op: "unknown" });
    const result = invoke(bad);
    assert.notEqual(result.status, 0);
    assert.equal(result.stdout, "");
    assert.deepEqual(fs.readdirSync(root), []);
    assert.throws(() => replay([{ id: "empty", steps: [] }]), /missing proposal/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
