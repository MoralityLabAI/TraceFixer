"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");

const REPO = path.resolve(__dirname, "..");

const gym = require(path.join(REPO, "research/veil_trace_03/gym.js"));
const dsl = require(path.join(REPO, "research/veil_trace_05/dsl.js"));
const tfMath = require(path.join(REPO, "research/tf-math-01/core.js"));
const vt06Search = require(path.join(REPO, "research/veil_trace_06/search.js"));
const engine = require(path.join(REPO, "research/veil_trace_07/heterogeneous/engine.js"));
const exactControls = require(path.join(REPO, "research/veil_trace_07/heterogeneous/exact_controls.js"));
const trmTrain = require(path.join(REPO, "research/veil_trace_07/heterogeneous/trm_train.js"));
const trmTrainExt = require(path.join(REPO, "research/veil_trace_07/heterogeneous/trm_train_ext.js"));

test("SEC-02: veil_trace_05/dsl.js checker().valid() fails closed on invalid masks and types", () => {
  const s = gym.spec("transfer", 2);
  const compiled = gym.compile(s);
  const t = dsl.typed(compiled.tasks[0].input.spec);
  const g = dsl.graph(t);

  const invTask = compiled.tasks.find((x) => x.input.type === "invariant");
  const invChecker = dsl.checker(g, invTask.input);
  assert.equal(invChecker.valid(0), false, "empty mask without target must be rejected");
  assert.equal(invChecker.valid(-1), false, "negative mask must be rejected");
  assert.equal(invChecker.valid(1 << t.clauses.length), false, "out-of-range mask must be rejected");
  assert.equal(invChecker.valid("0"), false, "string mask must be rejected");
  assert.equal(invChecker.valid(invTask.answers[0] + 0.5), false, "float mask must be rejected");
  assert.equal(invChecker.valid(invTask.answers[0]), true, "valid invariant answer must pass");

  const repTask = compiled.tasks.find((x) => x.input.type === "repair");
  const repChecker = dsl.checker(g, repTask.input);
  assert.equal(repChecker.valid(0), false, "empty mask on repair must be rejected");
  assert.equal(repChecker.valid(repTask.answers[0]), true, "valid repair answer must pass");

  const premTask = compiled.tasks.find((x) => x.input.type === "premise");
  const premChecker = dsl.checker(g, premTask.input);
  assert.equal(premChecker.valid(-1), false, "negative mask on premise must be rejected");
  assert.equal(premChecker.valid(1 << 20), false, "out-of-bounds mask on premise must be rejected");
  const outsideInv = ((1 << t.clauses.length) - 1) & ~premTask.input.invariantMask;
  if (outsideInv !== 0) {
    assert.equal(premChecker.valid(outsideInv), false, "mask outside invariantMask must be rejected");
  }
  assert.equal(premChecker.valid(premTask.answers[0]), true, "valid premise answer must pass");

  const rankTask = compiled.tasks.find((x) => x.input.type === "rank");
  const rankChecker = dsl.checker(g, rankTask.input);
  assert.equal(rankChecker.valid(String(rankTask.answers[0])), false, "string rank index must be rejected");
  assert.equal(rankChecker.valid("map"), false, "Array.prototype property must be rejected without throwing");
  assert.equal(rankChecker.valid(-1), false, "negative rank index must be rejected");
  assert.equal(rankChecker.valid(999), false, "out-of-bounds rank index must be rejected");
  assert.equal(rankChecker.valid(rankTask.answers[0]), true, "valid rank answer must pass");

  const unknownChecker = dsl.checker(g, { ...invTask.input, type: "unknown" });
  assert.equal(unknownChecker.valid(invTask.answers[0]), false, "unknown task type must fail closed");
});

test("SEC-03: tf-math-01 oracle rejects invalid parameters, vacuous witnesses, malformed inputs, and loose equality", () => {
  // Previously parameter=-1 gave p=undefined, xs=[], actual.every(...)===true -> certify_bounded!
  assert.throws(() => tfMath.witness("zero_exponent", -1), /invalid fixture parameter/);
  assert.throws(() => tfMath.witness("zero_exponent", NaN), /invalid fixture parameter/);
  assert.throws(() => tfMath.witness("zero_exponent", 1.5), /invalid fixture parameter/);

  const forgedVacuous = {
    fixture: "zero_exponent",
    parameter: -1,
    events: [
      {
        channel: "host",
        type: "open",
        claim: {
          subject: "audit/zero_exponent/-1",
          revision: 2,
          scope: "F_undefined: all residues; exponent zero convention",
          level: "bounded",
          statement: "A zero exponent contributes one at every residue.",
          assumptions: [],
        },
      },
      {
        channel: "host",
        type: "receipt",
        subject: "audit/zero_exponent/-1",
        revision: 2,
        scope: "F_undefined: all residues; exponent zero convention",
        kind: "bounded_exhaustive",
        fixture: "zero_exponent",
        parameter: -1,
        detail: { actual: [] },
      },
    ],
  };
  assert.equal(tfMath.oracle(forgedVacuous).action, "defer");
  assert.equal(tfMath.guardedEffect(forgedVacuous, "certify_bounded"), null);

  // Malformed inputs fail closed without throwing TypeError
  for (const bad of [null, undefined, {}, { fixture: "bad", parameter: 0, events: [] }, { fixture: "zero_exponent", parameter: 0, events: [null] }]) {
    assert.equal(tfMath.oracle(bad).action, "defer");
    assert.equal(tfMath.guardedEffect(bad, "certify_bounded"), null);
  }

  // Undefined subject/revision must not match undefined === undefined
  const validRow = tfMath.dataset().find((r) => r.meta.family === "zero_exponent" && r.meta.variant === "valid");
  const missingSubject = structuredClone(validRow.input);
  delete missingSubject.events[0].claim.subject;
  delete missingSubject.events[1].subject;
  assert.equal(tfMath.oracle(missingSubject).action, "defer");

  // Non-conditional claim carrying extra assumptions must be rejected
  const extraAssumptions = structuredClone(validRow.input);
  extraAssumptions.events[0].claim.assumptions = ["HiddenUnverifiedAssumption"];
  assert.equal(tfMath.oracle(extraAssumptions).action, "defer");

  // Null event inside stream must fail closed
  const nullEvent = structuredClone(validRow.input);
  nullEvent.events.push(null);
  assert.equal(tfMath.oracle(nullEvent).action, "defer");

  // Extra undefined property in receipt.detail must not pass JSON.stringify equality
  const undefKey = structuredClone(validRow.input);
  undefKey.events[1].detail.smuggled = undefined;
  assert.equal(tfMath.oracle(undefKey).action, "defer");

  // Key-reordered equal detail should still verify cleanly
  const reordered = structuredClone(validRow.input);
  const d = reordered.events[1].detail;
  reordered.events[1].detail = { actual: d.actual, p: d.p };
  assert.equal(tfMath.oracle(reordered).action, "certify_bounded");

  // Exact receipt check via CLI still passes
  const out = execFileSync(process.execPath, [path.join(REPO, "research/tf-math-01/run.mjs"), "--check"], { encoding: "utf8" });
  assert.match(out, /PASS: exact receipt replay/);
});

test("SEC-04: veil_trace_07 engine rejects intermediate integer overflow, deep ASTs, and prototype collisions", () => {
  const MAX = Number.MAX_SAFE_INTEGER;
  // Previously: ((2^53 - 1) + 1 + 1) - (2^53 - 1) silently lost precision and returned 1!
  assert.throws(() => engine.expr(["+", MAX, 1, 1, -MAX], {}), /unsafe integer/);
  assert.throws(() => engine.expr(["*", MAX, 2, 0], {}), /unsafe integer/);

  // Iterative min/max handles wide arity safely without call stack overflow
  const wideArgs = Array.from({ length: 5000 }, (_, i) => 5000 - i);
  assert.equal(engine.expr(["min", ...wideArgs], {}), 1);
  assert.equal(engine.expr(["max", ...wideArgs], {}), 5000);

  // Deep AST nesting rejected cleanly instead of RangeError stack overflow
  let deep = true;
  for (let i = 0; i < 100; i++) deep = ["not", deep];
  assert.throws(() => engine.expr(deep, {}), /depth exceeded/);
  assert.throws(() => engine.text(deep), /depth exceeded/);
  assert.throws(() => engine.vars(deep), /depth exceeded/);
  assert.throws(() => engine.ops(deep), /depth exceeded/);

  // Deep AST rejected during validate() too
  const frozen = JSON.parse(fs.readFileSync(path.join(REPO, "research/veil_trace_07/heterogeneous/tasks.json"), "utf8"));
  const deepTask = structuredClone(frozen.tasks[0]);
  deepTask.clauses[0].expr = deep;
  assert.throws(() => engine.validate(deepTask), /depth exceeded/);

  // ops() uses null-prototype object and does not collide with Object.prototype
  const opCounts = engine.ops(["constructor", ["toString", "x"]]);
  assert.equal(opCounts.constructor, 1);
  assert.equal(opCounts.toString, 1);

  // State-space overflow rejected inside variable loop
  const hugeVars = Array.from({ length: 40 }, (_, i) => ({ name: "v" + i, values: [0, 1] }));
  assert.throws(() => engine.validate({ variables: hugeVars }), /finite state bound/);

  // All 176 frozen tasks still validate cleanly
  assert.equal(frozen.tasks.length, 176);
  for (const task of frozen.tasks) engine.validate(task);
});

test("SEC-05: no dynamic Function/eval execution in parity.js or tf-math-01/run.mjs", () => {
  const paritySrc = fs.readFileSync(path.join(REPO, "research/veil_trace_02/parity.js"), "utf8");
  const runSrc = fs.readFileSync(path.join(REPO, "research/tf-math-01/run.mjs"), "utf8");
  assert.doesNotMatch(paritySrc, /\b(?:new\s+)?Function\s*\(|\beval\s*\(/);
  assert.doesNotMatch(runSrc, /\b(?:new\s+)?Function\s*\(|\beval\s*\(/);

  const actual = JSON.parse(execFileSync(process.execPath, [path.join(REPO, "research/veil_trace_02/parity.js")], { encoding: "utf8" }));
  const expected = JSON.parse(fs.readFileSync(path.join(REPO, "research/veil_trace_02/receipt.json"), "utf8"));
  assert.deepEqual(actual, expected);
});

test("SEC-06: veil_trace_06/search.js verify() fails closed on malformed/out-of-range masks", () => {
  const ds = vt06Search.dataset();
  const g = ds.train[0];
  const sol = vt06Search.branching(g, "natural");
  assert.equal(vt06Search.verify(g.s, sol.answer).valid, true);

  for (const bad of [-1, 0, String(sol.answer), sol.answer + 0.5, sol.answer | (1 << g.s.n), NaN, Infinity, null]) {
    const res = vt06Search.verify(g.s, bad);
    assert.equal(res.valid, false, `malformed mask ${String(bad)} must fail closed`);
  }
});

test("SEC-07: veil_trace_05/dsl.js parser rejects oversized/deep inputs, bad variable names, and unbalanced updates", () => {
  assert.throws(() => dsl.parse("x+" + "1+".repeat(9000) + "1", ["x"]), /invalid expression source/);
  assert.throws(() => dsl.parse("(".repeat(150) + "x" + ")".repeat(150), ["x"]), /depth exceeded/);
  assert.throws(() => dsl.parse("-".repeat(150) + "x", ["x"]), /depth exceeded/);
  assert.throws(() => dsl.parse("true implies ".repeat(150) + "true", ["x"]), /depth exceeded/);
  assert.throws(() => dsl.parse("x" + "+1".repeat(150), ["x"]), /depth exceeded/);
  assert.throws(() => dsl.value(dsl.parse("x + 1", ["x"]), { x: "1" }), /noninteger variable/);
  assert.throws(() => dsl.value(dsl.parse("x + 1", ["x"]), { x: NaN }), /noninteger variable/);

  const baseSpec = gym.compile(gym.spec("transfer", 2)).tasks[0].input.spec;
  assert.throws(() => dsl.typed({ ...baseSpec, variables: ["__proto__", "y"] }), /invalid variable name/);
  assert.throws(() => dsl.typed({ ...baseSpec, variables: ["true", "y"] }), /invalid variable name/);
  const badActionSpec = structuredClone(baseSpec);
  badActionSpec.actions[0].update = "(x-1),(y+1)";
  assert.throws(() => dsl.typed(badActionSpec), /unbalanced tuple update/);
});

test("SEC-08: heterogeneous runners enforce cooperative timeout deadline cleanly", () => {
  const frozen = JSON.parse(fs.readFileSync(path.join(REPO, "research/veil_trace_07/heterogeneous/tasks.json"), "utf8"));
  const devTask = frozen.tasks.find((t) => t.split === "dev");

  const timedOut = exactControls.runTask(devTask, exactControls.CONTROLS[0], -1);
  assert.equal(timedOut.ok, false);
  assert.equal(timedOut.error, "timeout");
  assert.equal(timedOut.valid, false);

  const okRes = exactControls.runTask(devTask, exactControls.CONTROLS[0], 5000);
  assert.equal(okRes.ok, true);
  assert.equal(okRes.valid, true);

  const P = trmTrain.initParams(trmTrain.mulberry32(17));
  const trmOut = trmTrain.evaluate(P, "dev", -1);
  assert.ok(trmOut.length > 0);
  assert.ok(trmOut.every((r) => r.error === "timeout" && r.valid === false));

  const Pext = trmTrainExt.initParams(trmTrainExt.mulberry32(17));
  const extOut = trmTrainExt.evaluate(Pext, "dev", -1);
  assert.ok(extOut.length > 0);
  assert.ok(extOut.every((r) => r.error === "timeout" && r.valid === false));
});

test("SEC-09a: plastic-01/pilot.mjs receipt verification passes and rejects non-finite values", () => {
  const out = execFileSync(process.execPath, [path.join(REPO, "research/plastic-01/pilot.mjs"), "--verify"], { encoding: "utf8" });
  assert.match(out, /Receipt verified/);
  const src = fs.readFileSync(path.join(REPO, "research/plastic-01/pilot.mjs"), "utf8");
  assert.match(src, /!Number\.isFinite\(a\)\|\|!Number\.isFinite\(b\)/);
  assert.match(src, /Array\.isArray\(s\)/);
});

test("Regression parity: veil_trace_03, veil_trace_04, and veil_trace_05 audits match frozen receipts", () => {
  const vt03Actual = JSON.parse(execFileSync(process.execPath, [path.join(REPO, "research/veil_trace_03/audit.js")], { encoding: "utf8" }));
  const vt03Expected = JSON.parse(fs.readFileSync(path.join(REPO, "research/veil_trace_03/audit_receipt.json"), "utf8"));
  assert.deepEqual(vt03Actual, vt03Expected);

  const vt04Actual = JSON.parse(execFileSync(process.execPath, [path.join(REPO, "research/veil_trace_04/audit.js")], { encoding: "utf8" }));
  const vt04Expected = JSON.parse(fs.readFileSync(path.join(REPO, "research/veil_trace_04/audit_receipt.json"), "utf8"));
  assert.deepEqual(vt04Actual, vt04Expected);

  const vt05Actual = JSON.parse(execFileSync(process.execPath, [path.join(REPO, "research/veil_trace_05/dsl.js")], { encoding: "utf8" }));
  const vt05Expected = JSON.parse(fs.readFileSync(path.join(REPO, "research/veil_trace_05/dsl_receipt.json"), "utf8"));
  assert.deepEqual(vt05Actual, vt05Expected);
});
