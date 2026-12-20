"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { generate, inspect, compile, run } = require("./pure_attention");
const vec = (n, f) => Array.from({ length: n }, (_, i) => f(i));

function fixture() {
  let t = 0;
  const weight = () => ((++t * 233) % 4321) - 2048;
  const mats = [[6, 6], [6, 6], [6, 6], [6, 6], [6, 12], [12, 6]];
  return { scale: 4096, checkpoint: [...mats.map(([r, c]) => vec(r, () => vec(c, weight))), vec(6, weight)] };
}

// Independent reference with dense projections and max-shifted softmax.
function reference(cp, id) {
  const [wq, wk, wv, wo, w1, w2, read] = cp.checkpoint;
  const dot = (x, y) => x.reduce((a, v, i) => a + v * y[i], 0);
  const project = (x, w) => vec(w[0].length, j => dot(x, w.map(row => row[j])) / cp.scale);
  const add = (x, y) => x.map((v, i) => v + y[i]);
  const token = vec(6, j => Number(j === (id & 3) || j === 5));
  const query = project(token, wq);
  const sections = vec(4, s => vec(6, j => j === 4 ? ((id >> (2 + s)) & 1) * 2 - 1 : Number(s === j)));
  const z = sections.map(x => dot(query, project(x, wk)) / Math.sqrt(6));
  const e = z.map(x => Math.exp(x - Math.max(...z)));
  const norm = e.reduce((a, b) => a + b, 0);
  const values = sections.map(x => project(x, wv));
  const ctx = vec(6, j => dot(e, values.map(row => row[j])) / norm);
  const h = add(token, project(ctx, wo));
  const relu = project(h, w1).map(v => Math.max(v, 0));
  return dot(add(h, project(relu, w2)), read) / cp.scale;
}

test("compiled attention matches a dense reference on every case", () => {
  const cp = fixture();
  const { metrics, predictions } = run(cp);
  const model = compile(cp);
  assert.equal(model.module_sha256, metrics.module_sha256);
  assert.equal(model.instructions_per_score, metrics.instructions_per_score);
  for (let i = 1535; i >= 0; i--) assert.equal(model.score(i), predictions[i]);
  for (const bad of [-1, "0", 1.5, 1536, false]) assert.throws(() => model.score(bad));
  assert.equal(metrics.score_calls, 1536);
  assert.equal(metrics.total_instructions, 1536 * 1255);
  assert.equal(predictions.length, 1536);
  assert(new Set(predictions).size > 4);
  predictions.forEach((y, id) => assert(Math.abs(y - reference(cp, id)) < 1e-10));
});

test("invalid scale, weights and shape are refused", () => {
  const short = fixture();
  short.checkpoint[4][2].pop();
  assert.throws(() => run(short));
  assert.throws(() => run({ ...fixture(), scale: 1024 }));
  for (const x of [Infinity, -32768, "4", null, 0.25]) {
    const cp = fixture();
    cp.checkpoint[1][0][3] = x;
    assert.throws(() => run(cp));
  }
});

test("valid Wasm with a different section or opcode fails inspection", () => {
  const bytes = generate(fixture());
  const changed = Buffer.from(bytes);
  changed[changed.length - 2] = 0xa1; // f64.sub
  const extra = Buffer.concat([bytes, Buffer.from([0, 1, 0])]);
  for (const b of [changed, extra]) {
    assert(WebAssembly.validate(b));
    assert.throws(() => inspect(b));
  }
});
