"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { compile, generate, inspect, run } = require("./pure");

function fixture(width) {
  const edge = [32767, -32767, -1, 0, 1, -64, 63, 64, -65, 8192, -8193];
  const matrix = Array.from({ length: 14 }, (_, row) =>
    Array.from({ length: width }, (_, col) => edge[(row * 5 + col) % edge.length]));
  return { matrix, bias: -32767, scale: 1024 };
}

function reference(cp, id) {
  let score = cp.scale * cp.bias;
  const w = cp.matrix;
  for (let j = 0; j < w[0].length; j++) {
    let h = w[12][j];
    for (let i = 0; i < 12; i++) h += ((id >> i) & 1 ? 1 : -1) * w[i][j];
    score += Math.max(h, 0) * w[13][j];
  }
  return score;
}

test("all 12-bit inputs match direct evaluation at each width", () => {
  for (const width of [4, 16, 64]) {
    const cp = fixture(width);
    const { predictions, metrics } = run({ trial: cp });
    assert.equal(metrics.score_calls, 4096);
    assert.equal(metrics.total_instructions, 4096 * (94 * width + 1));
    const reverse = compile(cp);
    assert.equal(reverse.module_sha256, metrics.models.trial.module_sha256);
    for (let i = 4095; i >= 0; i--) {
      assert.equal(predictions.trial[i], reference(cp, i));
      assert.equal(reverse.score(i), predictions.trial[i]);
    }
  }
});

test("constant checkpoints stay frozen across calls", () => {
  const cp = fixture(4);
  const model = compile(cp);
  const original = model.score(0);
  cp.bias += 3;
  assert.equal(model.score(0), original);
  assert.notEqual(compile(cp).module_sha256, model.module_sha256);
});

test("bounds and types apply before WebAssembly conversion", () => {
  const good = fixture(4);
  const model = compile(good);
  for (const id of [-1, 4096, 1.5, true, null, "0", NaN, Infinity]) {
    assert.throws(() => model.score(id));
  }
  for (const bad of [null, {}, fixture(65), { ...good, bias: 32768 },
    { ...good, scale: "1024" }, { ...good, extra: 42 },
    { ...good, matrix: good.matrix.slice(1) }]) assert.throws(() => compile(bad));
  for (const bad of [-32768, 32768, false, NaN, 0.1, "1", null]) {
    const cp = fixture(4);
    cp.matrix[12][3] = bad;
    assert.throws(() => compile(cp));
  }
  const short = fixture(16);
  short.matrix[3].pop();
  assert.throws(() => compile(short));
});

test("shape check rejects even valid Wasm outside the declared subset", () => {
  const bytes = generate(fixture(4));
  assert.equal(inspect(bytes, 4), 377);
  assert.throws(() => inspect(bytes, 16));
  const modified = Buffer.from(bytes);
  modified[modified.length - 2] = 0x7d; // i64.sub in place of i64.add
  const extended = Buffer.concat([bytes, Buffer.from([0, 1, 0])]); // custom section
  for (const candidate of [modified, extended]) {
    assert(WebAssembly.validate(candidate));
    assert.throws(() => inspect(candidate, 4));
  }
});
