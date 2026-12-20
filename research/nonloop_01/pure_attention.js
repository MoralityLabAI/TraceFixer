"use strict";
// Compile the one-block classifier in attention.py for its fixed vocabulary.
// No positions are embedded. Always reduce the four sections in ID order.
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const DOMAIN = 24 * 64;
const PREFIX = Buffer.from([
  0, 97, 115, 109, 1, 0, 0, 0,
  1, 6, 1, 0x60, 1, 0x7f, 1, 0x7c, // score(i32) -> f64
  3, 2, 1, 0,
  7, 9, 1, 5, 115, 99, 111, 114, 101, 0, 0,
  10, // Only the code section follows.
]);

function size(n) {
  assert(Number.isInteger(n) && n >= 0 && n < 16384);
  return n < 128 ? [n] : [128 | (n & 127), n >> 7];
}

function unpack({ checkpoint, scale }) {
  const shapes = [[6, 6], [6, 6], [6, 6], [6, 6], [6, 12], [12, 6], [6]];
  assert.equal(scale, 4096);
  assert(Array.isArray(checkpoint) && checkpoint.length === shapes.length);
  function decode(x, dims) {
    if (!dims.length) {
      assert(Number.isInteger(x) && Math.abs(x) < 32768);
      return x / scale;
    }
    assert(Array.isArray(x) && x.length === dims[0]);
    return Array.from(x, v => decode(v, dims.slice(1)));
  }
  return shapes.map((shape, i) => decode(checkpoint[i], shape));
}

function generate(data) {
  const [wq, wk, wv, wo, w1, w2, read] = unpack(data);
  // Locals 1..4: unnormalized attention, 5: sum, 6..11: context,
  // 12..17: first residual, 18..29: feed-forward hidden layer.
  const body = [1, 29, 0x7c];
  const get = i => body.push(0x20, i);
  const set = i => body.push(0x21, i);
  const num = x => {
    assert(Number.isFinite(x));
    const b = Buffer.alloc(8);
    b.writeDoubleLE(x);
    body.push(0x44, ...b);
  };
  // The low two bits encode the queried section. Bits 2..5 encode votes.
  const queryIs = q => body.push(0x20, 0, 0x41, 3, 0x71, 0x41, q, 0x46);
  function byVote(s, fn) {
    num(fn(1)); num(fn(-1));
    body.push(0x20, 0, 0x41, 4 << s, 0x71, 0x1b);
  }
  function sum(n, term) {
    for (let i = 0; i < n; i++) {
      term(i);
      if (i) body.push(0xa0);
    }
  }
  const project = (first, w, j) => sum(w.length, i => {
    get(first + i); num(w[i][j]); body.push(0xa2);
  });

  // Fold Q, K, exp and V on single tokens only. The signed weight bound
  // implies |z| < 6*16*16/sqrt(6) < 628, so exp(z) and its four-term
  // sum are finite and positive in f64 without a data-dependent shift.
  for (let s = 0; s < 4; s++) {
    for (let q = 0; q < 4; q++) {
      byVote(s, vote => {
        let dot = 0;
        for (let j = 0; j < 6; j++)
          dot += (wq[q][j] + wq[5][j]) * (wk[s][j] + vote * wk[4][j]);
        return Math.exp(dot / Math.sqrt(6));
      });
      // Ascending queries allow a chain of select instructions.
      if (q > 0) {
        queryIs(q); body.push(0x45, 0x1b); // keep previous unless q matches
      }
    }
    set(1 + s);
  }
  sum(4, s => get(1 + s)); set(5);
  for (let j = 0; j < 6; j++) {
    sum(4, s => {
      get(1 + s); get(5); body.push(0xa3);
      byVote(s, vote => wv[s][j] + vote * wv[4][j]);
      body.push(0xa2);
    });
    set(6 + j);
  }
  for (let j = 0; j < 6; j++) {
    project(6, wo, j);
    if (j < 4) { queryIs(j); body.push(0xb7); }
    else num(j === 5 ? 1 : 0);
    body.push(0xa0); set(12 + j);
  }
  for (let j = 0; j < 12; j++) {
    project(12, w1, j); num(0); body.push(0xa5); set(18 + j);
  }
  sum(6, j => {
    get(12 + j); project(18, w2, j); body.push(0xa0);
    num(read[j]); body.push(0xa2);
  });
  body.push(0x0b);
  const code = [1, ...size(body.length), ...body];
  return Buffer.from([...PREFIX, ...size(code.length), ...code]);
}

// The Wasm validator checks stack types. This additional scan permits only
// local access, constants, select, bit tests and numeric operations.
function inspect(bytes) {
  assert(Buffer.isBuffer(bytes) && WebAssembly.validate(bytes));
  assert(bytes.subarray(0, PREFIX.length).equals(PREFIX));
  let p = PREFIX.length;
  function length() {
    const x = bytes[p++];
    return x < 128 ? x : (x & 127) + 128 * bytes[p++];
  }
  assert.equal(length(), bytes.length - p);
  assert.equal(bytes[p++], 1);
  assert.equal(length(), bytes.length - p);
  assert.deepEqual([...bytes.subarray(p, p + 3)], [1, 29, 0x7c]);
  p += 3;
  let count = 0;
  while (p < bytes.length - 1) {
    const op = bytes[p++];
    if (op === 0x44) p += 8;
    else if ([0x20, 0x21, 0x41].includes(op)) assert(bytes[p++] < 64);
    else assert([0x1b, 0x45, 0x46, 0x71, 0xa0, 0xa2, 0xa3, 0xa5, 0xb7].includes(op));
    count++;
  }
  assert.equal(p, bytes.length - 1);
  assert.equal(bytes[p], 0x0b);
  assert.equal(count, 1255);
  return count;
}

function compile(data) {
  const bytes = generate(data);
  const count = inspect(bytes);
  const mod = new WebAssembly.Module(bytes);
  assert.deepEqual(WebAssembly.Module.imports(mod), []);
  assert.deepEqual(WebAssembly.Module.exports(mod), [{ name: "score", kind: "function" }]);
  const { score } = new WebAssembly.Instance(mod, {}).exports;
  return {
    module_sha256: createHash("sha256").update(bytes).digest("hex"),
    instructions_per_score: count,
    score(id) {
      assert(Number.isInteger(id) && id >= 0 && id < DOMAIN);
      const y = score(id);
      assert(Number.isFinite(y));
      return y;
    },
  };
}

function run(data) {
  const model = compile(data);
  const count = model.instructions_per_score;
  const predictions = Array.from({ length: DOMAIN }, (_, id) => model.score(id));
  return {
    metrics: {
      module_sha256: model.module_sha256,
      runtime: "Wasm i32 -> f64, canonical section order, no imports or persistent state",
      unit: "executed Wasm opcodes excluding end, declarations and host work",
      instructions_per_score: count, score_calls: DOMAIN, total_instructions: count * DOMAIN,
    },
    predictions,
  };
}

module.exports = { generate, inspect, compile, run };
if (require.main === module) {
  console.log(JSON.stringify(run(JSON.parse(require("node:fs").readFileSync(0, "utf8")))));
}
