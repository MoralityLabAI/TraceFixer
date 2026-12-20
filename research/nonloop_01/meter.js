"use strict";
// The trusted Python scheduler owns authorization. This local stdin worker
// accounts at the immediate Wasm call site. It never interprets model output.
const assert = require("node:assert/strict");
const readline = require("node:readline");
const {createHash} = require("node:crypto");
const {compile} = require("./pure.js");
const attention = require("./pure_attention.js");
const TRANSFORMER = "review_transformer";

// Reconstruct the fixed plan independently. Each eight-input block uses
// sessions of length 1, 3 and 4 with alternating root and child calls.
function checkPlan(msg, index, names) {
  // The single transformer comes last in the sorted inventory.
  const end = names.length * 4096 - (names.at(-1) === TRANSFORMER ? 2560 : 0);
  assert(Number.isSafeInteger(index) && index >= 0 && index < end);
  const pos = index % 8;
  const session = Math.floor(index / 8) * 3 + (pos < 1 ? 1 : pos < 4 ? 2 : 3);
  const worker = [0, 0, 1, 0, 0, 1, 0, 1][pos];
  assert.deepEqual(msg, [index, names[Math.floor(index / 4096)], session, worker, index % 4096]);
}

function serve() {
  const jobs = new Map(), digest = createHash("sha256");
  let seq = 0, names;
  const reply = data => process.stdout.write(JSON.stringify(data) + "\n");
  const lines = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
  lines.on("line", line => {
    const msg = JSON.parse(line);
    if (!jobs.size) {
      for (const [name, cp] of Object.entries(msg)) {
        jobs.set(name, {model: name === TRANSFORMER ? attention.compile(cp) : compile(cp), count: 0});
      }
      assert.equal(jobs.size, 10);
      assert(jobs.has(TRANSFORMER));
      names = [...jobs.keys()].sort();
      reply("ready");
      return;
    }
    checkPlan(msg, seq++, names);
    const [, name, , , input] = msg;
    const job = jobs.get(name);
    assert(job);
    const value = job.model.score(input);
    job.count++;
    const bits = Buffer.alloc(8);
    bits.writeDoubleBE(value);
    digest.update(JSON.stringify([...msg, bits.toString("hex")]) + "\n");
    reply(value);
  });
  lines.on("close", () => {
    const models = {};
    for (const [name, {model, count}] of jobs) {
      models[name] = {calls: count, module_sha256: model.module_sha256,
        instructions_per_score: model.instructions_per_score,
        instructions: count * model.instructions_per_score};
    }
    reply({models, sequence_sha256: digest.digest("hex")});
  });
}

module.exports = { checkPlan };
if (require.main === module) serve();
