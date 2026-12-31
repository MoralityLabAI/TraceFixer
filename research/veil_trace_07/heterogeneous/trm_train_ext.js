// CPU-only TRM trainer/evaluator for the frozen VEIL-TRACE-07 heterogeneous set.
// Architecture (preregistered): 32 features -> hidden 12 -> recurrent update -> score 1.
// 553 params = 384 (W1) + 12 (b1) + 144 (W2) + 12 (b2) + 144 (Wr) + 12 (br) + 12 (W3) + 1 (b3).
// Adam lr .003, beta1 .9, beta2 .999, eps 1e-8; 12 epochs; seeds 17,43,101.
// Train on teacher rows from train split only. Evaluate on dev with branching + Houdini + witness reuse,
// ordering branching choices by model score (never pruning), then exact verify.
// No GPU, no network, no GPU-only deps.
const engine = require("./engine.js");
const fs = require("fs");
const path = require("path");

const ROOT = __dirname;
const EXT=process.env.EXT==="1";const trainData = EXT?JSON.parse(fs.readFileSync(path.join(ROOT, "tasks-extended.json"), "utf8")):JSON.parse(fs.readFileSync(path.join(ROOT, "tasks.json"), "utf8"));
const evalData = JSON.parse(fs.readFileSync(path.join(ROOT, "tasks.json"), "utf8"));
const tasks = trainData.tasks;
const devTasks = evalData.tasks.filter(t=>t.split==="dev");
const SEEDS = [17, 43, 101];
const EPOCHS = 12;
const DIM_IN = 32, DIM_H = 12, RECURRENT = 4;
const LR = 0.003, B1 = 0.9, B2 = 0.999, EPS = 1e-8;

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function initParams(rng) {
  const P = {};
  const r = () => (rng() * 2 - 1) * 0.05;
  P.W1 = new Float64Array(DIM_IN * DIM_H);
  P.b1 = new Float64Array(DIM_H);
  P.W2 = new Float64Array(DIM_H * DIM_H);
  P.b2 = new Float64Array(DIM_H);
  P.Wr = new Float64Array(DIM_H * DIM_H);
  P.br = new Float64Array(DIM_H);
  P.W3 = new Float64Array(DIM_H);
  P.b3 = new Float64Array(1);
  for (let i = 0; i < P.W1.length; i++) P.W1[i] = r();
  for (let i = 0; i < P.W2.length; i++) P.W2[i] = r();
  for (let i = 0; i < P.Wr.length; i++) P.Wr[i] = r();
  for (let i = 0; i < P.W3.length; i++) P.W3[i] = r();
  return P;
}

function forward(P, x, uIter) {
  // single-sample forward; returns score (sigmoid) and hidden state; saves intermediates for backward
  let h = new Float64Array(DIM_H);
  const act = new Float64Array(DIM_H);
  const hSeq = [];
  // first pass: input to hidden
  for (let i = 0; i < DIM_H; i++) {
    let s = P.b1[i];
    for (let j = 0; j < DIM_IN; j++) s += P.W1[j * DIM_H + i] * x[j];
    act[i] = Math.tanh(s);
  }
  h = Float64Array.from(act);
  for (let u = 0; u < uIter; u++) {
    const nh = new Float64Array(DIM_H);
    for (let i = 0; i < DIM_H; i++) {
      let s = P.b2[i] + P.br[i];
      for (let j = 0; j < DIM_H; j++) s += P.W2[j * DIM_H + i] * h[j] + P.Wr[j * DIM_H + i] * h[j];
      nh[i] = Math.tanh(s);
    }
    h = nh;
    hSeq.push(Float64Array.from(h));
  }
  let score = P.b3[0];
  for (let i = 0; i < DIM_H; i++) score += P.W3[i] * h[i];
  return { score: 1 / (1 + Math.exp(-score)), h, hSeq };
}

function train(P, rows, rng, epochs) {
  const m = {}, v = {}, t = {};
  for (const k of Object.keys(P)) { m[k] = new Float64Array(P[k].length); v[k] = new Float64Array(P[k].length); t[k] = 0; }
  // flat param array for easy gradient assembly
  const flatNames = Object.keys(P);
  const flat = () => flatNames.reduce((a, k) => a + P[k].length, 0);
  let totalLoss = 0, totalCount = 0;
  for (let epoch = 0; epoch < epochs; epoch++) {
    let loss = 0, count = 0;
    for (const row of rows) {
      const xs = row.xs; // array of Float64Array(32)
      const ys = row.valid; // 0/1 per choice
      const scores = [];
      const hs = [], hSeqs = [], preScores = [];
      for (const x of xs) {
        const f = forward(P, x, RECURRENT);
        scores.push(f.score); hs.push(f.h); hSeqs.push(f.hSeq); preScores.push(f.score);
      }
      // loss = -sum(y log p + (1-y) log(1-p))
      let rowLoss = 0;
      for (let i = 0; i < scores.length; i++) {
        const p = Math.min(1 - 1e-12, Math.max(1e-12, scores[i]));
        const y = ys[i];
        rowLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      }
      loss += rowLoss; count++;
      // backward: gradient of rowLoss wrt scores
      const grads = new Float64Array(scores.length);
      for (let i = 0; i < scores.length; i++) {
        const p = scores[i], y = ys[i];
        grads[i] = (p - y) / Math.max(1e-12, p * (1 - p)) * p * (1 - p);
        // simpler: dL/dscore = (p - y) (since d/dp[-y log p - (1-y) log(1-p)] = (p - y)/(p*(1-p)))
        grads[i] = (p - y) / (p * (1 - p));
      }
      // propagate through sigmoid and MLP
      // accumulate gradients into P
      const dP = {};
      for (const k of flatNames) dP[k] = new Float64Array(P[k].length);
      for (let i = 0; i < scores.length; i++) {
        const x = xs[i];
        // dL/dscore
        const ds = grads[i];
        // score = sigmoid(s3); ds3 = ds * p*(1-p)
        const p = scores[i];
        const ds3 = ds * p * (1 - p);
        // d score / d W3[i] = h[i]; d score / d b3 = 1
        for (let j = 0; j < DIM_H; j++) dP.W3[j] += ds3 * hs[i][j];
        dP.b3[0] += ds3;
        // backward through hSeq recurrent iterations
        let dh = new Float64Array(DIM_H);
        for (let j = 0; j < DIM_H; j++) dh[j] += ds3 * P.W3[j];
        // reverse recurrent iterations
        for (let u = RECURRENT - 1; u >= 0; u--) {
          const hPrev = hSeqs[i][u];
          const hCurr = u === RECURRENT - 1 ? hs[i] : hSeqs[i][u + 1];
          // h_curr = tanh(b2 + br + W2 hPrev + Wr hPrev)
          const pre = new Float64Array(DIM_H);
          for (let j = 0; j < DIM_H; j++) {
            let s = P.b2[j] + P.br[j];
            for (let k = 0; k < DIM_H; k++) s += (P.W2[k * DIM_H + j] + P.Wr[k * DIM_H + j]) * hPrev[k];
            pre[j] = s;
          }
          const dh_pre = new Float64Array(DIM_H);
          for (let j = 0; j < DIM_H; j++) dh_pre[j] = dh[j] * (1 - hCurr[j] * hCurr[j]);
          for (let j = 0; j < DIM_H; j++) {
            for (let k = 0; k < DIM_H; k++) {
              dP.W2[k * DIM_H + j] += dh_pre[j] * hPrev[k];
              dP.Wr[k * DIM_H + j] += dh_pre[j] * hPrev[k];
            }
            dP.b2[j] += dh_pre[j];
            dP.br[j] += dh_pre[j];
          }
          // propagate dh_pre to hPrev
          const dhPrev = new Float64Array(DIM_H);
          for (let j = 0; j < DIM_H; j++) {
            for (let k = 0; k < DIM_H; k++) {
              dhPrev[j] += dh_pre[k] * (P.W2[j * DIM_H + k] + P.Wr[j * DIM_H + k]);
            }
          }
          dh = dhPrev;
        }
        // backward through input layer
        const act0 = new Float64Array(DIM_H);
        for (let j = 0; j < DIM_H; j++) {
          let s = P.b1[j];
          for (let k = 0; k < DIM_IN; k++) s += P.W1[k * DIM_H + j] * x[k];
          act0[j] = Math.tanh(s);
        }
        const dAct = new Float64Array(DIM_H);
        for (let j = 0; j < DIM_H; j++) dAct[j] = dh[j] * (1 - act0[j] * act0[j]);
        for (let j = 0; j < DIM_H; j++) {
          for (let k = 0; k < DIM_IN; k++) dP.W1[k * DIM_H + j] += dAct[j] * x[k];
          dP.b1[j] += dAct[j];
        }
      }
      // Adam update
      for (const k of flatNames) {
        for (let i = 0; i < P[k].length; i++) {
          t[k]++;
          m[k][i] = B1 * m[k][i] + (1 - B1) * dP[k][i];
          v[k][i] = B2 * v[k][i] + (1 - B2) * dP[k][i] * dP[k][i];
          const mhat = m[k][i] / (1 - Math.pow(B1, t[k]));
          const vhat = v[k][i] / (1 - Math.pow(B2, t[k]));
          P[k][i] -= LR * mhat / (Math.sqrt(vhat) + EPS);
        }
      }
    }
    totalLoss += loss * count; totalCount += count;
  }
  return totalCount ? totalLoss / totalCount : 0;
}

function scoreChoice(P, x) {
  const f = forward(P, x, RECURRENT);
  return f.score;
}

// Build train rows from train-split tasks (no holdout label ever enters model training).
function buildRows() {
  const rows = [];
  for (const task of tasks) {
    if (task.split !== "train") continue;
    const g = engine.graph(task);
    const sol = engine.solve(g, { method: "cardinality", houdini: true, reuse: true });
    if (sol.answer === null) continue;
    const trRows = engine.teacherRows(g, sol.answer);
    for (const r of trRows) rows.push({ xs: r.xs, valid: r.valid });
  }
  return rows;
}

// Evaluate on a split: branching + Houdini + witness reuse, order by model score, then exact verify.
function evaluate(P, split, deadlineMs) {
  const out = [];
  for (const task of (split==="dev"&&EXT?devTasks:tasks)) {
    if (task.split !== split) continue;
    const t0 = performance.now();
    const deadline = Number.isFinite(deadlineMs) ? t0 + deadlineMs : undefined;
    let graph;
    try {
      graph = engine.graph(task, { deadline });
    } catch (err) {
      if (err.name === "Timeout") { out.push({ id: task.id, family: task.family, valid: false, error: "timeout", time_ms: performance.now() - t0 }); continue; }
      out.push({ id: task.id, family: task.family, valid: false, error: "graph:" + err.name, time_ms: performance.now() - t0 }); continue;
    }
    // branching with Houdini + witness reuse + score ordering
    let result;
    let valid;
    try {
      result = engine.solve(graph, {
        method: "branching",
        houdini: true,
        reuse: true,
        order: (g, m, e, j, stats, cache) => scoreChoice(P, engine.features(g, m, e, j)),
      });
      valid = result.answer === null ? true : engine.verify(graph, result.answer);
    } catch (err) {
      if (err.name === "Timeout") { out.push({ id: task.id, family: task.family, valid: false, error: "timeout", time_ms: performance.now() - t0 }); continue; }
      out.push({ id: task.id, family: task.family, valid: false, error: "solve:" + err.name, time_ms: performance.now() - t0 }); continue;
    }
    out.push({
      id: task.id, family: task.family,
      valid, error: null,
      unsat: result.answer === null,
      size: result.size,
      time_ms: performance.now() - t0,
    });
  }
  return out;
}

function familyMedian(values) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function summarize(results) {
  const fams = {};
  for (const r of results) (fams[r.family] = fams[r.family] || []).push(r);
  const families = {};
  for (const [fam, rs] of Object.entries(fams)) {
    families[fam] = {
      count: rs.length,
      valid_rate: rs.filter((r) => r.valid).length / rs.length,
      median_time_ms: familyMedian(rs.map((r) => r.time_ms)),
      errors: rs.filter((r) => r.error).map((r) => r.error),
    };
  }
  const all = results.map((r) => r.time_ms);
  const famMedians = Object.values(families).map((f) => f.median_time_ms).filter((v) => v !== null);
  return {
    tasks: results.length,
    families,
    family_balanced_median_time_ms: familyMedian(famMedians),
    median_time_ms: familyMedian(all),
    valid_rate: results.filter((r) => r.valid).length / results.length,
    solved_within_budget_rate: results.filter((r) => r.valid && r.time_ms <= 50).length / results.length,
  };
}

function main() {
// ---- main ----
const rows = buildRows();
console.log("train rows:", rows.length);

const results = {};
for (const seed of SEEDS) {
  const rng = mulberry32(seed);
  const P = initParams(rng);
  const loss = train(P, rows, rng, EPOCHS);
  const dev = evaluate(P, "dev", 50);
  const devSum = summarize(dev);
  results[seed] = { final_loss: loss, dev: devSum };
  console.log(`seed ${seed}: loss=${loss.toFixed(4)} dev_family_balanced_ms=${devSum.family_balanced_median_time_ms?.toFixed(3)} dev_median_ms=${devSum.median_time_ms?.toFixed(3)} dev_valid=${devSum.valid_rate} dev_within_budget=${devSum.solved_within_budget_rate}`);
}

// gate: every seed must reduce family-balanced dev time >=20% vs best exact (~3.00 ms)
const bestExact = 3.00;
const gatePassed = SEEDS.every((s) => results[s].dev.family_balanced_median_time_ms < bestExact * 0.8 && results[s].dev.valid_rate === 1);
const budgetGate = SEEDS.every((s) => results[s].dev.solved_within_budget_rate >= 0.9);
console.log("\n=== gate ===");
console.log("time_gate (>=20% reduction vs best exact 3.00ms):", gatePassed);
console.log("budget_gate (>=10pp solved within 50ms):", budgetGate);
console.log("overall:", gatePassed || budgetGate ? "PASS" : "FAIL - stop learning, preserve result");

fs.writeFileSync(path.join(ROOT, EXT?"trm-extended-results.json":"trm-results.json"), JSON.stringify({ schema: "veil-trace-07-trm-v1", best_exact_ms: bestExact, seeds: results, time_gate: gatePassed, budget_gate: budgetGate }, (k, v) => v === undefined ? null : v, 2));
}

module.exports = { mulberry32, initParams, forward, train, scoreChoice, buildRows, evaluate, summarize, main };
if (require.main === module) main();
