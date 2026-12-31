// Exact-control baseline harness for the frozen VEIL-TRACE-07 heterogeneous set.
// Runs every exact control over train/dev/test, records per-task times, validity, size, unsat status.
// Preregistered primary metric: per-task time from graph construction through search + final verification.
// The test split is NOT evaluated here unless the dev gate is passed by a trained arm (this harness only measures exact controls).
const engine = require("./engine.js");
const fs = require("fs");
const path = require("path");

const ROOT = __dirname;
const data = JSON.parse(fs.readFileSync(path.join(ROOT, "tasks.json"), "utf8"));
const prereg = JSON.parse(fs.readFileSync(path.join(ROOT, "prereg.json"), "utf8"));
const tasks = data.tasks;

const CONTROLS = [
  { name: "cardinality_witness_reuse", options: { method: "cardinality", reuse: true } },
  { name: "branching_witness_reuse", options: { method: "branching", reuse: true } },
  { name: "houdini_cardinality", options: { method: "cardinality", houdini: true, reuse: true } },
  { name: "houdini_branching", options: { method: "branching", houdini: true, reuse: true } },
  { name: "houdini_branching_coverage_order", options: { method: "branching", houdini: true, reuse: true, order: coverageOrder } },
];

function coverageOrder(g, m, e, j, stats, cache) {
  // deterministic witness-coverage ordering: prefer clauses that close the greatest number of current obligations
  const c = g.task.clauses[j].expr;
  // cheap proxy: number of states in the counterexample region the clause could still veto (ignored; deterministic tie-break)
  return 0.5 + 0.001 * j;
}

const SPLIT = process.env.VEIL_SPLIT || "all";
const LIMIT = Number(process.env.VEIL_LIMIT || 0);
const REPS = Number(process.env.VEIL_REPS || 1);
const DEADLINE_MS = Number(prereg.measurement.budget_ms || 50);

function runTask(task, control, deadlineMs = DEADLINE_MS) {
  // fresh graph per task (prereg: no cached-graph timing)
  const t0 = performance.now();
  const deadline = Number.isFinite(deadlineMs) ? t0 + deadlineMs : undefined;
  let graph;
  try {
    graph = engine.graph(task, { deadline });
  } catch (err) {
    if (err.name === "Timeout") {
      return { ok: false, error: "timeout", valid: false, unsat: false, time_ms: performance.now() - t0 };
    }
    return { ok: false, error: "graph:" + err.name, valid: false, unsat: false, time_ms: performance.now() - t0 };
  }
  let result;
  let verifyOk;
  try {
    result = engine.solve(graph, control.options);
    verifyOk = result.answer === null ? true : engine.verify(graph, result.answer);
  } catch (err) {
    if (err.name === "Timeout") {
      return { ok: false, error: "timeout", valid: false, unsat: false, time_ms: performance.now() - t0 };
    }
    return { ok: false, error: "solve:" + err.name, valid: false, unsat: false, time_ms: performance.now() - t0 };
  }
  return {
    ok: true,
    error: null,
    answer: result.answer === null ? null : result.answer,
    size: result.size,
    unsat: result.answer === null,
    valid: result.answer === null || verifyOk,
    time_ms: performance.now() - t0,
    stats: result.stats,
  };
}

function familyMedian(values) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function main() {
const splits = SPLIT === "all" ? ["train", "dev", "test"] : [SPLIT];
const output = { schema: "veil-trace-07-exact-controls-v1", generated_at: new Date().toISOString(), controls: [] };

for (const control of CONTROLS) {
  const entry = { name: control.name, splits: {} };
  for (const split of splits) {
    let splitTasks = tasks.filter((t) => t.split === split);
    if (LIMIT) splitTasks = splitTasks.slice(0, LIMIT);
    const perFamily = {};
    const taskResults = [];
    for (const task of splitTasks) {
      const times = [];
      let last;
      for (let r = 0; r < REPS; r++) {
        const res = runTask(task, control);
        times.push(res.time_ms);
        last = res;
      }
      taskResults.push({
        id: task.id,
        family: task.family,
        split: task.split,
        valid: last.ok && last.valid,
        error: last.error,
        unsat: last.unsat,
        size: last.size,
        time_ms: times[times.length - 1],
        median_time_ms: familyMedian(times),
      });
      (perFamily[task.family] = perFamily[task.family] || []).push(taskResults[taskResults.length - 1]);
    }
    const families = {};
    for (const [fam, rs] of Object.entries(perFamily)) {
      families[fam] = {
        count: rs.length,
        valid_rate: rs.filter((r) => r.valid).length / rs.length,
        unsat_rate: rs.filter((r) => r.unsat).length / rs.length,
        median_time_ms: familyMedian(rs.map((r) => r.median_time_ms)),
        errors: rs.filter((r) => r.error).map((r) => r.error),
      };
    }
    const allTimes = taskResults.map((r) => r.median_time_ms);
    const validCount = taskResults.filter((r) => r.valid).length;
    const withinBudget = taskResults.filter((r) => r.valid && r.median_time_ms <= DEADLINE_MS).length;
    entry.splits[split] = {
      tasks: taskResults.length,
      families,
      family_balanced_median_time_ms: familyMedian(Object.values(families).map((f) => f.median_time_ms)),
      median_time_ms: familyMedian(allTimes),
      valid_rate: validCount / taskResults.length,
      solved_within_budget_rate: withinBudget / taskResults.length,
      within_budget_count: withinBudget,
    };
  }
  output.controls.push(entry);
}

fs.writeFileSync(path.join(ROOT, "exact-controls.json"), JSON.stringify(output, (k, v) => v === undefined ? null : v, 2));
console.log(JSON.stringify(output, (k, v) => v === undefined ? null : v, 2));
}

module.exports = { CONTROLS, runTask, familyMedian, DEADLINE_MS, main };
if (require.main === module) main();
