"use strict";
// Consolidated closed finite integer/Boolean DSL, exact transition evaluator,
// and Houdini + cardinality inductive certificate solver (from VT07 engine.js).
// Zero eval, zero dynamic code compilation, zero network or external side effects.

const assert = (v, m) => {
  if (!v) throw new Error(m);
};

const pop = (m) => {
  let n = 0;
  for (; m; m &= m - 1) n++;
  return n;
};

const bits = (m) => {
  const a = [];
  for (let j = 0; m; j++, m >>>= 1) if (m & 1) a.push(j);
  return a;
};

class Timeout extends Error {
  constructor() {
    super("task deadline exceeded");
    this.name = "Timeout";
  }
}

class SolverBudgetExceeded extends Error {
  constructor(limit) {
    super(`solver check budget exceeded (max_solver_checks=${limit})`);
    this.name = "SolverBudgetExceeded";
    this.limit = limit;
  }
}

function checkTime(deadline) {
  if (deadline !== undefined && deadline !== null && performance.now() > deadline) {
    throw new Timeout();
  }
}

function text(e) {
  return Array.isArray(e) ? "(" + e.map(text).join(" ") + ")" : String(e);
}

function typeCheckExpr(e, names) {
  if (typeof e === "number") {
    assert(Number.isSafeInteger(e), "literal integer");
    return "int";
  }
  if (typeof e === "boolean") return "bool";
  if (typeof e === "string") {
    assert(names.has(e), "expression variable: " + e);
    return "int";
  }
  assert(Array.isArray(e) && e.length >= 2 && typeof e[0] === "string", "expression AST");
  const [op, ...a] = e;
  const ts = a.map((x) => typeCheckExpr(x, names));
  const arity = a.length;
  if (["+", "*", "min", "max"].includes(op)) {
    assert(arity >= 2 && ts.every((t) => t === "int"), "integer expression arity/type");
    return "int";
  }
  if (op === "-" || op === "abs" || op === "mod") {
    assert(
      (op === "-" ? arity === 1 || arity === 2 : op === "abs" ? arity === 1 : arity === 2) &&
        ts.every((t) => t === "int"),
      "integer expression arity/type"
    );
    return "int";
  }
  if (["eq", "ne", "lt", "le", "gt", "ge"].includes(op)) {
    assert(arity === 2 && ts.every((t) => t === "int"), "comparison arity/type");
    return "bool";
  }
  assert(["and", "or", "not", "implies"].includes(op) && ts.every((t) => t === "bool"), "boolean operator/type");
  assert(op === "not" ? arity === 1 : op === "implies" ? arity === 2 : arity >= 1, "boolean arity");
  return "bool";
}

function validateTask(task) {
  assert(task && typeof task === "object", "task object");
  assert(Array.isArray(task.variables) && task.variables.length > 0, "variables");
  const names = new Set();
  let stateCount = 1;
  for (const v of task.variables) {
    assert(
      v && typeof v.name === "string" && /^[A-Za-z][A-Za-z0-9_]*$/.test(v.name) && !names.has(v.name),
      "distinct variable names"
    );
    names.add(v.name);
    assert(
      Array.isArray(v.values) &&
        v.values.length > 0 &&
        v.values.every(Number.isSafeInteger) &&
        new Set(v.values).size === v.values.length,
      "integer domain"
    );
    stateCount *= v.values.length;
  }
  assert(stateCount <= 1000000, "finite state bound");
  const typed = (s) =>
    Array.isArray(s) &&
    s.length === task.variables.length &&
    s.every((x, i) => Number.isSafeInteger(x) && task.variables[i].values.includes(x));
  assert(Array.isArray(task.initial) && task.initial.length > 0 && task.initial.every(typed), "initial states");
  assert(Array.isArray(task.clauses) && task.clauses.length >= 1 && task.clauses.length <= 20, "clause count");
  assert(
    Array.isArray(task.mandatory) &&
      task.mandatory.length > 0 &&
      task.mandatory.every((i) => Number.isInteger(i) && i >= 0 && i < task.clauses.length) &&
      new Set(task.mandatory).size === task.mandatory.length,
    "mandatory indices"
  );
  for (const c of task.clauses) {
    assert(c && typeCheckExpr(c.expr, names) === "bool", "clause type");
    assert(typeof c.text === "string" && c.text === text(c.expr), "clause text/AST agreement");
  }
  assert(Array.isArray(task.actions) && task.actions.length > 0, "actions");
  for (const a of task.actions) {
    assert(
      a &&
        typeof a.stutter === "boolean" &&
        typeCheckExpr(a.guard, names) === "bool" &&
        a.updates &&
        typeof a.updates === "object" &&
        !Array.isArray(a.updates),
      "action"
    );
    for (const [n, e] of Object.entries(a.updates)) {
      assert(names.has(n) && typeCheckExpr(e, names) === "int", "update target/type");
    }
  }
  assert(task.kind === "invariant" || task.kind === "progress", "task kind");
  if (task.kind === "progress") {
    assert(
      task.progress &&
        Array.isArray(task.progress.rank) &&
        task.progress.rank.length > 0 &&
        task.progress.rank.every((e) => typeCheckExpr(e, names) === "int") &&
        typeCheckExpr(task.progress.terminal, names) === "bool",
      "progress schema"
    );
  }
  assert(Array.isArray(task.supplied_witnesses), "witness list");
  for (const w of task.supplied_witnesses) {
    assert(
      w &&
        (w.kind === "closure" || w.kind === "progress") &&
        typed(w.pre) &&
        typed(w.post) &&
        (w.action === null || (Number.isInteger(w.action) && w.action >= 0 && w.action < task.actions.length)),
      "witness schema"
    );
  }
}

function validateWorkflowSpec(spec) {
  assert(spec && typeof spec === "object", "spec object");
  assert(spec.schema === "tracefixer-workflow-spec-v0.1", "spec schema version");
  assert(typeof spec.id === "string" && spec.id.length > 0, "spec id");
  assert(spec.synthetic_only === true, "synthetic_only must be true");
  assert(Array.isArray(spec.variables) && spec.variables.length > 0, "variables");
  const names = new Set();
  let stateCount = 1;
  for (const v of spec.variables) {
    assert(
      v && typeof v.name === "string" && /^[A-Za-z][A-Za-z0-9_]*$/.test(v.name) && !names.has(v.name),
      "distinct variable names"
    );
    names.add(v.name);
    assert(
      Array.isArray(v.values) &&
        v.values.length > 0 &&
        v.values.every(Number.isSafeInteger) &&
        new Set(v.values).size === v.values.length,
      "integer domain"
    );
    stateCount *= v.values.length;
  }
  assert(stateCount <= 1000000, "finite state bound");
  const typed = (s) =>
    Array.isArray(s) &&
    s.length === spec.variables.length &&
    s.every((x, i) => Number.isSafeInteger(x) && spec.variables[i].values.includes(x));
  assert(Array.isArray(spec.initial) && spec.initial.length > 0 && spec.initial.every(typed), "initial states");

  assert(Array.isArray(spec.actions) && spec.actions.length > 0, "actions");
  const actionNames = new Set();
  for (const a of spec.actions) {
    assert(a && typeof a.name === "string" && a.name.length > 0 && !actionNames.has(a.name), "distinct action names");
    actionNames.add(a.name);
    assert(typeof a.synthetic_effect === "string" && a.synthetic_effect.length > 0, "synthetic_effect required");
    assert(typeof a.stutter === "boolean", "action stutter boolean");
    assert(typeCheckExpr(a.guard, names) === "bool", "action guard bool");
    assert(a.updates && typeof a.updates === "object" && !Array.isArray(a.updates), "action updates object");
    for (const [n, e] of Object.entries(a.updates)) {
      assert(names.has(n) && typeCheckExpr(e, names) === "int", "update target/type");
    }
    if (a.required_evidence !== undefined) {
      assert(
        Array.isArray(a.required_evidence) &&
          a.required_evidence.every((k) => typeof k === "string" && k.length > 0),
        "required_evidence strings"
      );
    }
  }

  assert(Array.isArray(spec.obligations), "obligations array");
  const oblIds = new Set();
  for (const o of spec.obligations) {
    assert(o && typeof o.id === "string" && o.id.length > 0 && !oblIds.has(o.id), "distinct obligation ids");
    oblIds.add(o.id);
    assert(typeof o.description === "string" && o.description.length > 0, "obligation description");
    if (o.kind === "action_precondition") {
      assert(actionNames.has(o.action), "action_precondition references declared action");
      assert(typeCheckExpr(o.expr, names) === "bool", "action_precondition expr bool");
    } else if (o.kind === "state_invariant" || o.kind === "terminal_obligation") {
      assert(typeCheckExpr(o.expr, names) === "bool", o.kind + " expr bool");
    } else if (o.kind === "required_event") {
      assert(actionNames.has(o.action), "required_event references declared action");
      const minCount = o.min_count === undefined ? 1 : o.min_count;
      assert(Number.isInteger(minCount) && minCount >= 1, "required_event min_count >= 1");
    } else if (o.kind === "evidence_in_allowlist") {
      assert(actionNames.has(o.action), "evidence_in_allowlist references declared action");
      assert(typeof o.field === "string" && o.field.length > 0, "evidence_in_allowlist field");
      assert(
        typeof o.allowlist_key === "string" &&
          Array.isArray(spec[o.allowlist_key]) &&
          spec[o.allowlist_key].every((x) => typeof x === "string"),
        "evidence_in_allowlist allowlist_key must name a string array on spec"
      );
    } else if (o.kind === "evidence_binding") {
      assert(actionNames.has(o.action), "evidence_binding references declared action");
      assert(typeof o.field === "string" && o.field.length > 0, "evidence_binding field");
      assert(
        Array.isArray(o.source_actions) &&
          o.source_actions.length > 0 &&
          o.source_actions.every((a) => actionNames.has(a)),
        "evidence_binding source_actions must be declared actions"
      );
      assert(typeof o.source_field === "string" && o.source_field.length > 0, "evidence_binding source_field");
      if (o.clear_on_actions !== undefined) {
        assert(
          Array.isArray(o.clear_on_actions) && o.clear_on_actions.every((a) => actionNames.has(a)),
          "evidence_binding clear_on_actions must be declared actions"
        );
      }
    } else {
      throw new Error("unknown obligation kind: " + o.kind);
    }
  }

  if (spec.certificate_spec !== undefined && spec.certificate_spec !== null) {
    validateTask(buildCertificateTask(spec));
  }
}

function buildCertificateTask(spec) {
  assert(spec.certificate_spec && typeof spec.certificate_spec === "object", "certificate_spec object");
  const cs = spec.certificate_spec;
  const task = {
    id: spec.id,
    kind: cs.kind,
    variables: spec.variables,
    initial: spec.initial,
    clauses: cs.clauses,
    mandatory: cs.mandatory,
    actions: spec.actions,
    supplied_witnesses: cs.supplied_witnesses || [],
  };
  if (cs.progress !== undefined) task.progress = cs.progress;
  return task;
}

function expr(e, envObj) {
  if (typeof e === "number") {
    assert(Number.isSafeInteger(e), "integer literal");
    return e;
  }
  if (typeof e === "boolean") return e;
  if (typeof e === "string") {
    assert(Object.hasOwn(envObj, e), "unknown variable: " + e);
    return envObj[e];
  }
  assert(Array.isArray(e) && e.length >= 2, "expression");
  const [op, ...args] = e;
  const a = args.map((x) => expr(x, envObj));
  const ints = () => assert(a.every(Number.isSafeInteger), "integer operands");
  const bools = () => assert(a.every((x) => typeof x === "boolean"), "boolean operands");
  let r;
  switch (op) {
    case "+":
      ints();
      assert(a.length >= 2, "+ arity");
      r = a.reduce((x, y) => x + y, 0);
      break;
    case "*":
      ints();
      assert(a.length >= 2, "* arity");
      r = a.reduce((x, y) => x * y, 1);
      break;
    case "-":
      ints();
      assert(a.length === 1 || a.length === 2, "- arity");
      r = a.length === 1 ? -a[0] : a[0] - a[1];
      break;
    case "mod":
      ints();
      assert(a.length === 2 && a[1] > 0, "mod arity/domain");
      r = ((a[0] % a[1]) + a[1]) % a[1];
      break;
    case "min":
    case "max":
      ints();
      assert(a.length >= 2, "min/max arity");
      r = Math[op](...a);
      break;
    case "abs":
      ints();
      assert(a.length === 1, "abs arity");
      r = Math.abs(a[0]);
      break;
    case "eq":
    case "ne":
    case "lt":
    case "le":
    case "gt":
    case "ge":
      ints();
      assert(a.length === 2, "comparison arity");
      return {
        eq: a[0] === a[1],
        ne: a[0] !== a[1],
        lt: a[0] < a[1],
        le: a[0] <= a[1],
        gt: a[0] > a[1],
        ge: a[0] >= a[1],
      }[op];
    case "and":
      bools();
      return a.every(Boolean);
    case "or":
      bools();
      return a.some(Boolean);
    case "not":
      bools();
      assert(a.length === 1, "not arity");
      return !a[0];
    case "implies":
      bools();
      assert(a.length === 2, "implies arity");
      return !a[0] || a[1];
    default:
      throw new Error("unknown operator " + op);
  }
  assert(Number.isSafeInteger(r), "unsafe integer");
  return r;
}

function states(task) {
  let a = [[]];
  for (const v of task.variables) {
    a = a.flatMap((s) => v.values.map((x) => [...s, x]));
  }
  return a;
}

function env(task, s) {
  assert(s.length === task.variables.length, "state arity");
  const out = {};
  for (let i = 0; i < task.variables.length; i++) out[task.variables[i].name] = s[i];
  return out;
}

function stateObjToVec(spec, obj) {
  assert(obj && typeof obj === "object" && !Array.isArray(obj), "state object");
  const keys = Object.keys(obj);
  assert(keys.length === spec.variables.length, "state variable count mismatch");
  return spec.variables.map((v) => {
    assert(Object.hasOwn(obj, v.name), "missing state variable: " + v.name);
    const val = obj[v.name];
    assert(Number.isSafeInteger(val) && v.values.includes(val), `variable ${v.name}=${val} outside domain`);
    return val;
  });
}

function step(task, s, ai) {
  const a = task.actions[ai];
  const e = env(task, s);
  const g = expr(a.guard, e);
  assert(typeof g === "boolean", "boolean guard");
  if (!g) return null;
  const p = task.variables.map((v, i) => (Object.hasOwn(a.updates, v.name) ? expr(a.updates[v.name], e) : s[i]));
  assert(
    p.every((x, i) => task.variables[i].values.includes(x)),
    "enabled transition outside domain"
  );
  return p;
}

function truth(task, s) {
  const e = env(task, s);
  let m = 0;
  for (let j = 0; j < task.clauses.length; j++) {
    const b = expr(task.clauses[j].expr, e);
    assert(typeof b === "boolean", "boolean clause");
    if (b) m |= 1 << j;
  }
  return m;
}

const lexLess = (a, b) => {
  for (let j = 0; j < a.length; j++) {
    if (a[j] < b[j]) return true;
    if (a[j] > b[j]) return false;
  }
  return false;
};

const fails = (m, e) => (m & e.pm) === m && (e.kind === "progress" || (m & e.qm) !== m);

function graph(task, options = {}) {
  checkTime(options.deadline);
  validateTask(task);
  const ss = states(task);
  const n = task.clauses.length;
  const all = (1 << n) - 1;
  assert(n >= 1 && n <= 20, "bounded vocabulary");
  const idx = new Map(ss.map((s, i) => [s.join(","), i]));
  const masks = ss.map((s, i) => {
    if (i % 16 === 0) checkTime(options.deadline);
    return truth(task, s);
  });
  let initial = all;
  for (const s of task.initial) {
    const key = s.join(",");
    assert(idx.has(key), "initial state domain");
    initial &= masks[idx.get(key)];
  }
  const closure = [];
  const progress = [];
  const edges = [];
  const work = {
    states: ss.length,
    clause_evaluations: ss.length * n,
    guard_evaluations: 0,
    transitions: 0,
    progress_checks: 0,
  };
  const seen = new Set();
  for (let si = 0; si < ss.length; si++) {
    if (si % 16 === 0) checkTime(options.deadline);
    const s = ss[si];
    const se = env(task, s);
    const enabled = [];
    for (let ai = 0; ai < task.actions.length; ai++) {
      work.guard_evaluations++;
      const p = step(task, s, ai);
      if (p === null) continue;
      work.transitions++;
      enabled.push(ai);
      const pi = idx.get(p.join(","));
      assert(pi !== undefined, "successor domain");
      edges.push([si, pi, ai]);
      if (masks[si] & ~masks[pi]) {
        const key = masks[si] + ":" + masks[pi];
        if (!seen.has(key)) {
          closure.push({ kind: "closure", pre: s, post: p, action: ai, pm: masks[si], qm: masks[pi] });
          seen.add(key);
        }
      }
    }
    if (task.kind === "progress") {
      const r = task.progress.rank.map((x) => expr(x, se));
      const term = expr(task.progress.terminal, se);
      const non = enabled.filter((ai) => !task.actions[ai].stutter);
      assert(typeof term === "boolean" && r.every(Number.isSafeInteger), "progress expression types");
      const stateBad = r.some((x) => x < 0) || term !== r.every((x) => x === 0) || (term ? non.length > 0 : non.length === 0);
      work.progress_checks++;
      if (stateBad) {
        progress.push({ kind: "progress", reason: "state", pre: s, post: s, action: null, pm: masks[si], qm: masks[si] });
      }
      for (const ai of enabled) {
        const p = step(task, s, ai);
        const rp = task.progress.rank.map((x) => expr(x, env(task, p)));
        work.progress_checks++;
        const bad = task.actions[ai].stutter ? r.some((x, j) => x !== rp[j]) : !term && !lexLess(rp, r);
        if (bad) {
          progress.push({ kind: "progress", reason: "transition", pre: s, post: p, action: ai, pm: masks[si], qm: truth(task, p) });
        }
      }
    }
  }
  const mandatory = task.mandatory.reduce((m, j) => m | (1 << j), 0);
  const witnesses = task.supplied_witnesses.map((w) => {
    if (w.kind === "closure") {
      assert(w.action !== null, "closure action");
      assert(JSON.stringify(step(task, w.pre, w.action)) === JSON.stringify(w.post), "witness transition");
    } else {
      assert(
        progress.some(
          (e) =>
            e.action === w.action &&
            JSON.stringify(e.pre) === JSON.stringify(w.pre) &&
            JSON.stringify(e.post) === JSON.stringify(w.post)
        ),
        "progress witness"
      );
    }
    const result = { ...w, pm: truth(task, w.pre), qm: truth(task, w.post) };
    assert(fails(mandatory, result), "supplied weak counterexample");
    return result;
  });
  return {
    task,
    n,
    all,
    initial,
    mandatory,
    ss,
    masks,
    edges,
    closure,
    progress,
    obligations: progress.concat(closure),
    witnesses,
    work,
    deadline: options.deadline,
    max_solver_checks: options.max_solver_checks,
  };
}

function counter(g, m, stats = null, cache = null) {
  checkTime(g.deadline);
  const maxChecks = g.max_solver_checks;
  if (cache) {
    for (const e of cache) {
      if (stats) {
        stats.cached_checks++;
        stats.total_checks++;
        if (maxChecks !== undefined && maxChecks !== null && stats.total_checks > maxChecks) {
          throw new SolverBudgetExceeded(maxChecks);
        }
      }
      if (fails(m, e)) return e;
    }
  }
  for (let i = 0; i < g.obligations.length; i++) {
    if (i % 64 === 0) checkTime(g.deadline);
    const e = g.obligations[i];
    if (stats) {
      stats.fresh_checks++;
      stats.total_checks++;
      if (maxChecks !== undefined && maxChecks !== null && stats.total_checks > maxChecks) {
        throw new SolverBudgetExceeded(maxChecks);
      }
    }
    if (fails(m, e)) {
      if (cache && !cache.includes(e)) cache.push(e);
      return e;
    }
  }
  return null;
}

function houdini(g, stats) {
  let m = g.initial;
  let rounds = 0;
  while (true) {
    rounds++;
    const e = counter(g, m, stats);
    if (!e) return { allowed: m, rounds, unsat: (m & g.mandatory) !== g.mandatory };
    if (e.kind === "progress") return { allowed: 0, rounds, unsat: true };
    const next = m & e.qm;
    assert(next !== m, "Houdini makes progress");
    m = next;
    if ((m & g.mandatory) !== g.mandatory) return { allowed: m, rounds, unsat: true };
  }
}

function solve(g, options = {}) {
  const stats = {
    candidate_checks: 0,
    fresh_checks: 0,
    cached_checks: 0,
    total_checks: 0,
    heuristic_checks: 0,
    houdini_rounds: 0,
  };
  let allowed = g.initial;
  if ((allowed & g.mandatory) !== g.mandatory) return { answer: null, size: null, stats };
  if (options.houdini) {
    const h = houdini(g, stats);
    stats.houdini_rounds = h.rounds;
    allowed = h.allowed;
    if (h.unsat) return { answer: null, size: null, stats };
  }
  const cache = options.reuse === false ? null : [...g.witnesses];
  const available = bits(allowed & ~g.mandatory);
  if (options.method === "cardinality") {
    function choose(pos, left, m) {
      if (left === 0) {
        stats.candidate_checks++;
        return counter(g, m, stats, cache) ? null : m;
      }
      for (let j = pos; j <= available.length - left; j++) {
        const r = choose(j + 1, left - 1, m | (1 << available[j]));
        if (r !== null) return r;
      }
      return null;
    }
    for (let k = 0; k <= available.length; k++) {
      const a = choose(0, k, g.mandatory);
      if (a !== null) return { answer: a, size: pop(a), stats };
    }
  } else {
    for (let limit = pop(g.mandatory); limit <= pop(allowed); limit++) {
      const seen = new Set();
      function visit(m) {
        if (seen.has(m)) return null;
        seen.add(m);
        stats.candidate_checks++;
        const e = counter(g, m, stats, cache);
        if (!e) return m;
        if (pop(m) >= limit) return null;
        let choices = bits(allowed & ~e.pm & ~m);
        if (options.order) {
          choices = choices
            .map((j) => ({ j, s: options.order(g, m, e, j, stats, cache || []) }))
            .sort((a, b) => b.s - a.s || a.j - b.j)
            .map((x) => x.j);
        }
        for (const j of choices) {
          const a = visit(m | (1 << j));
          if (a !== null) return a;
        }
        return null;
      }
      const a = visit(g.mandatory);
      if (a !== null) return { answer: a, size: pop(a), stats };
    }
  }
  return { answer: null, size: null, stats };
}

function verify(g, m) {
  if (!Number.isSafeInteger(m) || m < 0 || m > g.all || (m & g.mandatory) !== g.mandatory || (m & g.initial) !== m) {
    return false;
  }
  return counter(g, m) === null;
}

function certifySpec(spec, options = {}) {
  const task = buildCertificateTask(spec);
  try {
    const g = graph(task, { deadline: options.deadline, max_solver_checks: options.max_solver_checks });
    // Strongest existing exact symbolic solver from VT07 exact-controls-report.md: houdini_cardinality
    const res = solve(g, { method: "cardinality", houdini: true, reuse: true });
    if (res.answer === null) {
      return {
        solver: "houdini_cardinality",
        status: "UNSAT",
        mask: null,
        size: null,
        clauses: [],
        verified: true,
        stats: res.stats,
      };
    }
    const ok = verify(g, res.answer);
    assert(ok, "houdini_cardinality certificate failed direct verification");
    return {
      solver: "houdini_cardinality",
      status: "CERTIFIED",
      mask: res.answer,
      size: res.size,
      clauses: bits(res.answer).map((i) => task.clauses[i].name),
      verified: true,
      stats: res.stats,
    };
  } catch (err) {
    if (err instanceof SolverBudgetExceeded) {
      return {
        solver: "houdini_cardinality",
        status: "UNKNOWN",
        unknown_code: "SOLVER_BUDGET_EXCEEDED",
        detail: err.message,
      };
    }
    if (err instanceof Timeout) {
      return {
        solver: "houdini_cardinality",
        status: "UNKNOWN",
        unknown_code: "TIME_BUDGET_EXCEEDED",
        detail: err.message,
      };
    }
    throw err;
  }
}

function verifyCertificateMask(spec, mask, options = {}) {
  const task = buildCertificateTask(spec);
  const g = graph(task, { deadline: options.deadline });
  const ok = verify(g, mask);
  return {
    ok,
    clauses: ok ? bits(mask).map((i) => task.clauses[i].name) : [],
    size: ok ? pop(mask) : null,
  };
}

module.exports = {
  assert,
  pop,
  bits,
  Timeout,
  SolverBudgetExceeded,
  checkTime,
  text,
  typeCheckExpr,
  validateTask,
  validateWorkflowSpec,
  buildCertificateTask,
  expr,
  states,
  env,
  stateObjToVec,
  step,
  truth,
  graph,
  fails,
  counter,
  houdini,
  solve,
  verify,
  certifySpec,
  verifyCertificateMask,
};
