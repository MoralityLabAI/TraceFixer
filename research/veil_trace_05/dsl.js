"use strict";
// Typed, closed arithmetic DSL for the frozen synthetic mathematical gym.
// No eval, dynamic source compilation, external calls or mutable authority.
function ok(v,m){if(!v)throw Error(m);}
const MAX_SOURCE_LEN=16384;
const MAX_DEPTH=128;
const RESERVED_WORDS=new Set(["true","and","implies","mod","min","abs"]);
const IDENT_RE=/^[A-Za-z][A-Za-z0-9_]*$/;
function parse(source,names){
  ok(typeof source==="string"&&source.length<=MAX_SOURCE_LEN,"invalid expression source");
  ok(Array.isArray(names),"variable list");
  const nameSet=new Set(names);
  const ts=[];
  const wsRe=/\s+/y,tokRe=/[0-9]+|[A-Za-z][A-Za-z0-9_]*|<=|>=|[=<>+*/(),-]/y;
  let i=0;
  while(i<source.length){
    wsRe.lastIndex=i;const ws=wsRe.exec(source);
    if(ws){i=wsRe.lastIndex;continue;}
    tokRe.lastIndex=i;const m=tokRe.exec(source);
    ok(m,"unrecognized token in "+source);ts.push(m[0]);i=tokRe.lastIndex;
  }
  let j=0,recDepth=0;
  const peek=()=>ts[j],take=()=>ts[j++],accept=t=>peek()===t?(j++,true):false;
  const need=t=>ok(accept(t),"expected "+t+" in "+source);
  const enter=fn=>{ok(++recDepth<=MAX_DEPTH,"expression depth exceeded");try{return fn();}finally{recDepth--;}};
  const node=(op,type,args=[],v)=>{
    const depth=args.reduce((d,x)=>Math.max(d,x._depth||1),0)+1;
    ok(depth<=MAX_DEPTH,"AST depth exceeded");
    return {op,type,args,v,_depth:depth};
  };
  const arith=(op,a,b)=>{ok(a.type==="int"&&b.type==="int","numeric operands");return node(op,"int",[a,b]);};
  const bool=(op,a,b)=>{ok(a.type==="bool"&&b.type==="bool","boolean operands");return node(op,"bool",[a,b]);};
  function atom(){
    return enter(()=>{
      const t=take();ok(t!==undefined,"missing atom");
      if(t==="("){const a=imp();need(")");return a;}
      if(t==="-"){const a=atom();ok(a.type==="int","unary minus");return node("neg","int",[a]);}
      if(/^[0-9]+$/.test(t)){const n=Number(t);ok(Number.isSafeInteger(n),"integer literal");return node("literal","int",[],n);}
      if(t==="true")return node("true","bool");
      if(t==="min"||t==="abs"){
        need("(");const a=imp(),args=[a];
        if(t==="min"){need(",");args.push(imp());}
        need(")");ok(args.every(a=>a.type==="int"),"numeric function");return node(t,"int",args);
      }
      ok(nameSet.has(t),"unknown variable: "+t);return node("variable","int",[],t);
    });
  }
  function mul(){let a=atom();while(["*","/","mod"].includes(peek()))a=arith(take(),a,atom());return a;}
  function add(){let a=mul();while(["+","-"].includes(peek()))a=arith(take(),a,mul());return a;}
  function cmp(){
    let a=add(),out=null;
    while(["=","<",">","<=",">="].includes(peek())){
      const op=take(),b=add();
      ok(a.type==="int"&&b.type==="int","comparison operands");
      const c=node(op,"bool",[a,b]);out=out?bool("and",out,c):c;a=b;
    }
    return out||a;
  }
  function and(){let a=cmp();while(accept("and"))a=bool("and",a,cmp());return a;}
  function imp(){return enter(()=>{const a=and();return accept("implies")?bool("implies",a,imp()):a;});}
  const a=imp();ok(j===ts.length,"trailing tokens in "+source);return a;
}
function value(a,env,depth=0){
  ok(depth<=MAX_DEPTH,"AST depth exceeded");
  ok(a&&typeof a==="object"&&typeof a.op==="string","invalid AST node");
  if(a.op==="literal"){ok(Number.isSafeInteger(a.v),"noninteger literal");return a.v;}
  if(a.op==="variable"){
    ok(env&&typeof env==="object"&&Object.hasOwn(env,a.v),"missing variable");
    const v=env[a.v];ok(Number.isSafeInteger(v),"noninteger variable");return v;
  }
  if(a.op==="true")return true;
  ok(Array.isArray(a.args),"invalid AST arguments");
  const xs=a.args.map(v=>value(v,env,depth+1)),[x,y]=xs;
  const needInts=n=>{ok(xs.length===n&&xs.every(Number.isSafeInteger),"numeric operands");};
  const needBools=n=>{ok(xs.length===n&&xs.every(v=>typeof v==="boolean"),"boolean operands");};
  let z;
  switch(a.op){
    case "+":needInts(2);z=x+y;break;case "-":needInts(2);z=x-y;break;case "*":needInts(2);z=x*y;break;
    case "/":needInts(2);ok(y!==0&&x%y===0,"nonintegral division");z=x/y;break;
    case "mod":needInts(2);ok(y>0,"mod divisor");z=((x%y)+y)%y;break;
    case "neg":needInts(1);z=-x;break;case "abs":needInts(1);z=Math.abs(x);break;case "min":needInts(2);z=Math.min(x,y);break;
    case "=":needInts(2);return x===y;case "<":needInts(2);return x<y;case ">":needInts(2);return x>y;
    case "<=":needInts(2);return x<=y;case ">=":needInts(2);return x>=y;
    case "and":needBools(2);return x&&y;case "implies":needBools(2);return !x||y;
    default:throw Error("unknown AST node");
  }
  ok(Number.isSafeInteger(z),"noninteger result");return z;
}
function typed(spec){
  ok(spec&&typeof spec==="object"&&Array.isArray(spec.variables)&&Number.isSafeInteger(spec.K),"invalid spec");
  for(const v of spec.variables)ok(typeof v==="string"&&IDENT_RE.test(v)&&!RESERVED_WORDS.has(v),"invalid variable name");
  const names=[...spec.variables,"K"];
  ok(new Set(names).size===names.length,"duplicate variables");
  const get=(s,t)=>{const a=parse(s,names);ok(a.type===t,"expected "+t);return a;};
  const env=s=>{
    ok(Array.isArray(s)&&s.length===spec.variables.length,"state arity");
    const out=Object.create(null);
    for(let i=0;i<spec.variables.length;i++){ok(Number.isSafeInteger(s[i]),"noninteger state value");out[spec.variables[i]]=s[i];}
    out.K=spec.K;
    return out;
  };
  const clauses=spec.clauses.map(s=>get(s,"bool")),ranks=spec.ranks.map(s=>get(s,"int")),terminal=get(spec.terminal,"bool");
  const actions=spec.actions.map(a=>{
    let update=null;
    if(a.update!=="identity"){
      ok(typeof a.update==="string"&&a.update.startsWith("(")&&a.update.endsWith(")"),"tuple update");
      const args=[];let start=1,depth=0;
      for(let i=1;i<a.update.length-1;i++){
        const c=a.update[i];
        if(c==="(")depth++;
        else if(c===")"){depth--;ok(depth>=0,"unbalanced tuple update");}
        else if(c===","&&depth===0){args.push(a.update.slice(start,i));start=i+1;}
      }
      ok(depth===0,"unbalanced tuple update");
      args.push(a.update.slice(start,-1));ok(args.length===spec.variables.length,"update arity");
      update=args.map(s=>get(s,"int"));
    }
    return {name:a.name,guard:get(a.guard,"bool"),update};
  });
  return {spec,clauses,ranks,terminal,actions,
    test:(a,s)=>value(a,env(s)),enabled:(a,s)=>value(a.guard,env(s)),
    next:(a,s)=>a.update?a.update.map(x=>value(x,env(s))):s.slice()};
}
function* grid(ds){if(!ds.length){yield [];return;}for(const x of ds[0])for(const y of grid(ds.slice(1)))yield [x,...y];}
const pop=m=>m.toString(2).split("1").length-1;
const key=JSON.stringify;
function choices(q){
  if(q.type==="rank")return Array.from({length:q.spec.ranks.length},(_,i)=>i);
  const all=Array.from({length:1<<q.spec.clauses.length},(_,i)=>i);
  return all.filter(m=>q.type==="premise"?(m&q.invariantMask)===m:(m&(1<<q.spec.target))!==0);
}
function graph(t){
  const states=[...grid(t.spec.domains)],ids=new Map(states.map((s,i)=>[key(s),i]));
  const masks=states.map(s=>t.clauses.reduce((m,c,i)=>m|(t.test(c,s)?1<<i:0),0));
  const edges=[],adj=states.map(()=>[]);
  for(let i=0;i<states.length;i++)for(const a of t.actions)if(t.enabled(a,states[i])){
    const to=ids.get(key(t.next(a,states[i])));ok(to!==undefined,"domain escape");
    const e={from:i,to,action:a.name};edges.push(e);adj[i].push(e);
  }
  const start=ids.get(key(t.spec.initial));ok(start!==undefined,"initial state outside domain");
  const reachable=new Set([start]),queue=[start];
  for(let i=0;i<queue.length;i++)for(const e of adj[queue[i]])if(!reachable.has(e.to)){reachable.add(e.to);queue.push(e.to);}
  return {t,states,ids,masks,edges,adj,start,queue};
}
function checker(g,q){
  const {t,states,masks,adj,queue,start}=g;
  ok(t.clauses.length>=1&&t.clauses.length<=30,"clause count bound");
  const maskLimit=1<<t.clauses.length;
  const validMask=m=>Number.isInteger(m)&&m>=0&&m<maskLimit;
  const edges=q.type==="premise"?g.edges.filter(e=>e.action===q.action):g.edges;
  const initial=m=>q.type==="premise"||(masks[start]&m)===m;
  const bad=(m,e)=>(masks[e.from]&m)===m&&(masks[e.to]&(q.type==="premise"?1<<q.conclusion:m))!==(q.type==="premise"?1<<q.conclusion:m);
  const rank=i=>{
    if(!Number.isInteger(i)||i<0||i>=t.ranks.length)return false;
    const a=t.ranks[i];
    const vs=states.map(s=>t.test(a,s));
    return queue.every(j=>vs[j]>=0&&(vs[j]===0)===t.test(t.terminal,states[j])&&
      (t.test(t.terminal,states[j])||adj[j].some(e=>e.action!=="stutter"))&&
      adj[j].every(e=>e.action==="stutter"?vs[e.to]<=vs[j]:vs[e.to]<vs[j]));
  };
  const valid=m=>{
    if(q.type==="rank")return rank(m);
    if(!validMask(m))return false;
    if(q.type==="invariant"){
      const targetBit=1<<q.spec.target;
      return (m&targetBit)!==0&&initial(m)&&!edges.some(e=>bad(m,e));
    }
    if(q.type==="repair"){
      const targetBit=1<<q.spec.target;
      const req=Number.isInteger(q.weakMask)?(targetBit|q.weakMask):targetBit;
      return (m&req)===req&&initial(m)&&!edges.some(e=>bad(m,e));
    }
    if(q.type==="premise"){
      return validMask(q.invariantMask)&&(m&q.invariantMask)===m&&!edges.some(e=>bad(m,e));
    }
    return false;
  };
  return {edges,initial,bad,rank,valid};
}
function witnessEdge(g,q){
  if(q.type!=="repair")return null;
  const w=q.counterexample,from=g.ids.get(key(w.before)),to=g.ids.get(key(w.after));
  const e=g.edges.find(e=>e.from===from&&e.to===to&&e.action===w.action);
  ok(e&&checker(g,q).bad(q.weakMask,e),"invalid supplied witness");return e;
}
function solve(g,q,reuse,seed){
  const c=checker(g,q),as=choices(q).sort((a,b)=>q.type==="rank"?a-b:pop(a)-pop(b)||a-b);
  const known=[];if(seed&&q.type==="repair")known.push(witnessEdge(g,q));
  const stats={candidates:0,initialRejected:0,cachedRejected:0,cachedChecks:0,edgeChecks:0,discovered:0};
  for(const m of as){
    stats.candidates++;
    if(q.type==="rank"){if(c.rank(m))return {answer:m,stats};continue;}
    if(!c.initial(m)){stats.initialRejected++;continue;}
    let fail=false;
    for(const e of known){stats.cachedChecks++;if(c.bad(m,e)){fail=true;break;}}
    if(fail){stats.cachedRejected++;continue;}
    for(const e of c.edges){stats.edgeChecks++;if(c.bad(m,e)){fail=true;if(reuse){known.push(e);stats.discovered++;}break;}}
    if(!fail)return {answer:m,stats};
  }
  throw Error("no certificate");
}
function audit(gym){
  const out={study:"VEIL-TRACE-05",instances:0,typedStates:0,guardChecks:0,updateChecks:0,clauseChecks:0,rankChecks:0,terminalChecks:0,
    candidateChecks:0,optimalSetChecks:0,repairWitnesses:0,witnessRejectedCandidates:0,witnessRepairCandidates:0,split:{},parserControls:0};
  for(const [split,fs] of Object.entries(gym.splitFamilies)){
    const ss={n:0,valid:0,optimal:0,byType:{},solvers:{plain:{},reuse:{},seeded:{}}};out.split[split]=ss;
    for(const f of fs)for(let k=2;k<=7;k++){
      const s=gym.spec(f,k),ref=gym.compile(s),t=typed(ref.tasks[0].input.spec),g=graph(t);out.instances++;
      for(const x of g.states){
        out.typedStates++;
        for(let i=0;i<t.clauses.length;i++){ok(t.test(t.clauses[i],x)===s.clauses[i].fn(x),"clause parity");out.clauseChecks++;}
        for(let i=0;i<t.ranks.length;i++){ok(t.test(t.ranks[i],x)===s.ranks[i].fn(x),"rank parity");out.rankChecks++;}
        ok(t.test(t.terminal,x)===s.terminal(x),"terminal parity");out.terminalChecks++;
        for(let i=0;i<t.actions.length;i++){
          const a=t.actions[i],b=s.actions[i],en=t.enabled(a,x);
          ok(a.name===b.name&&en===b.enabled(x),"guard parity");out.guardChecks++;
          if(en){ok(key(t.next(a,x))===key(b.next(x)),"update parity");out.updateChecks++;}
        }
      }
      for(const task of ref.tasks){
        const q=task.input,c=checker(g,q),as=choices(q),good=[];
        for(const m of as){const v=c.valid(m);ok(v===Boolean(task.judge(m)),"candidate disagreement");out.candidateChecks++;if(v)good.push(m);}
        const best=q.type==="rank"?good:good.filter(m=>pop(m)===Math.min(...good.map(pop)));
        ok(key(best)===key(task.answers),"optimal answer disagreement");out.optimalSetChecks++;
        if(q.type==="repair"){
          const e=witnessEdge(g,q);out.repairWitnesses++;
          for(const m of as){out.witnessRepairCandidates++;if(c.bad(m,e)){out.witnessRejectedCandidates++;ok(!task.judge(m),"witness excluded valid answer");}}
        }
        const bt=ss.byType[q.type]||{n:0,valid:0,optimal:0};
        ss.n++;bt.n++;
        for(const [name,reuse,seed] of [["plain",false,false],["reuse",true,false],["seeded",true,true]]){
          const a=solve(g,q,reuse,seed),z=gym.scoreTask(task,a.answer);ok(z.valid&&z.optimal,"solver failure");
          const dst=ss.solvers[name];for(const [k,v] of Object.entries(a.stats))dst[k]=(dst[k]||0)+v;
          if(name==="seeded"){ss.valid+=z.valid;ss.optimal+=z.optimal;bt.valid+=z.valid;bt.optimal+=z.optimal;}
        }
        ss.byType[q.type]=bt;
      }
    }
  }
  for(const bad of ["x @ 2","x+","unknown","x and y","abs(x,y)","(x+1","true+2","x===y","x;2"]){
    let rejected=false;try{parse(bad,["x","y","K"]);}catch{rejected=true;}ok(rejected,"invalid syntax accepted "+bad);out.parserControls++;
  }
  return out;
}
if(typeof module!=="undefined")module.exports={parse,value,typed,choices,graph,checker,solve,audit};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(audit(require("../veil_trace_03/gym.js")),null,2));
