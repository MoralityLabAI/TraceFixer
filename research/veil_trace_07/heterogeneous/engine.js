"use strict";
// A closed finite integer DSL. No eval, generated functions, network or effects.
const assert=(v,m)=>{if(!v)throw Error(m);};
const MAX_AST_DEPTH=64;
const MAX_AST_NODES=4096;
const pop=m=>{let n=0;for(;m;m&=m-1)n++;return n;};
const bits=m=>{const a=[];for(let j=0;m;j++,m>>>=1)if(m&1)a.push(j);return a;};
function validate(task){
  assert(task&&typeof task==="object"&&!Array.isArray(task),"task object");
  assert(Array.isArray(task.variables)&&task.variables.length>0,"variables");
  const names=new Set();let stateCount=1;
  for(const v of task.variables){assert(v&&typeof v==="object"&&typeof v.name==="string"&&/^[A-Za-z][A-Za-z0-9_]*$/.test(v.name)&&!names.has(v.name),"distinct variable names");names.add(v.name);assert(Array.isArray(v.values)&&v.values.length>0&&v.values.every(Number.isSafeInteger)&&new Set(v.values).size===v.values.length,"integer domain");stateCount*=v.values.length;assert(Number.isSafeInteger(stateCount)&&stateCount<=1000000,"finite state bound");}
  const typed=s=>Array.isArray(s)&&s.length===task.variables.length&&s.every((x,i)=>Number.isSafeInteger(x)&&task.variables[i].values.includes(x));
  assert(Array.isArray(task.initial)&&task.initial.length>0&&task.initial.every(typed),"initial states");
  assert(Array.isArray(task.clauses)&&task.clauses.length>=1&&task.clauses.length<=20,"clause count");
  assert(Array.isArray(task.mandatory)&&task.mandatory.length>0&&task.mandatory.every(i=>Number.isInteger(i)&&i>=0&&i<task.clauses.length)&&new Set(task.mandatory).size===task.mandatory.length,"mandatory indices");
  const type=(e,depth=0,budget={nodes:0})=>{
    assert(depth<=MAX_AST_DEPTH,"expression depth exceeded");
    assert(++budget.nodes<=MAX_AST_NODES,"expression node budget exceeded");
    if(typeof e==="number"){assert(Number.isSafeInteger(e),"literal integer");return "int";}
    if(typeof e==="boolean")return "bool";
    if(typeof e==="string"){assert(names.has(e),"expression variable");return "int";}
    assert(Array.isArray(e)&&e.length>=2&&typeof e[0]==="string","expression AST");
    const [op,...a]=e,ts=a.map(x=>type(x,depth+1,budget)),arity=a.length;
    if(["+","*","min","max"].includes(op)){assert(arity>=2&&ts.every(t=>t==="int"),"integer expression arity/type");return "int";}
    if(op==="-"||op==="abs"||op==="mod"){assert((op==="-"?(arity===1||arity===2):op==="abs"?arity===1:arity===2)&&ts.every(t=>t==="int"),"integer expression arity/type");return "int";}
    if(["eq","ne","lt","le","gt","ge"].includes(op)){assert(arity===2&&ts.every(t=>t==="int"),"comparison arity/type");return "bool";}
    assert(["and","or","not","implies"].includes(op)&&ts.every(t=>t==="bool"),"boolean operator/type");assert(op==="not"?arity===1:op==="implies"?arity===2:arity>=1,"boolean arity");return "bool";
  };
  for(const c of task.clauses){assert(c&&typeof c==="object"&&type(c.expr)==="bool","clause type");assert(typeof c.text==="string"&&c.text===text(c.expr),"clause text/AST agreement");}
  assert(Array.isArray(task.actions)&&task.actions.length>0,"actions");
  for(const a of task.actions){assert(a&&typeof a==="object"&&typeof a.stutter==="boolean"&&type(a.guard)==="bool"&&a.updates&&typeof a.updates==="object"&&!Array.isArray(a.updates),"action");for(const [n,e] of Object.entries(a.updates))assert(names.has(n)&&type(e)==="int","update target/type");}
  assert(task.kind==="invariant"||task.kind==="progress","task kind");
  if(task.kind==="progress")assert(task.progress&&typeof task.progress==="object"&&!Array.isArray(task.progress)&&Array.isArray(task.progress.rank)&&task.progress.rank.length>0&&task.progress.rank.every(e=>type(e)==="int")&&type(task.progress.terminal)==="bool","progress schema");
  assert(Array.isArray(task.supplied_witnesses),"witness list");
  for(const w of task.supplied_witnesses)assert(w&&typeof w==="object"&&!Array.isArray(w)&&(w.kind==="closure"||w.kind==="progress")&&typed(w.pre)&&typed(w.post)&&(w.action===null||Number.isInteger(w.action)&&w.action>=0&&w.action<task.actions.length),"witness schema");
}
function expr(e,env,depth=0){
  assert(depth<=MAX_AST_DEPTH,"expression depth exceeded");
  if(typeof e==="number"){assert(Number.isSafeInteger(e),"integer literal");return e;}
  if(typeof e==="boolean")return e;
  if(typeof e==="string"){
    assert(env&&typeof env==="object"&&Object.hasOwn(env,e),"unknown variable");
    const v=env[e];assert(Number.isSafeInteger(v),"noninteger variable");return v;
  }
  assert(Array.isArray(e)&&e.length>=2&&typeof e[0]==="string","expression");
  const [op,...args]=e, a=args.map(x=>expr(x,env,depth+1));
  const ints=()=>assert(a.every(Number.isSafeInteger),"integer operands");
  const bools=()=>assert(a.every(x=>typeof x==="boolean"),"boolean operands");
  let r;
  switch(op){
    case "+":{
      ints();assert(a.length>=2,"+ arity");
      let acc=a[0];
      for(let i=1;i<a.length;i++){acc+=a[i];assert(Number.isSafeInteger(acc),"unsafe integer");}
      r=acc;break;
    }
    case "*":{
      ints();assert(a.length>=2,"* arity");
      let acc=a[0];
      for(let i=1;i<a.length;i++){acc*=a[i];assert(Number.isSafeInteger(acc),"unsafe integer");}
      r=acc;break;
    }
    case "-":ints();assert(a.length===1||a.length===2,"- arity");r=a.length===1?-a[0]:a[0]-a[1];break;
    case "mod":ints();assert(a.length===2&&a[1]>0,"mod arity/domain");r=((a[0]%a[1])+a[1])%a[1];break;
    case "min":{
      ints();assert(a.length>=2,"min/max arity");
      let acc=a[0];for(let i=1;i<a.length;i++)if(a[i]<acc)acc=a[i];
      r=acc;break;
    }
    case "max":{
      ints();assert(a.length>=2,"min/max arity");
      let acc=a[0];for(let i=1;i<a.length;i++)if(a[i]>acc)acc=a[i];
      r=acc;break;
    }
    case "abs":ints();assert(a.length===1,"abs arity");r=Math.abs(a[0]);break;
    case "eq":case "ne":case "lt":case "le":case "gt":case "ge":
      ints();assert(a.length===2,"comparison arity");return ({eq:a[0]===a[1],ne:a[0]!==a[1],lt:a[0]<a[1],le:a[0]<=a[1],gt:a[0]>a[1],ge:a[0]>=a[1]})[op];
    case "and":bools();assert(a.length>=1,"and arity");return a.every(Boolean);
    case "or":bools();assert(a.length>=1,"or arity");return a.some(Boolean);
    case "not":bools();assert(a.length===1,"not arity");return !a[0];
    case "implies":bools();assert(a.length===2,"implies arity");return !a[0]||a[1];
    default:throw Error("unknown operator "+op);
  }
  assert(Number.isSafeInteger(r),"unsafe integer");return r;
}
function text(e,depth=0){
  assert(depth<=MAX_AST_DEPTH,"expression depth exceeded");
  return Array.isArray(e)?"("+e.map(x=>text(x,depth+1)).join(" ")+")":String(e);
}
function states(task){let a=[[]];for(const v of task.variables)a=a.flatMap(s=>v.values.map(x=>[...s,x]));return a;}
function env(task,s){
  assert(Array.isArray(s)&&s.length===task.variables.length,"state arity");
  const out=Object.create(null);
  for(let i=0;i<task.variables.length;i++){assert(Number.isSafeInteger(s[i]),"noninteger state value");out[task.variables[i].name]=s[i];}
  return out;
}
function step(task,s,ai){
  const a=task.actions[ai],e=env(task,s);
  assert(typeof expr(a.guard,e)==="boolean","boolean guard");
  if(!expr(a.guard,e))return null;
  const p=task.variables.map((v,i)=>Object.hasOwn(a.updates,v.name)?expr(a.updates[v.name],e):s[i]);
  assert(p.every((x,i)=>task.variables[i].values.includes(x)),"enabled transition outside domain");
  return p;
}
function truth(task,s){const e=env(task,s);let m=0;for(let j=0;j<task.clauses.length;j++){const b=expr(task.clauses[j].expr,e);assert(typeof b==="boolean","boolean clause");if(b)m|=1<<j;}return m;}
const lexLess=(a,b)=>{for(let j=0;j<a.length;j++){if(a[j]<b[j])return true;if(a[j]>b[j])return false;}return false;};
class Timeout extends Error{constructor(){super("task deadline exceeded");this.name="Timeout";}}
function checkTime(deadline){if(deadline!==undefined&&performance.now()>deadline)throw new Timeout();}
function graph(task,options={}){
  checkTime(options.deadline);validate(task);
  const ss=states(task),n=task.clauses.length,all=(1<<n)-1;
  assert(n>=1&&n<=20,"bounded vocabulary");
  const idx=new Map(ss.map((s,i)=>[JSON.stringify(s),i])),masks=ss.map((s,i)=>{if(i%16===0)checkTime(options.deadline);return truth(task,s);});
  let initial=all;for(const s of task.initial){assert(idx.has(JSON.stringify(s)),"initial state domain");initial&=masks[idx.get(JSON.stringify(s))];}
  const closure=[],progress=[],edges=[],work={states:ss.length,clause_evaluations:ss.length*n,guard_evaluations:0,transitions:0,progress_checks:0};
  const seen=new Set();
  for(let si=0;si<ss.length;si++){
    if(si%16===0)checkTime(options.deadline);
    const s=ss[si],se=env(task,s),enabled=[];
    for(let ai=0;ai<task.actions.length;ai++){
      work.guard_evaluations++;
      const p=step(task,s,ai);if(p===null)continue;
      work.transitions++;enabled.push(ai);
      const pi=idx.get(JSON.stringify(p));assert(pi!==undefined,"successor domain");
      edges.push([si,pi,ai]);
      if(masks[si]&~masks[pi]){
        const key=masks[si]+":"+masks[pi];
        if(!seen.has(key)){closure.push({kind:"closure",pre:s,post:p,action:ai,pm:masks[si],qm:masks[pi]});seen.add(key);}
      }
    }
    if(task.kind==="progress"){
      const r=task.progress.rank.map(x=>expr(x,se)),term=expr(task.progress.terminal,se),non=enabled.filter(ai=>!task.actions[ai].stutter);
      assert(typeof term==="boolean"&&r.every(Number.isSafeInteger),"progress expression types");
      const stateBad=r.some(x=>x<0)||(term!==r.every(x=>x===0))||(term?non.length>0:non.length===0);
      work.progress_checks++;
      if(stateBad)progress.push({kind:"progress",reason:"state",pre:s,post:s,action:null,pm:masks[si],qm:masks[si]});
      for(const ai of enabled){
        const p=step(task,s,ai),rp=task.progress.rank.map(x=>expr(x,env(task,p)));work.progress_checks++;
        const bad=task.actions[ai].stutter?r.some((x,j)=>x!==rp[j]):!term&&!lexLess(rp,r);
        if(bad)progress.push({kind:"progress",reason:"transition",pre:s,post:p,action:ai,pm:masks[si],qm:truth(task,p)});
      }
    }
  }
  const mandatory=task.mandatory.reduce((m,j)=>m|(1<<j),0);
  const witnesses=task.supplied_witnesses.map(w=>{
    if(w.kind==="closure"){
      assert(w.action!==null,"closure action");
      assert(JSON.stringify(step(task,w.pre,w.action))===JSON.stringify(w.post),"witness transition");
    }else assert(progress.some(e=>e.action===w.action&&JSON.stringify(e.pre)===JSON.stringify(w.pre)&&JSON.stringify(e.post)===JSON.stringify(w.post)),"progress witness");
    const result={...w,pm:truth(task,w.pre),qm:truth(task,w.post)};assert(fails(mandatory,result),"supplied weak counterexample");return result;
  });
  return {task,n,all,initial,mandatory,ss,masks,edges,closure,progress,obligations:progress.concat(closure),witnesses,work,deadline:options.deadline};
}
const fails=(m,e)=>(m&e.pm)===m&&(e.kind==="progress"||(m&e.qm)!==m);
function counter(g,m,stats=null,cache=null){
  checkTime(g.deadline);
  if(cache)for(const e of cache){if(stats)stats.cached_checks++;if(fails(m,e))return e;}
  for(let i=0;i<g.obligations.length;i++){if(i%64===0)checkTime(g.deadline);const e=g.obligations[i];if(stats)stats.fresh_checks++;if(fails(m,e)){if(cache&&!cache.includes(e))cache.push(e);return e;}}
  return null;
}
function houdini(g,stats){
  let m=g.initial,rounds=0;
  while(true){
    rounds++;const e=counter(g,m,stats);
    if(!e)return {allowed:m,rounds,unsat:(m&g.mandatory)!==g.mandatory};
    if(e.kind==="progress")return {allowed:0,rounds,unsat:true};
    const next=m&e.qm;assert(next!==m,"Houdini makes progress");m=next;
    if((m&g.mandatory)!==g.mandatory)return {allowed:m,rounds,unsat:true};
  }
}
function solve(g,options={}){
  const stats={candidate_checks:0,fresh_checks:0,cached_checks:0,feature_evaluations:0,recurrent_updates:0,heuristic_checks:0,houdini_rounds:0};
  let allowed=g.initial;
  if((allowed&g.mandatory)!==g.mandatory)return {answer:null,size:null,stats};
  if(options.houdini){const h=houdini(g,stats);stats.houdini_rounds=h.rounds;allowed=h.allowed;if(h.unsat)return {answer:null,size:null,stats};}
  const cache=options.reuse===false?null:[...g.witnesses],available=bits(allowed&~g.mandatory);
  if(options.method==="cardinality"){
    function choose(pos,left,m){
      if(left===0){stats.candidate_checks++;return counter(g,m,stats,cache)?null:m;}
      for(let j=pos;j<=available.length-left;j++){const r=choose(j+1,left-1,m|(1<<available[j]));if(r!==null)return r;}return null;
    }
    for(let k=0;k<=available.length;k++){const a=choose(0,k,g.mandatory);if(a!==null)return {answer:a,size:pop(a),stats};}
  }else{
    for(let limit=pop(g.mandatory);limit<=pop(allowed);limit++){
      const seen=new Set();
      function visit(m){
        if(seen.has(m))return null;seen.add(m);stats.candidate_checks++;
        const e=counter(g,m,stats,cache);if(!e)return m;if(pop(m)>=limit)return null;
        let choices=bits(allowed&~e.pm&~m);
        if(options.order){
          choices=choices.map(j=>({j,s:options.order(g,m,e,j,stats,cache||[])})).sort((a,b)=>b.s-a.s||a.j-b.j).map(x=>x.j);
        }
        for(const j of choices){const a=visit(m|(1<<j));if(a!==null)return a;}
        return null;
      }
      const a=visit(g.mandatory);if(a!==null)return {answer:a,size:pop(a),stats};
    }
  }
  return {answer:null,size:null,stats};
}
function verify(g,m){
  if(!Number.isSafeInteger(m)||m<0||m>g.all||(m&g.mandatory)!==g.mandatory||(m&g.initial)!==m)return false;
  return counter(g,m)===null;
}
function vars(e,out=new Set(),depth=0){assert(depth<=MAX_AST_DEPTH,"expression depth exceeded");if(typeof e==="string")out.add(e);else if(Array.isArray(e))for(const x of e.slice(1))vars(x,out,depth+1);return out;}
function ops(e,out=Object.create(null),depth=0){assert(depth<=MAX_AST_DEPTH,"expression depth exceeded");if(Array.isArray(e)&&e.length>0&&typeof e[0]==="string"){out[e[0]]=(Object.hasOwn(out,e[0])?out[e[0]]:0)+1;for(const x of e.slice(1))ops(x,out,depth+1);}return out;}
function features(g,m,w,j){
  const x=new Float64Array(32),t=g.task,c=t.clauses[j].expr,v=vars(c),o=ops(c),must=bits(g.mandatory).flatMap(k=>[...vars(t.clauses[k].expr)]),mv=new Set(must),sv=new Set(bits(m).flatMap(k=>[...vars(t.clauses[k].expr)]));
  x[0]=1;x[1]=g.n/14;x[2]=t.variables.length/6;x[3]=t.actions.length/8;x[4]=pop(m)/g.n;x[5]=Number(t.kind==="progress");
  x[6]=v.size/Math.max(1,t.variables.length);x[7]=[...v].filter(a=>mv.has(a)).length/Math.max(1,v.size);x[8]=[...v].filter(a=>sv.has(a)).length/Math.max(1,v.size);
  x[9]=(o.eq||0)/4;x[10]=((o.lt||0)+(o.le||0)+(o.gt||0)+(o.ge||0))/4;x[11]=((o.and||0)+(o.or||0)+(o.implies||0))/4;
  x[12]=(o.mod||0)/2;x[13]=(o["*"]||0)/2;x[14]=((o["+"]||0)+(o["-"]||0))/4;x[15]=Object.values(o).reduce((a,b)=>a+b,0)/16;
  x[16]=t.actions.filter(a=>Object.keys(a.updates).some(z=>v.has(z))).length/t.actions.length;
  x[17]=t.actions.filter(a=>[...vars(a.guard)].some(z=>v.has(z))).length/t.actions.length;
  x[18]=t.variables.filter(a=>v.has(a.name)).reduce((s,a)=>s+a.values.length,0)/32;
  x[19]=w.action===null?1:Number(t.actions[w.action].stutter);
  x[20]=Number((w.qm&(1<<j))!==0);x[21]=Number(w.kind==="progress");x[22]=pop(w.pm)/g.n;x[23]=pop(w.pm&~w.qm)/g.n;
  const ids=t.variables.map((a,i)=>v.has(a.name)?i:-1).filter(i=>i>=0);
  x[24]=ids.reduce((s,i)=>s+w.pre[i]/Math.max(1,...t.variables[i].values.map(Math.abs)),0)/Math.max(1,ids.length);
  x[25]=ids.reduce((s,i)=>s+w.post[i]/Math.max(1,...t.variables[i].values.map(Math.abs)),0)/Math.max(1,ids.length);
  x[26]=ids.filter(i=>w.pre[i]!==w.post[i]).length/Math.max(1,ids.length);
  x[27]=w.action===null?0:Object.keys(t.actions[w.action].updates).filter(z=>v.has(z)).length/Math.max(1,v.size);
  x[28]=Number(t.initial.every(s=>expr(c,env(t,s))));x[29]=pop(m&w.qm)/Math.max(1,pop(m));
  x[30]=w.action===null?0:[...vars(t.actions[w.action].guard)].filter(z=>v.has(z)).length/Math.max(1,v.size);
  x[31]=Number((o.or||0)+(o.implies||0)>0);return x;
}
function featureOrder(g,m,e,j,stats,cache){
  // Witness coverage is an exact syntactic count, with no target-family label.
  let hits=0;for(const w of cache){stats.heuristic_checks++;hits+=Number(!(w.pm&(1<<j)));}
  return hits;
}
function teacherRows(g,answer){
  if(answer===null)return [];
  const rows=[],cache=[...g.witnesses];let m=g.mandatory;
  while(true){const w=counter(g,m,null,cache);if(!w)break;
    const choices=bits(g.initial&~w.pm&~m),labels=choices.map(j=>Number((answer&(1<<j))!==0));
    assert(labels.some(Boolean),"branching completeness in teacher");
    rows.push({xs:choices.map(j=>features(g,m,w,j)),valid:labels,optimal:labels});m|=1<<choices[labels.indexOf(1)];
  }
  return rows;
}
module.exports={assert,pop,bits,validate,expr,text,states,env,step,truth,graph,fails,counter,houdini,solve,verify,vars,ops,features,featureOrder,teacherRows,Timeout,checkTime};
