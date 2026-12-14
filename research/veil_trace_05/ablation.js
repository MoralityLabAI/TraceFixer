"use strict";
// Candidate scorer ablation. Features access the initial state and, for repair
// tasks in the witness arm, the public witness only. No graph or solver calls.
function ok(v,m){if(!v)throw Error(m);}
const types=["invariant","repair","rank","premise"];
const dims=32;
function treeStats(nodes){
  let size=0,cmp=0,logic=0,arith=0,depth=0;const vars=new Set();
  function walk(a,d){
    size++;depth=Math.max(depth,d);
    if(["=","<",">","<=",">="].includes(a.op))cmp++;
    if(["and","implies"].includes(a.op))logic++;
    if(["+","-","*","/","mod","neg","min","abs"].includes(a.op))arith++;
    if(a.op==="variable"&&a.v!=="K")vars.add(a.v);
    a.args.forEach(b=>walk(b,d+1));
  }
  nodes.forEach(a=>walk(a,1));return {size,cmp,logic,arith,depth,vars};
}
const frac=(a,b)=>a/Math.max(1,b),mean=xs=>frac(xs.reduce((a,b)=>a+b,0),xs.length);
function features(model,t,q,a,witness){
  const x=model.features(q,a);
  const rank=q.type==="rank";
  const chosen=rank?[t.ranks[a]]:t.clauses.filter((_,i)=>(a>>i)&1);
  const context=rank?t.terminal:q.type==="premise"?t.clauses[q.conclusion]:t.clauses[q.spec.target];
  const st=treeStats(chosen),ct=treeStats([context]),vars=[...st.vars];
  const action=q.type==="premise"?t.actions.filter(a=>a.name===q.action):t.actions;
  const work=action.filter(a=>a.name!=="stutter");
  const g=treeStats(action.map(a=>a.guard));
  const s=q.spec.initial,enabled=work.filter(a=>t.enabled(a,s));
  const succ=enabled.map(a=>t.next(a,s));
  x[16]=st.size/40;
  x[17]=st.cmp/8;
  x[18]=st.logic/8;
  x[19]=st.arith/12;
  x[20]=st.depth/10;
  x[21]=frac(vars.length,q.spec.variables.length);
  x[22]=frac(vars.filter(v=>ct.vars.has(v)).length,vars.length);
  x[23]=frac(vars.filter(v=>g.vars.has(v)).length,vars.length);
  x[24]=frac(enabled.length,work.length);
  if(rank){
    const v=t.test(chosen[0],s),scale=Math.max(1,4*q.spec.K*q.spec.K);
    x[25]=v/scale;
    x[26]=Number(v>=0&&((v===0)===t.test(t.terminal,s)));
    x[27]=mean(succ.map(y=>Number(t.test(chosen[0],y)<v)));
  }else{
    const values=y=>chosen.map(c=>Number(t.test(c,y)));
    const ini=values(s);
    x[25]=chosen.length?mean(ini):1;
    x[26]=Number(ini.every(Boolean));
    x[27]=mean(succ.map(y=>Number(q.type==="premise"?t.test(context,y):values(y).every(Boolean))));
  }
  for(let i=28;i<dims;i++)x[i]=0;
  if(witness&&q.type==="repair"){
    const w=q.counterexample,pre=chosen.map(c=>Number(t.test(c,w.before))),post=chosen.map(c=>Number(t.test(c,w.after)));
    x[28]=mean(pre);x[29]=mean(post);
    x[30]=Number(pre.every(Boolean));
    x[31]=Number(!pre.every(Boolean)||post.every(Boolean));
  }
  ok(x.every(Number.isFinite),"nonfinite feature");return x;
}
function prepare(gym,model,dsl,split,witness,labels){
  const rows=[];
  for(const f of gym.splitFamilies[split])for(let k=2;k<=7;k++){
    const c=gym.compile(gym.spec(f,k)),t=dsl.typed(c.tasks[0].input.spec);
    for(const task of c.tasks){
      const q=task.input,as=model.candidateList(q),xs=as.map(a=>features(model,t,q,a,witness));
      const row={id:q.id,type:q.type,q,as,xs};
      if(labels){ok(split==="train","holdout labels");row.valid=as.map(a=>Number(task.judge(a)));row.optimal=as.map(a=>Number(task.answers.includes(a)));}
      else row.grade=a=>gym.scoreTask(task,a);
      rows.push(row);
    }
  }
  return rows;
}
function predict(model,w,r,depth,filter=false){
  let best=-Infinity,answer=null;
  for(let i=0;i<r.as.length;i++){
    if(filter&&r.type==="repair"&&r.xs[i][31]===0)continue;
    const s=model.forward(w,r.xs[i],depth).score;
    if(s>best){best=s;answer=r.as[i];}
  }
  ok(answer!==null,"candidate filter empty");return answer;
}
function metric(rows,fn){
  const out={n:rows.length,valid:0,optimal:0,byType:{}};
  for(const r of rows){
    const z=r.grade(fn(r)),v=out.byType[r.type]||{n:0,valid:0,optimal:0};
    out.valid+=z.valid;out.optimal+=z.optimal;v.n++;v.valid+=z.valid;v.optimal+=z.optimal;out.byType[r.type]=v;
  }
  return out;
}
function run(gym,model,dsl){
  const receipt={study:"VEIL-TRACE-05",scope:"553 parameter CPU ablation, public finite diagnostic",runs:[],controls:{pairedCandidates:0,nonRepairDifferences:0,witnessFeatureRepairCandidates:0,optimalWitnessPass:0}};
  const sets={};
  for(const witness of [false,true]){
    const name=witness?"typed_witness":"typed_initial",train=prepare(gym,model,dsl,"train",witness,true);
    const evalSets=Object.fromEntries(["train","dev","test"].map(s=>[s,prepare(gym,model,dsl,s,witness,false)]));
    sets[name]=evalSets;
    ok(train.length===180&&evalSets.dev.length===66&&evalSets.test.length===84,"task counts");
    for(const seed of [17,43,101])for(const depth of [1,4]){
      const w=model.init(seed),fit=model.train(w,train,depth,12,seed);
      const scores=Object.fromEntries(Object.entries(evalSets).map(([s,rs])=>[s,metric(rs,r=>predict(model,w,r,depth))]));
      // A separate deterministic witness filter is evaluated without retraining.
      const filtered=witness?Object.fromEntries(Object.entries(evalSets).map(([s,rs])=>[s,metric(rs,r=>predict(model,w,r,depth,true))])):null;
      receipt.runs.push({name,seed,depth,...fit,scores,filtered});
    }
  }
  for(const split of ["train","dev","test"]){
    const a=sets.typed_initial[split],b=sets.typed_witness[split];
    for(let i=0;i<a.length;i++){
      const u=a[i],v=b[i];ok(u.id===v.id&&JSON.stringify(u.as)===JSON.stringify(v.as),"candidate pairing");
      for(let j=0;j<u.as.length;j++){
        const x=u.xs[j],y=v.xs[j];receipt.controls.pairedCandidates++;
        ok(x.slice(0,28).every((z,k)=>z===y[k]),"nonwitness ablation drift");
        if(u.type==="repair"){
          receipt.controls.witnessFeatureRepairCandidates++;
          if(v.grade(v.as[j]).optimal){ok(y[31]===1,"optimal excluded");receipt.controls.optimalWitnessPass++;}
        }else if(!x.every((z,k)=>z===y[k]))receipt.controls.nonRepairDifferences++;
      }
    }
  }
  ok(receipt.controls.nonRepairDifferences===0,"nonrepair drift");return receipt;
}
if(typeof module!=="undefined")module.exports={features,run};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(run(require("../veil_trace_03/gym.js"),require("../veil_trace_04/pilot.js"),require("./dsl.js")),null,2));
