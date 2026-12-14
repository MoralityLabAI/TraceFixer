"use strict";
// Offline numerical experiment on frozen synthetic math tasks.
// No language-model-generated code is executed. Candidate predictions are integers.
const D=32,H=12,P=H*D+H*H+H+H+1;
const U=H*D,B=U+H*H,O=B+H,OB=O+H;
const assert=(v,m)=>{if(!v)throw Error(m);};
const range=n=>Array.from({length:n},(_,i)=>i);
const pop=m=>m.toString(2).split("1").length-1;
const tokens=s=>s.toLowerCase().match(/[a-z]+|\d+|<=|>=|[=+*/<>-]/g)||[];
const typeIndex={invariant:0,repair:1,rank:2,premise:3};
function hash(s){let h=2166136261;for(let i=0;i<s.length;i++)h=Math.imul(h^s.charCodeAt(i),16777619);return h>>>0;}
function candidateList(q){
  if(q.type==="rank")return range(q.spec.ranks.length);
  const required=1<<q.spec.target;
  return range(1<<q.spec.clauses.length).filter(m=>q.type==="premise"?(m&q.invariantMask)===m:(m&required)===required);
}
function features(q,a){
  const x=new Float64Array(D),s=q.spec;
  x[typeIndex[q.type]]=1;
  const chosen=q.type==="rank"?[s.ranks[a]]:s.clauses.filter((_,i)=>(a>>i)&1);
  const context=q.type==="premise"?s.clauses[q.conclusion]:
    q.type==="rank"?s.terminal:s.clauses[s.target];
  const tt=tokens(context), ct=chosen.flatMap(tokens);
  const cs=new Set(ct), ts=new Set(tt);
  const action=q.type==="premise"?s.actions.find(v=>v.name===q.action):null;
  const g=action?tokens(action.guard+" "+action.update):s.actions.flatMap(v=>tokens(v.guard+" "+v.update));
  const gs=new Set(g);
  x[4]=q.type==="rank"?0:pop(a)/s.clauses.length;
  x[5]=q.type==="rank"?0:Number(a===0);
  x[6]=s.variables.length/3;
  x[7]=s.K/7;
  x[8]=tt.filter(t=>cs.has(t)).length/Math.max(1,tt.length);
  x[9]=ct.filter(t=>gs.has(t)).length/Math.max(1,ct.length);
  x[10]=ct.length/32;
  x[11]=q.type==="premise"?pop(q.invariantMask)/s.clauses.length:s.actions.length/4;
  const add=(prefix,items)=>{
    const scale=1/Math.sqrt(Math.max(1,items.length));
    for(const t of items){const h=hash(prefix+t);x[12+(h%20)]+=(h&0x80000000?-1:1)*scale;}
  };
  add("c:",ct);add("t:",tt);add("g:",g);
  add("ct:",[...cs].filter(t=>ts.has(t)));
  add("cg:",[...cs].filter(t=>gs.has(t)));
  return x;
}
function rng(seed){
  let x=seed>>>0;
  return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;};
}
function init(seed){
  const rand=rng(seed),w=new Float64Array(P);
  for(let i=0;i<U;i++)w[i]=(rand()*2-1)*Math.sqrt(6/(D+H));
  for(let i=U;i<B;i++)w[i]=(rand()*2-1)*Math.sqrt(6/(2*H));
  for(let i=O;i<OB;i++)w[i]=(rand()*2-1)*Math.sqrt(6/(H+1));
  return w;
}
function forward(w,x,depth){
  const z=new Float64Array(H);
  for(let i=0;i<H;i++){let v=w[B+i];for(let j=0;j<D;j++)v+=w[i*D+j]*x[j];z[i]=v;}
  const hs=[Float64Array.from(z,Math.tanh)];
  for(let d=0;d<depth;d++){
    const h=hs[d],n=new Float64Array(H);
    for(let i=0;i<H;i++){let v=z[i];for(let j=0;j<H;j++)v+=w[U+i*H+j]*h[j];n[i]=Math.tanh(v);}
    hs.push(n);
  }
  let score=w[OB];for(let i=0;i<H;i++)score+=w[O+i]*hs[depth][i];
  return {score,hs};
}
function back(w,x,hs,ds,grad){
  const d=hs.length-1,h=hs[d];
  grad[OB]+=ds;
  let dh=new Float64Array(H);
  for(let i=0;i<H;i++){grad[O+i]+=ds*h[i];dh[i]=ds*w[O+i];}
  for(let t=d;t>=0;t--){
    const prev=new Float64Array(H);
    for(let i=0;i<H;i++){
      const dz=dh[i]*(1-hs[t][i]*hs[t][i]);
      grad[B+i]+=dz;
      for(let j=0;j<D;j++)grad[i*D+j]+=dz*x[j];
      if(t>0)for(let j=0;j<H;j++){grad[U+i*H+j]+=dz*hs[t-1][j];prev[j]+=dz*w[U+i*H+j];}
    }
    dh=prev;
  }
}
function prepare(gym,split,labels){
  const rows=[];
  for(const f of gym.splitFamilies[split])for(let k=2;k<=7;k++)
    for(const t of gym.compile(gym.spec(f,k)).tasks){
      const q=t.input,as=candidateList(q),xs=as.map(a=>features(q,a));
      const row={id:q.id,type:q.type,q,as,xs};
      // Training labels are only exposed to the optimizer in the train split.
      // Evaluation rows carry a separate grader, never passed to train().
      if(labels){
        assert(split==="train","label exposure outside train");
        row.valid=as.map(a=>Number(t.judge(a)));
        row.optimal=as.map(a=>Number(t.answers.includes(a)));
        assert(row.optimal.some(Boolean)&&row.valid.some(Boolean),"candidate coverage");
      }else row.grade=a=>gym.scoreTask(t,a);
      rows.push(row);
    }
  return rows;
}
function lossGrad(w,row,depth,g=null){
  const fs=row.xs.map(x=>forward(w,x,depth)),mx=Math.max(...fs.map(f=>f.score));
  const ps=fs.map(f=>Math.exp(f.score-mx)),sum=ps.reduce((a,b)=>a+b,0);
  for(let i=0;i<ps.length;i++)ps[i]/=sum;
  let pv=0,po=0;
  for(let i=0;i<ps.length;i++){pv+=ps[i]*row.valid[i];po+=ps[i]*row.optimal[i];}
  assert(pv>0&&po>0,"zero probability mass");
  if(g)for(let i=0;i<ps.length;i++){
    const ds=ps[i]*(1-.35*row.valid[i]/pv-.65*row.optimal[i]/po);
    back(w,row.xs[i],fs[i].hs,ds,g);
  }
  return -.35*Math.log(pv)-.65*Math.log(po);
}
function gradientCheck(row){
  const w=init(17),g=new Float64Array(P),eps=1e-5;
  lossGrad(w,row,4,g);
  let maxAbs=0;
  for(const i of [0,7,31,89,200,383,U,U+8,U+H*H-1,B,B+H-1,O,O+H-1,OB]){
    const old=w[i];w[i]=old+eps;const a=lossGrad(w,row,4);
    w[i]=old-eps;const b=lossGrad(w,row,4);w[i]=old;
    maxAbs=Math.max(maxAbs,Math.abs(g[i]-(a-b)/(2*eps)));
  }
  assert(maxAbs<1e-6,"gradient check");
  return maxAbs;
}
function train(w,rows,depth,epochs,seed){
  assert(rows.every(r=>r.valid&&r.optimal&&!r.grade),"training split contamination");
  const rand=rng(seed^0x8d123abb),m=new Float64Array(P),v=new Float64Array(P);
  let step=0;const losses=[];
  for(let e=0;e<epochs;e++){
    const order=range(rows.length);
    for(let i=order.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[order[i],order[j]]=[order[j],order[i]];}
    let loss=0;
    for(const j of order){
      const g=new Float64Array(P);loss+=lossGrad(w,rows[j],depth,g);step++;
      const bc1=1-Math.pow(.9,step),bc2=1-Math.pow(.999,step);
      for(let i=0;i<P;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];w[i]-=.003*(m[i]/bc1)/(Math.sqrt(v[i]/bc2)+1e-8);}
    }
    losses.push(Number((loss/rows.length).toFixed(8)));
  }
  assert(w.every(Number.isFinite),"nonfinite weights");
  return {losses,steps:step};
}
function metric(rows,predict){
  const all={n:0,valid:0,optimal:0,byType:{}};
  for(const r of rows){
    const a=predict(r),s=r.grade(a),d=all.byType[r.type]||{n:0,valid:0,optimal:0};
    all.n++;all.valid+=s.valid;all.optimal+=s.optimal;
    d.n++;d.valid+=s.valid;d.optimal+=s.optimal;all.byType[r.type]=d;
  }
  return all;
}
function predict(w,r,depth){
  let best=-Infinity,ans=null;
  for(let i=0;i<r.as.length;i++){const v=forward(w,r.xs[i],depth).score;if(v>best){best=v;ans=r.as[i];}}
  return ans;
}
function uniform(rows){
  let valid=0,optimal=0;for(const r of rows)for(const a of r.as){const s=r.grade(a);valid+=s.valid/r.as.length;optimal+=s.optimal/r.as.length;}
  return {n:rows.length,expectedValid:Number(valid.toFixed(8)),expectedOptimal:Number(optimal.toFixed(8))};
}
function fingerprint(rows){
  // Presentation checksum only; source code and evaluator are pinned by Git.
  let h=2166136261;
  for(const r of rows)for(const c of JSON.stringify(r.q)+"\n")h=Math.imul(h^c.charCodeAt(0),16777619);
  return (h>>>0).toString(16).padStart(8,"0");
}
function run(gym){
  assert(P===553,"parameter count");
  const trainRows=prepare(gym,"train",true);
  const sets=Object.fromEntries(["train","dev","test"].map(s=>[s,prepare(gym,s,false)]));
  assert(trainRows.length===180&&sets.dev.length===66&&sets.test.length===84,"frozen task counts");
  const result={study:"VEIL-TRACE-04",scope:"tiny numerical candidate scorer; public finite diagnostic; no LLM or GPU",parameters:P,
    fingerprints:Object.fromEntries(Object.entries(sets).map(([s,rs])=>[s,fingerprint(rs)])),
    gradientCheck:gradientCheck(trainRows.find(r=>r.type==="rank")),baselines:{},runs:[]};
  for(const [s,rs] of Object.entries(sets)){
    result.baselines[s]={uniform:uniform(rs),
      heuristic:metric(rs,r=>r.type==="rank"?0:r.type==="premise"?r.q.invariantMask:1<<r.q.spec.target),
      smallest:metric(rs,r=>r.as.reduce((a,b)=>pop(b)<pop(a)?b:a))};
  }
  const evaluate=w=>Object.fromEntries([1,2,4].map(d=>[d,Object.fromEntries(Object.entries(sets).map(([s,rs])=>[s,metric(rs,r=>predict(w,r,d))]))]));
  for(const seed of [17,43,101]){
    const initial=init(seed);
    result.runs.push({seed,arm:"frozen",scores:evaluate(initial)});
    for(const [arm,depth,epochs] of [["one",1,12],["four",4,12],["four_budget",4,3]]){
      const w=initial.slice(),t=train(w,trainRows,depth,epochs,seed);
      result.runs.push({seed,arm,depth,epochs,...t,scores:evaluate(w)});
    }
  }
  return result;
}
if(typeof module!=="undefined")module.exports={run,features,candidateList,forward,init,lossGrad,train};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module){
  const gym=require("../veil_trace_03/gym.js");
  console.log(JSON.stringify(run(gym),null,2));
}
