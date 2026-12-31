"use strict";
// Offline, synthetic ticket lifecycle. No cryptographic keys, external actions or services.
function check(ok, why) { if (!ok) throw Error(why); }
const key = JSON.stringify;
const clone = s => JSON.parse(key(s));
const init = (w,n) => ({up:Array(w).fill(true), status:Array(n).fill("F"), count:Array(n).fill(0), noise:0});
const held = (s,w) => s.status.includes(w);
function steps(s, abstract=false) {
  const out = [];
  const w = abstract ? s.workers : s.up.length;
  const emit = (label, f) => { const t=clone(s); f(t); out.push([label,t]); };
  // Independent simulated authority supplies lifecycle requests. Model text is inert.
  emit("proposal", t=>{if(!abstract)t.noise=1-t.noise;});
  for(let p=0;p<w;p++){
    const online = abstract || s.up[p];
    if(online && !held(s,p))
      s.status.forEach((v,i)=>{if(v==="F")emit("reserve:"+p+":"+i,t=>{t.status[i]=p;});});
    if(online)
      s.status.forEach((v,i)=>{if(v===p)emit("complete:"+p+":"+i,t=>{
        t.status[i]="C";t.count[i]=Math.min(2,t.count[i]+1);
      });});
    if(online) emit("retire:"+p,t=>{
      if(!abstract)t.up[p]=false;
      t.status=t.status.map(v=>v===p?"X":v);
    });
    if(abstract || !online)emit("recover:"+p,t=>{if(!abstract)t.up[p]=true;});
  }
  return out;
}
const project = s => ({workers:s.up.length,status:s.status,count:s.count});
const rank = s => s.status.reduce((a,v)=>a+(v==="F"?2:Number(typeof v==="number")),0);
const clauses = [
  ["safe",s=>s.count.every(c=>c<=1)],
  ["noncompleted_zero",s=>s.status.every((v,i)=>v==="C"||s.count[i]===0)],
  ["completed_one",s=>s.status.every((v,i)=>v!=="C"||s.count[i]===1)],
  ["owner_unique",s=>s.up.every((_,p)=>s.status.filter(v=>v===p).length<=1)],
  ["owner_online",s=>s.status.every(v=>typeof v!=="number"||s.up[v])]
];
function reachable(w,n){
  const start=init(w,n), seen=new Set([key(start)]), q=[start];
  let edges=0, stutter=0, decreases=0, projectionChecks=0, terminal=0;
  for(let i=0;i<q.length;i++){
    const s=q[i], a=project(s), ae=new Set(steps(a,true).map(([l,t])=>key([l,t])));
    check(clauses.every(([,p])=>p(s)),"reachable invariant");
    if(rank(s)===0)terminal++;
    for(const [l,t] of steps(s)){
      edges++;
      check(ae.has(key([l,project(t)])),"forward simulation"); projectionChecks++;
      check(rank(t)<=rank(s),"rank increased");
      if(rank(t)===rank(s))stutter++;else decreases++;
      check(s.status.every((v,j)=>!["C","X"].includes(v)||v===t.status[j]),"terminal changed");
      if(l==="proposal")check(key(project(t))===key(a),"proposal changed authority");
      const k=key(t);if(!seen.has(k)){seen.add(k);q.push(t);}
    }
  }
  return {workers:w,tickets:n,states:q.length,edges,projectionChecks,stutter,decreases,terminal,initialRank:rank(start)};
}
function* vectors(values,n) {
  if(n===0){yield [];return;}
  for(const x of values)for(const rest of vectors(values,n-1))yield [x,...rest];
}
function induction(w,n) {
  const all=clauses.map(([name])=>name);
  const mask=s=>clauses.reduce((m,[,f],i)=>m|(f(s)?1<<i:0),0);
  const valid=Array(1<<all.length).fill(true), edgeMasks=new Map();
  const startMask=mask(init(w,n));
  let states=0,edges=0,fullPremiseStates=0,fullPremiseEdges=0;
  for(const up of vectors([false,true],w))
    for(const status of vectors(["F","C","X",...Array.from({length:w},(_,i)=>i)],n))
      for(const count of vectors([0,1,2],n)){
        const s={up,status,count,noise:0}, sm=mask(s);states++;
        if(sm===31)fullPremiseStates++;
        for(const [,t] of steps(s)){
          const tm=mask(t);edges++;
          if(sm===31){fullPremiseEdges++;check(tm===31,"full induction");}
          edgeMasks.set(sm*32+tm,(edgeMasks.get(sm*32+tm)||0)+1);
        }
      }
  // A candidate must include the target or imply it on the complete typed domain.
  // Here candidates explicitly include the safety clause.
  for(let m=0;m<valid.length;m++){
    if(!(m&1)||(startMask&m)!==m){valid[m]=false;continue;}
    for(const k of edgeMasks.keys()){
      const sm=k>>5,tm=k&31;
      if((sm&m)===m&&(tm&m)!==m){valid[m]=false;break;}
    }
  }
  const good=valid.flatMap((v,m)=>v?[m]:[]);
  const minimal=good.filter(m=>!good.some(k=>k!==m&&(k&m)===k));
  check(!valid[1],"safety alone should require strengthening");
  check(valid[31],"full conjunction must be inductive");
  check(minimal.length>0,"no invariant");
  return {workers:w,tickets:n,noiseQuotient:true,typedStates:states,typedEdges:edges,
    fullPremiseStates,fullPremiseEdges,distinctClauseTransitions:edgeMasks.size,
    candidates:16,accepted:good.length,minimal:minimal.map(m=>all.filter((_,i)=>m&(1<<i)))};
}
function run(){
  const reach=[reachable(1,2),reachable(2,2),reachable(2,3),reachable(3,3),reachable(3,4)];
  const ind=[induction(1,2),induction(2,2),induction(2,3)];
  return {study:"VEIL-TRACE-01",engine:"finite explicit state + exhaustive clause screening",
    scope:"synthetic only; no Lean/Veil replay or model training",
    reachability:reach,induction:ind,
    progress:"If rank>0 implies a strict rank decrease within B transitions, rank=0 within 2*n*B transitions. This is conditional; arbitrary proposals can stutter forever."};
}
if(typeof module!=="undefined")module.exports={steps,init,run};
if(typeof require!=="undefined" && typeof module!=="undefined" && require.main===module)
  console.log(JSON.stringify(run(),null,2));
