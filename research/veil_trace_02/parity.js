"use strict";
// Independent interpreter for the frozen, offline synthetic ticket model.
function assert(v, m) { if(!v)throw Error(m); }
const enc = JSON.stringify;
function* vectors(values,n) {
  if(n===0){yield [];return;}
  for(const x of values)for(const xs of vectors(values,n-1))yield [x,...xs];
}
function actions(w,n) {
  const a=[["proposal"]];
  for(let p=0;p<w;p++){
    for(let i=0;i<n;i++)a.push(["reserve",p,i],["complete",p,i]);
    a.push(["retire",p],["recover",p]);
  }
  return a;
}
function exact(s,a,abs=false) {
  const [op,p,i]=a, online=abs||s.up[p];
  if(op==="reserve" && (!online||s.status[i]!=="F"||s.status.some(v=>v===p)))return null;
  if(op==="complete" && (!online||s.status[i]!==p))return null;
  if(op==="retire"&&!online)return null;
  if(op==="recover"&&!abs&&online)return null;
  const status=s.status.map((v,j)=>{
    if(j===i&&op==="reserve")return p;
    if(j===i&&op==="complete")return "C";
    if(op==="retire"&&v===p)return "X";
    return v;
  });
  const count=s.count.map((v,j)=>op==="complete"&&i===j?Math.min(2,v+1):v);
  return abs?{workers:s.workers,status,count}:{
    up:s.up.map((v,j)=>j===p&&op==="retire"?false:j===p&&op==="recover"?true:v),
    status,count,noise:op==="proposal"?1-s.noise:s.noise};
}
function nexts(s,abs=false) {
  const out=[];
  for(const a of actions(abs?s.workers:s.up.length,s.status.length)){
    const t=exact(s,a,abs);if(t!==null)out.push([a.join(":"),t]);
  }
  return out;
}
const canonical=edges=>edges.map(enc).sort().join("\n");
const project=s=>({workers:s.up.length,status:s.status,count:s.count});
const rank=s=>s.status.reduce((n,v)=>n+(v==="F"?2:typeof v==="number"?1:0),0);
function typedParity(legacy,w,n) {
  let concreteStates=0,concreteEdges=0,abstractStates=0,abstractEdges=0;
  for(const status of vectors(["F","C","X",...Array.from({length:w},(_,i)=>i)],n))
    for(const count of vectors([0,1,2],n)){
      const a={workers:w,status,count}, ae=nexts(a,true);
      assert(canonical(ae)===canonical(legacy.steps(a,true)),"abstract parity");
      abstractStates++;abstractEdges+=ae.length;
      const allowed=new Set(ae.map(enc));
      for(const up of vectors([false,true],w))for(const noise of [0,1]){
        const s={up,status,count,noise}, ce=nexts(s);
        assert(canonical(ce)===canonical(legacy.steps(s)),"concrete parity");
        concreteStates++;concreteEdges+=ce.length;
        for(const [l,t] of ce){
          assert(allowed.has(enc([l,project(t)])),"typed simulation");
          assert(rank(t)<=rank(s),"typed rank monotonicity");
        }
      }
    }
  return {workers:w,tickets:n,concreteStates,concreteEdges,abstractStates,abstractEdges};
}
// A deliberately simple deterministic scheduler in the synthetic model only.
function choose(s) {
  if(rank(s)===0)return null;
  const i=s.status.findIndex(v=>typeof v==="number");
  if(i>=0)return ["complete",s.status[i],i];
  const p=s.up.findIndex(Boolean);
  if(p>=0)return ["reserve",p,s.status.indexOf("F")];
  return ["recover",0];
}
function schedule(s) {
  const initial=rank(s), retired=s.status.filter(v=>v==="X").length;
  let moves=0, recover=0;
  while(rank(s)>0){
    assert(moves<=initial+1,"schedule bound");
    const a=choose(s), t=exact(s,a);
    assert(t!==null,"scheduler picked disabled transition");
    if(a[0]==="recover"){recover++;assert(rank(t)===rank(s),"recovery changed rank");}
    else assert(rank(t)===rank(s)-1,"non-recovery must decrease rank by one");
    moves++;s=t;
  }
  assert(recover<=1 && moves===initial+recover,"one recovery bound");
  assert(s.status.every(v=>v==="C"||v==="X"),"nonterminal");
  assert(s.status.filter(v=>v==="X").length===retired,"scheduler retired a ticket");
  assert(s.status.every((v,i)=>s.count[i]===(v==="C"?1:0)),"terminal count");
  return {moves,recover,initial};
}
function reachableSchedule(legacy,w,n) {
  const s=legacy.init(w,n), start=schedule(s), q=[s], seen=new Set([enc(s)]);
  let edges=0,maxMoves=0,recoveryStarts=0,allOfflineNonterminal=0;
  for(let i=0;i<q.length;i++){
    const v=q[i], rr=schedule(v);
    maxMoves=Math.max(maxMoves,rr.moves);recoveryStarts+=rr.recover;
    if(!v.up.some(Boolean)&&rank(v)>0)allOfflineNonterminal++;
    for(const [,t] of nexts(v)){
      edges++;const k=enc(t);if(!seen.has(k)){seen.add(k);q.push(t);}
    }
  }
  assert(start.moves===2*n && start.recover===0,"initial exact bound");
  assert(recoveryStarts===allOfflineNonterminal,"recovery characterization");
  return {workers:w,tickets:n,states:q.length,edges,schedulerChecks:q.length,
    recoveryStarts,maxMoves,initialMoves:start.moves};
}
function run(legacy){
  return {study:"VEIL-TRACE-02",typedParity:[[1,2],[2,2],[2,3]].map(([w,n])=>typedParity(legacy,w,n)),
    scheduled:[[1,2],[2,2],[2,3],[3,3],[3,4]].map(([w,n])=>reachableSchedule(legacy,w,n)),
    scope:"offline finite parity and synthetic policy; no Lean or upstream replay"};
}
function loadLegacy(source){
  return Function("const require=undefined,module=undefined;\n"+source+"\nreturn {steps,init};")();
}
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module){
  const fs=require("node:fs"),p=require("node:path");
  const legacy=loadLegacy(fs.readFileSync(p.join(__dirname,"../veil_trace_01/check.js"),"utf8"));
  console.log(JSON.stringify(run(legacy),null,2));
}
