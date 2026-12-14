"use strict";
// Pure mathematical prefix-parity v1 tracing. No authority or side effects.
return function makeTrace(source){
 const anchor="return {dataset,qualify,run,exact,parameters:S,counts,ranges,steps,batch,seeds};";
 if(source.split(anchor).length!==2)throw Error("pinned export anchor");
 const m=new Function(source.replace(anchor,"return {dataset,qualify,run,exact,parameters:S,counts,ranges,steps,batch,seeds,train,digest,encode,forward,oracle};"))()();
 const D=12,H=24,F=36,W=24,B=W+H*F,V=B+H,C=V+H;
 const assert=(v,s)=>{if(!v)throw Error(s)},arr=x=>Array.from(x),eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b),norm=x=>Math.sqrt(x.reduce((s,v)=>s+v*v,0)),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
 function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 function output(w,x){
  const h=new Float64Array(H);let z=w[C];
  for(let i=0;i<H;i++){let u=w[B+i];for(let j=0;j<F;j++)u+=w[W+i*F+j]*x[j];h[i]=Math.tanh(u);z+=w[V+i]*h[i]}
  return {h,z};
 }
 function capture(w,r){
  const e=m.encode(r,"context"),t=m.forward(w,e);
  return {q:arr(e.q),tokens:e.tokens.map(arr),attention:t.heads.map(a=>arr(a.a)),pools:t.heads.map(a=>arr(a.p)),x:arr(t.x),hidden:arr(t.h),logit:t.z};
 }
 // Independent replay from weights and encoded tokens, plus replay from captured pools.
 function replay(w,t){
  const pools=[],attention=[];
  for(let h=0;h<2;h++){
   const scores=t.tokens.map(x=>{let z=0;for(let k=0;k<D;k++)z+=w[h*D+k]*x[k];return z}),mx=Math.max(...scores);
   const exp=scores.map(x=>Math.exp(x-mx)),den=exp.reduce((s,x)=>s+x,0),a=exp.map(x=>x/den),p=new Array(D).fill(0);
   for(let j=0;j<a.length;j++)for(let k=0;k<D;k++)p[k]+=a[j]*t.tokens[j][k];
   pools.push(p);attention.push(a);
  }
  const x=[...t.q,...pools.flat()],v=output(w,x),cached=output(w,[...t.q,...t.pools.flat()]);
  const direct=eq(attention,t.attention)&&eq(pools,t.pools)&&eq(x,t.x)&&eq(arr(v.h),t.hidden)&&v.z===t.logit;
  const fromPools=eq(arr(cached.h),t.hidden)&&cached.z===t.logit;
  return {direct,fromPools};
 }
 function key(r,a=r.a,b=r.b){return [r.root,a,b,r.q,r.layout].join("/")}
 const pool=t=>t.pools.flat();
 const pred=z=>Number(z>=0);
 const patch=(w,base,delta)=>output(w,[...base.q,...pool(base).map((v,i)=>v+delta[i])]).z;
 function subset(d,heads){return d.map((v,i)=>heads.includes(Math.floor(i/D))?v:0)}
 function basis(deltas,n,random=false,seed=991){
  const r=rng(seed),bs=[];
  for(let j=0;j<n;j++){
   let x=Array.from({length:24},()=>r()-.5);
   for(let it=0;it<(random?1:36);it++){
    if(!random){const y=new Array(24).fill(0);for(const d of deltas){const s=dot(d,x);for(let k=0;k<24;k++)y[k]+=s*d[k]}x=y}
    for(const b of bs){const s=dot(b,x);x=x.map((v,k)=>v-s*b[k])}
    const s=norm(x);if(s<1e-10){x=[];break}x=x.map(v=>v/s);
   }
   if(x.length===24)bs.push(x);else break;
  }
  return bs;
 }
 function project(d,bs){const p=new Array(24).fill(0);for(const b of bs){const s=dot(d,b);for(let k=0;k<24;k++)p[k]+=s*b[k]}return p;}
 function pairs(rows,w,role){
  const lookup=new Map(rows.map(r=>[key(r),r]));
  return rows.map(r=>{
   const d=lookup.get(key(r,role==="a"?1-r.a:r.a,role==="b"?1-r.b:r.b));
   assert(d&&m.oracle(d.events)===1-m.oracle(r.events),"pair target");
   const t=capture(w,r),u=capture(w,d);
   assert(eq(t.q,u.q),"query changed");
   return {r,d,t,u,delta:pool(u).map((v,i)=>v-pool(t)[i])};
  });
 }
 function select(fit,w,role){
  const ps=pairs(fit,w,role),candidates=[[0],[1],[0,1]].map(heads=>({heads,correct:ps.filter(x=>pred(patch(w,x.t,subset(x.delta,heads)))===x.d.y).length}));
  const rankCandidates=[1,2,4,8,12,24];
  const bs=basis(ps.map(x=>x.delta),24,false,role==="a"?910:911),rankScores=rankCandidates.filter(n=>n<=bs.length).map(rank=>({rank,correct:ps.filter(x=>pred(patch(w,x.t,project(x.delta,bs.slice(0,rank))))===x.d.y).length}));
  const site=candidates.find(x=>x.correct/ps.length>=.99)??candidates.reduce((a,b)=>b.correct>a.correct?b:a);
  const choice=rankScores.find(x=>x.correct/ps.length>=.99)??rankScores.reduce((a,b)=>b.correct>a.correct?b:a);
  return {fitPairs:ps.length,candidates,selectedHeads:site.heads,fitHeadCorrect:site.correct,rankScores,selectedRank:choice.rank,fitRankCorrect:choice.correct,bs:bs.slice(0,choice.rank)};
 }
 function blank(){return {pairs:0,baseCorrect:0,donorCorrect:0,exactPoolReplay:0,identityPreserved:0,head0Target:0,head1Target:0,bothTarget:0,selectedTarget:0,pcaTarget:0,randomSubspaceTarget:0,randomNormTarget:0,distractorPreserves:0,distractorTarget:0,plantedCorruptions:0,plantedFlips:0,plantedRestored:0,plantedExactLogit:0,featureFaultFlips:0,featureFaultRestored:0,featureFaultIdentity:0,cleanIdentityCorrect:0,selectedDeltaEnergy:0,totalDeltaEnergy:0,pcaEnergy:0,randomSubspaceEnergy:0,fullMarginShift:0,selectedMarginShift:0};}
 function run(seed,expectedFingerprint){
  const rows=m.dataset(),fit=rows.filter(r=>r.split==="fit"),audit=rows.filter(r=>r.split==="audit"),{w}=m.train(rows,"context",seed);
  assert(m.digest(w)===expectedFingerprint,"checkpoint fingerprint");
  const result={schema:"tf-math-08/prefix-trace-v1",seed,weightFingerprint:m.digest(w),captureCount:0,directExact:0,poolReplayExact:0,originalCorrect:0,selection:{},roles:{},samples:[],weightVector:arr(w)};
  const masses=Array.from({length:2},()=>({a:0,b:0,d:0,q:0}));
  for(const r of audit){
   const t=capture(w,r),v=replay(w,t);result.captureCount++;result.directExact+=Number(v.direct);result.poolReplayExact+=Number(v.fromPools);result.originalCorrect+=Number(pred(t.logit)===r.y);
   assert(v.direct&&v.fromPools,"capture replay");
   for(let h=0;h<2;h++)for(let j=0;j<r.events.length;j++)masses[h][r.events[j].role]+=t.attention[h][j];
   if(result.samples.length<16)result.samples.push({key:key(r),events:r.events,label:r.y,trace:t});
  }
  result.meanAttentionMass=masses.map(s=>Object.fromEntries(Object.entries(s).map(([k,v])=>[k,v/audit.length])));
  for(const role of ["a","b"]){
   const selection=select(fit,w,role),ps=pairs(audit,w,role),s=blank(),byRoot={},random=rng(seed*101+(role==="a"?1:2)),rb=basis([],selection.selectedRank,true,seed+37);
   result.selection[role]={...selection,bs:selection.bs};
   for(const {r,d,t,u,delta} of ps){
    const identity=output(w,t.x).z,all=patch(w,t,delta),selD=subset(delta,selection.selectedHeads),sel=patch(w,t,selD),pd=project(delta,selection.bs),rd=project(delta,rb);
    let noise=Array.from({length:24},()=>random()-.5);const nn=norm(noise),dn=norm(selD);noise=noise.map(v=>nn?dn*v/nn:0);
    const distractor={...r,events:r.events.map(e=>({...e}))},di=distractor.events.findIndex(e=>e.role==="d");assert(di>=0,"audit distractor");
    distractor.events[di].bit=1-distractor.events[di].bit;assert(m.oracle(distractor.events)===r.y,"distractor changed oracle");
    const sham=capture(w,distractor),sd=subset(pool(sham).map((v,i)=>v-pool(t)[i]),selection.selectedHeads);
    // Actual intervention at the selected pool coordinates. Plant opposite
    // reference pool state, then restore exactly the original captured values.
    const faultX=t.x.slice();for(let k=0;k<24;k++)if(selection.selectedHeads.includes(Math.floor(k/D)))faultX[D+k]=pool(u)[k];
    const fault=output(w,faultX).z,restored=faultX.slice();for(let k=0;k<24;k++)if(selection.selectedHeads.includes(Math.floor(k/D)))restored[D+k]=t.x[D+k];
    const fixed=output(w,restored).z;assert(eq(restored,t.x)&&fixed===t.logit,"planted exact restoration");
    // Feature-level planted corruption is the matched other reference input.
    // Restore only the selected pools from the clean trace, keeping the donor's query.
    const fixFeature=patch(w,u,subset(delta.map(v=>-v),selection.selectedHeads));
    const one=patch(w,t,subset(delta,[0])),two=patch(w,t,subset(delta,[1])),pp=patch(w,t,pd),rp=patch(w,t,rd),np=patch(w,t,noise),sp=patch(w,t,sd);
    const q=byRoot[r.root]??={pairs:0,selectedTarget:0,pcaTarget:0,randomNormTarget:0,featureFaultRestored:0};
    q.pairs++;q.selectedTarget+=Number(pred(sel)===d.y);q.pcaTarget+=Number(pred(pp)===d.y);q.randomNormTarget+=Number(pred(np)===d.y);q.featureFaultRestored+=Number(pred(fixFeature)===r.y);
    s.pairs++;s.baseCorrect+=Number(pred(t.logit)===r.y);s.donorCorrect+=Number(pred(u.logit)===d.y);s.exactPoolReplay+=Number(Math.abs(all-u.logit)<=1e-12);
    s.identityPreserved+=Number(identity===t.logit);s.cleanIdentityCorrect+=Number(pred(identity)===r.y);
    s.head0Target+=Number(pred(one)===d.y);s.head1Target+=Number(pred(two)===d.y);s.bothTarget+=Number(pred(all)===d.y);s.selectedTarget+=Number(pred(sel)===d.y);s.pcaTarget+=Number(pred(pp)===d.y);s.randomSubspaceTarget+=Number(pred(rp)===d.y);s.randomNormTarget+=Number(pred(np)===d.y);s.distractorPreserves+=Number(pred(sp)===r.y);s.distractorTarget+=Number(pred(sp)===d.y);
    s.plantedCorruptions++;s.plantedFlips+=Number(pred(fault)!==r.y);s.plantedRestored+=Number(pred(fault)!==r.y&&pred(fixed)===r.y);s.plantedExactLogit+=Number(fixed===t.logit);
    s.featureFaultFlips+=Number(pred(u.logit)!==r.y);s.featureFaultRestored+=Number(pred(u.logit)!==r.y&&pred(fixFeature)===r.y);s.featureFaultIdentity+=Number(u.logit===t.logit);
    s.selectedDeltaEnergy+=dot(selD,selD);s.totalDeltaEnergy+=dot(delta,delta);s.pcaEnergy+=dot(pd,pd);s.randomSubspaceEnergy+=dot(rd,rd);
    s.fullMarginShift+=(2*d.y-1)*(all-t.logit);s.selectedMarginShift+=(2*d.y-1)*(sel-t.logit);
   }
   result.roles[role]={all:s,byRoot,randomBasis:rb};
  }
  return result;
 }
 return {run};
};