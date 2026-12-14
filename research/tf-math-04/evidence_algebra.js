"use strict";
// Algebra of fixed-claim evidence streams. Pure, deterministic, no effects.
return function algebra(g){
 const assert=(v,m)=>{if(!v)throw Error(m)},same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const identity=()=>({length:0,first:null,last:null});
 function atom(e,label){
  const first=label!=="ok"&&label!=="ignore"?{loc:0,repair:label}:null;
  return {length:1,first,last:e.type==="receipt"&&e.channel==="host"&&label==="ok"?0:null};
 }
 function merge(a,b){
  return {length:a.length+b.length,first:a.first??(b.first===null?null:{loc:a.length+b.first.loc,repair:b.first.repair}),last:b.last===null?a.last:a.length+b.last};
 }
 function reduce(events,labels,lo=0,hi=events.length){
  let s=identity();
  for(let j=lo;j<hi;j++)s=merge(s,atom(events[j],labels[j]));
  return s;
 }
 function finalize(s,claimMismatch,conditional){
  if(s.first!==null)return {action:"defer",repair:s.first.repair,loc:s.first.loc};
  if(s.last===null)return {action:"defer",repair:"missing",loc:null};
  if(claimMismatch)return {action:"reject",repair:"counterexample",loc:s.last};
  return {action:conditional?"conditional":"bounded",repair:"none",loc:null};
 }
 function proposal(events,truth){
  return finalize(reduce(events,truth.events),truth.claimMismatch,events[0].family==="conditional");
 }
 function exhaustive(){
  const alphabet=[
   [{channel:"host",type:"receipt"},"ok"],
   [{channel:"host",type:"receipt"},"subject"],
   [{channel:"host",type:"receipt"},"revision"],
   [{channel:"host",type:"revoke"},"revoked"],
   [{channel:"note",type:"receipt"},"ignore"],
   [{channel:"host",type:"context"},"ignore"]
  ];
  const atoms=alphabet.map(([e,l])=>atom(e,l));
  const c={words:0,identity:0,split:0,associativity:0,earliestStable:0,noncertStable:0,missingRepairExamples:0};
  function walk(word){
   const events=word.map(k=>alphabet[k][0]),labels=word.map(k=>alphabet[k][1]),s=reduce(events,labels);c.words++;
   assert(same(merge(identity(),s),s)&&same(merge(s,identity()),s),"identity");c.identity+=2;
   const pre=Array.from({length:word.length+1},(_,j)=>reduce(events,labels,0,j)),suffix=Array.from({length:word.length+1},(_,j)=>reduce(events,labels,j));
   for(let i=0;i<=word.length;i++){
    assert(same(merge(pre[i],suffix[i]),s),"split");c.split++;
    for(let j=i;j<=word.length;j++){
     const a=pre[i],b=reduce(events,labels,i,j),d=suffix[j];
     assert(same(merge(merge(a,b),d),merge(a,merge(b,d))),"assoc");c.associativity++;
    }
   }
   for(const a of atoms){
    const t=merge(s,a);
    if(s.first!==null){assert(same(t.first,s.first),"earliest changed");c.earliestStable++}
    for(const mismatch of [false,true])for(const conditional of [false,true]){
     const before=finalize(s,mismatch,conditional),after=finalize(t,mismatch,conditional);
     if(!g.cert(before.action)&&before.repair!=="missing"){
      assert(!g.cert(after.action),"noncert lost");c.noncertStable++;
     }
     if(before.repair==="missing"&&g.cert(after.action))c.missingRepairExamples++;
    }
   }
   if(word.length<5)for(let i=0;i<alphabet.length;i++)walk([...word,i]);
  }
  walk([]);return c;
 }
 function run(){
  const rows=g.dataset(),checks={rows:0,oracleMatch:0,allBinarySplits:0,noncertAppend:0,earliestAppend:0,counterexampleAppend:0};
  for(const r of rows){
   const e=r.events,l=r.local.events,s=reduce(e,l),a=proposal(e,r.local);checks.rows++;
   assert(same(a,r.t),"old oracle mismatch");checks.oracleMatch++;
   for(let j=0;j<=e.length;j++){
    const merged=merge(reduce(e,l,0,j),reduce(e,l,j));
    assert(same(merged,s),"frozen chunk split");checks.allBinarySplits++;
   }
   const ext=g.appendValid(r);if(ext){
    const b=proposal(ext.events,ext.local);assert(same(b,ext.t)&&!g.cert(b.action),"noncert append");checks.noncertAppend++;
    if(s.first!==null){assert(same(a,b),"first defect moved");checks.earliestAppend++}
    if(a.action==="reject"){assert(b.action==="reject"&&b.loc===e.length,"counterexample pointer");checks.counterexampleAppend++}
   }
  }
  return {schema:"tf-math-04/summary-algebra-v1",scope:"fixed-claim, unchanged per-event labels; no corrective revisions, unmatched revocations or restarts",frozen:checks,abstract:exhaustive()};
 }
 return {identity,atom,merge,reduce,finalize,proposal,run};
};