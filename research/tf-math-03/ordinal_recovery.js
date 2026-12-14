"use strict";
// Exploratory recovery after the frozen audit. Same optimizer, model, draw
// count and fit roots; changes only position/count distribution of receipts.
return function recovery(api,g,m){
 const rows=g.dataset(),fit=rows.filter(r=>r.meta.split==="fit"),audit=rows.filter(r=>r.meta.split==="audit"),cal=rows.filter(r=>r.meta.split==="cal");
 const faults=["subject","revision","kind","witness"];
 function expand(r){
  if(!faults.includes(r.meta.v))return [r];
  const c=r.events[0],bad=r.events[r.t.loc],first=r.events.findIndex(e=>e.channel==="host"&&e.type==="receipt");
  const clean={channel:"host",type:"receipt",subject:c.subject,rev:c.rev,scope:c.scope,kind:c.family==="conditional"?"interface":"enumeration",value:g.expectedValue(c.family,c.p,c.a,c.b)};
  const context=r.events.filter(e=>!(e.channel==="host"&&e.type==="receipt"));
  const out=[];
  // Every defect variant receives all 1, 2, 3 and 4-receipt positions.
  for(let count=1;count<=4;count++)for(let k=0;k<count;k++){
   const receipts=Array.from({length:count},(_,j)=>j===k?bad:{...clean});
   const events=[...context.slice(0,first),...receipts,...context.slice(first)];
   const t=api.oracle(events);
   if(t.action!==r.t.action||t.repair!==r.t.repair||events[t.loc]!==bad)throw Error("fit expansion changed target semantics");
   out.push({...r,events,t});
  }
  return out;
 }
 // Repeat unchanged rows ten times to preserve the original class and mutation
 // frequencies, as well as action-stratified draw weights. The fit multiset
 // expands exactly tenfold; the model consumes the same number of draws.
 const augmented=fit.flatMap(r=>faults.includes(r.meta.v)?expand(r):Array.from({length:10},()=>r));
 if(augmented.length!==fit.length*10)throw Error("weight mismatch");
 const fitCounts={};
 for(const r of augmented){const k=r.t.action+"/"+r.t.repair;fitCounts[k]=(fitCounts[k]||0)+1;}
 const result={schema:"tf-math-03/ordinal-recovery-exploratory-v1",parent:"f25b32ec925ad54d0dff9904673465c14cd859c4",fitRows:fit.length,augmentedRows:augmented.length,fitCounts,notes:"post-audit exploratory, same training draws and architecture; existing audit reused for development, no confirmation; count distribution of valid non-fault cases unchanged",runs:[]};
 for(const seed of [17,29,43]){
  const arm=m.arms.find(a=>a.name==="relative_masked"),trained=m.train(augmented,arm,seed),propose=r=>m.predict(trained.model,m.encode(r.events,arm));
  const c=m.evaluate(cal,propose),a=m.evaluate(audit,propose,true),held=m.evaluate(audit.filter(r=>g.heldout.includes(r.meta.f)),propose);
  result.runs.push({seed,sampledActions:trained.sampledActions,lastLoss:trained.lastLoss,cal:c,audit:a,heldout:held,gates:m.gates(a)});
 }
 return result;
};