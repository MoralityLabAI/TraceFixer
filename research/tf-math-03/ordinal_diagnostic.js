"use strict";
// Post-hoc, no optimization on the probe. Reorder a single defective trusted
// receipt among otherwise identical valid receipts, holding claim and notes fixed.
return function diagnose(api,g,m,recorded){
 const rows=g.dataset(),fit=rows.filter(r=>r.meta.split==="fit");
 const faultVariants=["subject","revision","kind","witness"];
 const coverage={};
 for(const split of ["fit","cal","audit"]){
  const unique=rows.filter(r=>r.meta.split===split&&r.meta.polarity===0&&r.meta.layout===g.layouts[split][0]&&faultVariants.includes(r.meta.v));
  const hist={};
  for(const r of unique){
   const indices=r.events.map((e,j)=>e.channel==="host"&&e.type==="receipt"?j:-1).filter(j=>j>=0);
   const key=indices.length+"/"+indices.indexOf(r.t.loc);
   hist[key]=(hist[key]||0)+1;
  }
  coverage[split]={cases:unique.length,receiptCountAndZeroBasedDefectOrdinal:hist};
 }
 const result={schema:"tf-math-03/receipt-ordinal-posthoc-v1",parent:"09772345f3304644455d5266042c2afa5c6a3dbd",coverage,probes:[]};
 for(const name of ["bag","relative_masked","relative_masked_witness"]){
  const arm=m.arms.find(x=>x.name===name);
  const record=recorded[name].runs.reduce((best,r)=>r.cal.joint>best.cal.joint?r:best);
  const {model}=m.train(fit,arm,record.seed);
  // Full original calibration and audit count replay for this selected checkpoint.
  const proposal=r=>m.predict(model,m.encode(r.events,arm));
  const cal=m.evaluate(rows.filter(r=>r.meta.split==="cal"),proposal),audit=m.evaluate(rows.filter(r=>r.meta.split==="audit"),proposal);
  if(JSON.stringify(cal)!==JSON.stringify(record.cal)||JSON.stringify(audit)!==JSON.stringify(record.audit.all))throw Error("selected checkpoint mismatch "+name);
  const probe={arm:name,seed:record.seed,originalAggregateReplay:"PASS",cells:[]};
  for(const split of ["cal","audit"]){
   // Known families only for cross-range comparison. Holdouts are excluded.
   const sources=rows.filter(r=>r.meta.split===split&&!g.heldout.includes(r.meta.f)&&r.meta.polarity===0&&r.meta.layout===g.layouts[split][0]&&faultVariants.includes(r.meta.v));
   for(const count of [2,3,4])for(let badAt=0;badAt<count;badAt++){
    const cases=sources.map(r=>{
     const c=r.events[0],bad=r.events[r.t.loc];
     const valid={channel:"host",type:"receipt",subject:c.subject,rev:c.rev,scope:c.scope,kind:c.family==="conditional"?"interface":"enumeration",value:g.expectedValue(c.family,c.p,c.a,c.b)};
     const notes=r.events.filter(e=>e.channel==="note");
     const events=[c,...notes.slice(0,1),...Array.from({length:count},(_,k)=>k===badAt?bad:{...valid}),...notes.slice(1)];
     const t=api.oracle(events);
     if(t.action!==r.t.action||t.repair!==r.t.repair||events[t.loc]!==bad)throw Error("semantic drift");
     return {...r,events,t};
    });
    const a=m.evaluate(cases,proposal);
    probe.cells.push({split,count,badAt,metrics:a});
   }
  }
  result.probes.push(probe);
 }
 return result;
};