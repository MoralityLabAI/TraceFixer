"use strict";
// Fixed-work elapsed wall-time observation. Timing is intentionally outside
// the deterministic numerical receipts and never used to select an arm.
function run(search,model,clock=()=>Date.now()){
  const ts=()=>{const start=clock();const out=search.dataset();return [out,clock()-start];};
  const [ds]=ts(),sym=search.symbolic(ds);
  const teacher=search.teacherRows(ds.train,sym.splits.train).map(({xs,valid,optimal})=>({xs,valid,optimal}));
  const w1=model.init(17),w4=model.init(17);
  let t=clock();model.train(w1,teacher,1,12,17);const training1=clock()-t;
  t=clock();model.train(w4,teacher,4,12,17);const training4=clock()-t;
  const fns={natural:g=>search.branching(g,"natural"),hits:g=>search.branching(g,"hits"),
    learned1:g=>search.branching(g,"learned",model,w1,1),
    learned4:g=>search.branching(g,"learned",model,w4,4)};
  const test=ds.test;for(const fn of Object.values(fns))test.map(fn);
  const samples={graph:[],natural:[],hits:[],learned1:[],learned4:[],verify:[]};let checksum=0;
  for(let j=0;j<5;j++){
    const [d,ms]=ts();samples.graph.push(ms);checksum+=d.test.length;
    for(const [name,fn] of Object.entries(fns)){
      const start=clock();
      for(let k=0;k<3;k++)for(const g of test)checksum+=fn(g).size;
      samples[name].push(clock()-start);
    }
    const start=clock();
    for(let k=0;k<10;k++)for(let i=0;i<test.length;i++){
      if(!search.verify(test[i].s,sym.splits.test[i].ordered.answer).valid)throw Error("timing cert");
      checksum++;
    }
    samples.verify.push(clock()-start);
  }
  if(checksum!==2360)throw Error("timing workload checksum");
  return {scope:"elapsed wall milliseconds; runtime-dependent",training:{depth1:training1,depth4:training4},
    repetitions:{graph:"32 graphs per sample",search:"3 x 8 test instances per sample",verify:"10 x 8 test certificates per sample"},samples,checksum};
}
if(typeof module!=="undefined")module.exports={run};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(run(require("./search.js"),require("../veil_trace_04/pilot.js")),null,2));
