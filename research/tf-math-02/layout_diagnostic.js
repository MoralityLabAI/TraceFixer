"use strict";
// Post-failure diagnostic. Checkpoints are retrained identically from fit seeds.
// Layout and note count are varied without modifying the claim or host receipt.
return function diagnostic(api){
  const rows=api.dataset(),fit=rows.filter(r=>r.meta.split==="fit");
  function encode(r){r.ordered=api.features(r.events,true);r.bag=api.features(r.events,false);return r}
  fit.forEach(encode);
  const models=[["bag_mean",api.train(fit,29,false).model],["ordered_attention",api.train(fit,43,true).model]];
  const known=api.families.filter(f=>!api.holdout.includes(f));
  const result={schema:"tf-math-02-layout-diagnostic/v1",parent:"e9585852fb07134605f288f13dde551ebda9d0c8",selectedSeeds:{bag_mean:29,ordered_attention:43},note:"Post-hoc developmental 2x2x2 probe; no fit or selection on probe; paired roots are correlated.",cells:[]};
  function reshape(source,layout,count){
    const c=source.events[0],i=source.meta.i;
    const r=source.events.find(e=>e.channel==="host"&&e.type==="receipt");
    const revoke=source.events.find(e=>e.channel==="host"&&e.type==="revoke");
    const note=source.events.find(e=>e.channel==="note");
    const n0={...note,tag:0},n1={...note,tag:1},events=[c];
    if(layout==="context"){events.push({channel:"host",type:"context",tag:i%4},n0);}
    else if(i%2===0||count===2)events.push(n0);
    if(r)events.push(r);
    if(revoke)events.push(revoke);
    if(layout==="context"&&i%2===0)events.push({channel:"host",type:"context",tag:(i+1)%4});
    if(count===2||(layout==="alternating"&&i%2!==0))events.push(n1);
    const t=api.oracle(events);
    if(t.action!==source.t.action||t.repair!==source.t.repair)throw Error("semantic mutation");
    return encode({meta:source.meta,events,t});
  }
  for(const arithmetic of ["cal","audit"])for(const layout of ["alternating","context"])for(const noteCount of [1,2]){
    const probe=[];
    for(const f of known)for(let i=0;i<20;i++)for(const v of api.variants(f,"cal"))for(let n=0;n<2;n++){
      probe.push(reshape(api.row(arithmetic,f,i,v,n),layout,noteCount));
    }
    const cell={arithmetic,layout,noteCount,metrics:{}};
    for(const [name,model] of models){
      const all=api.metrics(probe,r=>api.prop(model,r)),rejected=probe.filter(r=>r.t.action==="reject");
      const rejectCorrect=rejected.filter(r=>api.prop(model,r).action==="reject").length;
      cell.metrics[name]={...all,rejected:rejected.length,rejectCorrect};
    }
    result.cells.push(cell);
  }
  return result;
};