"use strict";
return function models(g,prefix,context){
 const replace=(source,a,b)=>{if(source.split(a).length!==2)throw Error("anchor "+a);return source.replace(a,b)};
 // Previous pooling architecture, expanded hidden width and fixed allocation.
 let s=replace(prefix,"const D=12,H=24,F=3*D,S=2*D+H*(F+1)+H+1,steps=700,batch=20,seeds=[17,29,43];","const D=12,H=84,F=3*D,S=3231,steps=700,batch=20,seeds=[17,29,43];");
 s=replace(s,'assert(C+1===S,"layout");','assert(C+1===3217,"layout");');
 s=replace(s,"return {dataset,qualify,run,exact,parameters:S,counts,ranges,steps,batch,seeds};","return {train,forward,encode,digest,gradientCheck};");
 const pool=new Function(s)()();
 // The same role/signed-bit/nuisance/arity features, padded to 80 inputs;
 // no authority, witness or receipt semantics in this standalone math task.
 function prepare(events){return events.map((e,j)=>{const x=pool.encode({events:[e],y:0},"local").q;return {x:Array.from(x,(v,k)=>[k,v]).filter(([k,v])=>v!==0),j};});}
 function bits(events){return events.map((e,j)=>j===events.length-1?[g.oracle(events)]:[])}
 let c=replace(context,"const active={claim:[0,1,7],receipt:[2,3,4,5],revoke:[6]}","const active={query:[0],term:[]}");
 c=replace(c,"const pool=rng()<.6?strata[Math.floor(rng()*strata.length)]:prepared,r=pool[Math.floor(rng()*pool.length)];","const r=prepared[Math.floor(rng()*prepared.length)];");
 const transformer=new Function(c)()(g,{prepare,bits});
 function run(mode,seed){
  if(!["local","pool","transformer"].includes(mode)||!g.seeds.includes(seed))throw Error("mode/seed");
  const rows=g.dataset(),qualification=g.qualify(rows),fit=rows.filter(r=>r.split==="fit");
  let model,predict,gradient,lastLoss,weightFingerprint;
  if(mode==="transformer"){
   gradient=transformer.gradientCheck(true,fit[0]);const trained=transformer.train(fit,seed,true);model=trained.model;lastLoss=trained.lastLoss;weightFingerprint=pool.digest(model.w);
   predict=r=>Number(transformer.forward(model,prepare(r.events)).at(-1).z[0]>=0);
  }else{
   const kind=mode==="local"?"local":"context";gradient=pool.gradientCheck(fit[0],kind);const trained=pool.train(rows,kind,seed);lastLoss=trained.lastLoss;model=trained.w;weightFingerprint=pool.digest(model);
   predict=r=>Number(pool.forward(model,pool.encode(r,kind)).z>=0);
  }
  const cal=g.evaluate(rows.filter(r=>r.split==="cal"),predict),audit=g.evaluate(rows.filter(r=>r.split==="audit"),predict);
  if(mode==="local"&&(audit.all.correct!==audit.all.rows/2||audit.all.bothCorrect!==0))throw Error("local information bound");
  const gates={accuracy:audit.all.correct/audit.all.rows>=.95,collision:audit.all.bothCorrect/audit.all.collisionPairs>=.90,layout:audit.all.layoutAgreement===audit.all.layoutPairs};
  return {schema:"tf-math-08/arity-model-v1",mode,seed,allocatedParameters:3231,steps:g.steps,batch:g.batch,qualification,gradient,weightFingerprint,lastLoss,cal,audit,gates,pass:mode!=="local"&&Object.values(gates).every(Boolean)};
 }
 return {run};
};