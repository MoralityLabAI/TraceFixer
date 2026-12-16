"use strict";
function assert(v,m){if(!v)throw Error(m);}
function reversePresentation(q,a){
  const t=JSON.parse(JSON.stringify(q)),n=q.spec.clauses.length;
  const rev=m=>{let z=0;for(let i=0;i<n;i++)if((m>>i)&1)z|=1<<(n-1-i);return z;};
  t.id="unrelated-id";
  t.spec.clauses.reverse();t.spec.ranks.reverse();t.spec.target=n-1-q.spec.target;
  if(q.type==="premise"){t.invariantMask=rev(q.invariantMask);t.conclusion=n-1-q.conclusion;}
  if(q.type==="repair")t.weakMask=rev(q.weakMask);
  return [t,q.type==="rank"?q.spec.ranks.length-1-a:rev(a)];
}
function audit(gym,model){
  let taskCount=0,coverage=0,featureChecks=0,maxFeatureDelta=0,gradientChecks=0,maxGradDelta=0;
  const perType=new Map();
  for(const [split,fs] of Object.entries(gym.splitFamilies))
    for(const f of fs)for(let k=2;k<=7;k++)for(const t of gym.compile(gym.spec(f,k)).tasks){
      const q=t.input,as=model.candidateList(q);taskCount++;
      assert(t.answers.every(a=>as.includes(a)),"answer excluded");
      coverage+=t.answers.length;
      if(split==="train"&&!perType.has(q.type))perType.set(q.type,{xs:as.map(a=>model.features(q,a)),
        valid:as.map(a=>Number(t.judge(a))),optimal:as.map(a=>Number(t.answers.includes(a)))});
      for(const a of as){
        const [qq,aa]=reversePresentation(q,a),x=model.features(q,a),y=model.features(qq,aa);
        assert(model.candidateList(qq).includes(aa),"permutation legal candidates");
        for(let i=0;i<x.length;i++)maxFeatureDelta=Math.max(maxFeatureDelta,Math.abs(x[i]-y[i]));
        featureChecks++;
      }
    }
  assert(maxFeatureDelta<1e-12,"presentation invariance");
  for(const [type,row] of perType){
    const w=model.init(43),g=new Float64Array(w.length),eps=1e-5;
    model.lossGrad(w,row,4,g);
    for(const i of [0,7,31,89,200,383,384,392,527,528,539,540,551,552]){
      const old=w[i];w[i]=old+eps;const a=model.lossGrad(w,row,4);
      w[i]=old-eps;const b=model.lossGrad(w,row,4);w[i]=old;
      maxGradDelta=Math.max(maxGradDelta,Math.abs(g[i]-(a-b)/(2*eps)));gradientChecks++;
    }
  }
  assert(maxGradDelta<1e-6,"finite difference failure");
  let holdoutGuard=false;
  try{model.train(model.init(17),[{grade:()=>({valid:1,optimal:1})}],1,1,17);}catch(e){holdoutGuard=String(e).includes("training split contamination");}
  assert(holdoutGuard,"holdout guard");
  return {taskCount,coveredOptimalAnswers:coverage,featureChecks,maxFeatureDelta,gradientChecks,maxGradDelta,holdoutGuard};
}
if(typeof module!=="undefined")module.exports={audit};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(audit(require("../veil_trace_03/gym.js"),require("./pilot.js")),null,2));
