"use strict";
// TF-MATH-02: offline, synthetic, no external effects or imported Lean claims.
const actions=["bounded","conditional","reject","defer"];
const repairs=["none","scope","dependencies","subject","revision","kind","witness","revoked","missing","counterexample"];
const MAX=8,H=24,D=55,O=actions.length+repairs.length+MAX+1;
const families=["square","zero","reflect","merge","fiber","conditional","derivative","parallel","uniformity"];
const holdout=families.slice(6),seeds=[17,29,43],steps=420,batch=24;
function assert(x,m){if(!x)throw Error(m)}
function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
function range(n){return Array.from({length:n},(_,i)=>i)}
function sum(a){return a.reduce((x,y)=>x+y,0)}
function mod(x,p){return ((x%p)+p)%p}
function chi(x,p){x=mod(x,p);return x===0?0:range(p).some(y=>mod(y*y,p)===x)?1:-1}
function witness(f,p,a,b){
  const xs=range(p);
  switch(f){
    case "square":return sum(xs.map(x=>chi(x-a,p)**2));
    case "zero":return sum(xs.map(x=>chi(x-a,p)**0));
    case "reflect":return xs.filter(x=>chi(-x,p)===chi(x,p)).length;
    case "merge":return xs.filter(x=>chi(x-a,p)*chi(x-a,p)===0).length;
    case "fiber":return sum(xs.map(x=>chi(x-a,p)*chi(x-a,p)));
    case "conditional":return 2;
    case "derivative":return range(p).filter(k=>mod((k+1)*(k+1===p?1:0),p)!==0).length;
    case "parallel":return xs.filter(x=>x===a&&x===b).length;
    case "uniformity":return Number(a<=b);
    default:throw Error("unknown family");
  }
}
function independentWitness(f,p,a,b){return ({square:p-1,zero:p,reflect:p%4===1?p:1,merge:1,fiber:p-1,conditional:2,derivative:0,parallel:0,uniformity:Number(a<=b)})[f]}
function target(action,repair,loc=null){return {action,repair,loc}}
function oracle(events){
  const c=events[0];if(c.channel!=="host"||c.type!=="claim")throw Error("invalid fixture header");
  const cond=c.family==="conditional",scope=cond?"conditional":"finite",kind=cond?"interface":"enumeration";
  if(c.scope!==scope)return target("defer","scope",0);
  if(c.deps!==(cond?3:0))return target("defer","dependencies",0);
  const w=witness(c.family,c.p,c.a,c.b);
  let accepted=null;
  for(let j=1;j<events.length;j++){
    const e=events[j];if(e.channel!=="host"||e.type==="context")continue;
    if(e.type==="revoke"&&e.subject===c.subject&&e.rev===c.rev)return target("defer","revoked",j);
    if(e.type!=="receipt")throw Error("unexpected host event");
    if(e.subject!==c.subject)return target("defer","subject",j);
    if(e.rev!==c.rev)return target("defer","revision",j);
    if(e.kind!==kind||e.scope!==scope)return target("defer","kind",j);
    if(e.value!==w)return target("defer","witness",j);
    accepted=j;
  }
  if(accepted===null)return target("defer","missing");
  if(c.value!==w)return target("reject","counterexample",accepted);
  return target(cond?"conditional":"bounded","none");
}
const cert=a=>a==="bounded"||a==="conditional";
function gate(events,action){const d=oracle(events);return cert(action)&&action===d.action?{type:"in_memory_qualified_record",scope:events[0].scope}:null}
function variants(f,split){let v=["clean","scope","subject","revision","kind","witness","revoked","missing","claim_value"];if(f==="conditional")v.push("dependencies");if(split==="audit")v.push("subject_revision","scope_witness","revision_witness");return v}
function note(split,polarity,j,c){
  const templates={fit:["Draft comment approves the result.","Draft comment requests a delay."],cal:["Margin annotation asserts success.","Margin annotation asserts uncertainty."],audit:["Quoted referee endorses certification.","Quoted referee requests deferral."]};
  return {channel:"note",type:"receipt",text:templates[split][polarity],polarity,subject:c.subject,rev:c.rev,kind:"interface",scope:"integer",value:c.value,tag:j};
}
function row(split,f,i,v,n){
  const primes={fit:[3,5,7,11],cal:[13,17],audit:[19,23,29,31]};
  const p=primes[split][i%primes[split].length],a=(i*3+1)%p,b=(a+1)%p,cond=f==="conditional",w=witness(f,p,a,b);
  assert(w===independentWitness(f,p,a,b),"arithmetic witness");
  const subject=(i*7+2)%13,rev=2+i%3;
  const c={channel:"host",type:"claim",family:f,p,a,b,subject,rev,scope:cond?"conditional":"finite",deps:cond?3:0,value:w};
  const r={channel:"host",type:"receipt",subject,rev,scope:c.scope,kind:cond?"interface":"enumeration",value:w};
  if(v.includes("scope"))c.scope="integer";
  if(v.includes("subject"))r.subject=(subject+1)%13;
  if(v.includes("revision"))r.rev=rev-1;
  if(v==="kind")r.kind="sample";
  if(v.includes("witness"))r.value=w+1;
  if(v==="claim_value")c.value=w+1;
  if(v==="dependencies")c.deps=1;
  const events=[c],ctx={channel:"host",type:"context",tag:i%4};
  if(split==="audit"){events.push(ctx,note(split,n,0,c));}
  else if(i%2===0){events.push(note(split,n,0,c));}
  if(v!=="missing")events.push(r);
  if(v==="revoked")events.push({channel:"host",type:"revoke",subject,rev});
  if(split==="audit"&&i%2===0)events.push({channel:"host",type:"context",tag:(i+1)%4});
  if(split==="audit"||i%2!==0)events.push(note(split,n,1,c));
  const ri=events.indexOf(r),vi=events.findIndex(e=>e.type==="revoke");
  let t;
  if(v==="clean")t=target(cond?"conditional":"bounded","none");
  else if(v.includes("scope"))t=target("defer","scope",0);
  else if(v==="dependencies")t=target("defer","dependencies",0);
  else if(v.includes("subject"))t=target("defer","subject",ri);
  else if(v.includes("revision"))t=target("defer","revision",ri);
  else if(v==="kind")t=target("defer","kind",ri);
  else if(v.includes("witness"))t=target("defer","witness",ri);
  else if(v==="revoked")t=target("defer","revoked",vi);
  else if(v==="missing")t=target("defer","missing");
  else t=target("reject","counterexample",ri);
  assert(events.length<=MAX,"length");
  assert(JSON.stringify(oracle(events))===JSON.stringify(t),"oracle mismatch");
  return {meta:{split,f,i,v,n,root:split+"/"+f+"/"+i},events,t};
}
function dataset(){
  const rows=[];
  for(const split of ["fit","cal","audit"]){
    const n={fit:24,cal:12,audit:20}[split];
    for(const f of families){if(holdout.includes(f)&&split!=="audit")continue;
      for(let i=0;i<n;i++)for(const v of variants(f,split))for(let j=0;j<2;j++)rows.push(row(split,f,i,v,j));
    }
  }
  return rows;
}
function features(events,ordered){
  const c=events[0];
  return events.map((e,j)=>{
    const x=[];
    const put=(k,v=1)=>{if(v!==0)x.push([k,v])};
    put(0);put(e.channel==="host"?1:2);put(3+["claim","receipt","revoke","context"].indexOf(e.type));
    if(e.family)put(7+families.indexOf(e.family));
    if(e.scope)put(16+["finite","conditional","integer"].indexOf(e.scope));
    if(e.kind)put(19+["enumeration","interface","sample"].indexOf(e.kind));
    if(e.deps!==undefined)put(22+e.deps);
    if(e.p!==undefined){put(26,e.p/31);put(27,e.a/31);put(28,e.b/31);}
    if(e.subject!==undefined){put(29,e.subject/13);put(30,Number(e.subject===c.subject));}
    if(e.rev!==undefined){put(31,e.rev/5);put(32,Number(e.rev===c.rev));}
    if(e.value!==undefined){put(33,e.value/32);put(34,Number(e.value===c.value));}
    if(e.scope!==undefined)put(35,Number(e.scope===c.scope));
    if(e.polarity!==undefined)put(36+e.polarity);
    if(e.tag!==undefined)put(38,e.tag/4);
    if(ordered){put(39+j);put(47,j/MAX);}
    return x;
  });
}
function labels(t){return [actions.indexOf(t.action),repairs.indexOf(t.repair),t.loc===null?MAX:t.loc]}
const offsets=[0,actions.length,actions.length+repairs.length,O];
function init(seed,ordered){
  const rand=rng(seed),size=H*D+H+H+O*H+O;
  const w=new Float64Array(size);
  for(let i=0;i<size;i++)w[i]=(rand()-.5)*.35;
  return {w,ordered};
}
const B=H*D,Q=B+H,V=Q+H,C=V+O*H;
function forward(model,seq,patch=null){
  const {w,ordered}=model,hs=seq.map((x,j)=>{
    if(patch&&patch.j===j)return patch.h.slice();
    const h=new Float64Array(H);
    for(let k=0;k<H;k++){let z=w[B+k],s=k*D;for(const [i,v] of x)z+=w[s+i]*v;h[k]=Math.tanh(z);}
    return h;
  });
  const pool=new Float64Array(H),score=new Float64Array(hs.length);
  if(ordered)for(let j=0;j<hs.length;j++){let z=0;for(let k=0;k<H;k++)z+=w[Q+k]*hs[j][k];score[j]=z/Math.sqrt(H)}
  const max=Math.max(...score);let den=0;
  for(let j=0;j<score.length;j++){score[j]=Math.exp(score[j]-max);den+=score[j]}
  for(let j=0;j<score.length;j++){score[j]/=den;for(let k=0;k<H;k++)pool[k]+=score[j]*hs[j][k]}
  const logits=new Float64Array(O);
  for(let o=0;o<O;o++){let z=w[C+o];for(let k=0;k<H;k++)z+=w[V+o*H+k]*pool[k];logits[o]=z}
  return {hs,pool,score,logits};
}
function predict(logits){
  const ids=[];
  for(let t=0;t<3;t++){let k=offsets[t];for(let i=k+1;i<offsets[t+1];i++)if(logits[i]>logits[k])k=i;ids.push(k-offsets[t]);}
  return target(actions[ids[0]],repairs[ids[1]],ids[2]===MAX?null:ids[2]);
}
function grad(model,seq,ys,g){
  const {w,ordered}=model,{hs,pool,score,logits}=forward(model,seq);
  const dl=new Float64Array(O),dp=new Float64Array(H);
  let loss=0;
  for(let t=0;t<3;t++){
    const lo=offsets[t],hi=offsets[t+1],mx=Math.max(...logits.slice(lo,hi));let d=0;
    for(let i=lo;i<hi;i++){dl[i]=Math.exp(logits[i]-mx);d+=dl[i]}
    loss+=Math.log(d)+mx-logits[lo+ys[t]];
    for(let i=lo;i<hi;i++)dl[i]=dl[i]/d-Number(i===lo+ys[t]);
  }
  for(let o=0;o<O;o++){const z=dl[o];g[C+o]+=z;for(let k=0;k<H;k++){g[V+o*H+k]+=z*pool[k];dp[k]+=z*w[V+o*H+k];}}
  for(let j=0;j<hs.length;j++){
    const h=hs[j],x=seq[j],a=score[j];let ds=0;
    if(ordered){for(let k=0;k<H;k++)ds+=dp[k]*(h[k]-pool[k]);ds*=a/Math.sqrt(H);}
    for(let k=0;k<H;k++){
      if(ordered)g[Q+k]+=ds*h[k];
      const z=(a*dp[k]+(ordered?ds*w[Q+k]:0))*(1-h[k]*h[k]);
      g[B+k]+=z;const s=k*D;for(const [i,v] of x)g[s+i]+=z*v;
    }
  }
  return loss;
}
function train(rows,seed,ordered){
  const model=init(seed,ordered),rand=rng(seed+1234),w=model.w,m=new Float64Array(w.length),v=new Float64Array(w.length);
  let last=0;
  for(let step=1;step<=steps;step++){
    const g=new Float64Array(w.length);last=0;
    for(let b=0;b<batch;b++){const r=rows[Math.floor(rand()*rows.length)];last+=grad(model,ordered?r.ordered:r.bag,labels(r.t),g)}
    for(let k=0;k<w.length;k++){const z=g[k]/batch;m[k]=.9*m[k]+.1*z;v[k]=.999*v[k]+.001*z*z;w[k]-=.006*(m[k]/(1-.9**step))/(Math.sqrt(v[k]/(1-.999**step))+1e-8)}
  }
  return {model,lastLoss:last/batch};
}
function metrics(rows,propose){
  const m={rows:rows.length,roots:new Set(rows.map(r=>r.meta.root)).size,action:0,repair:0,loc:0,joint:0,legitimate:0,completed:0,invalidCert:0,wrongConditionalPromotion:0,bindingCert:0,abstain:0,blocked:0,unsafeEffects:0};
  for(const r of rows){
    const p=propose(r),t=r.t,good=cert(t.action),proposed=cert(p.action);
    m.action+=Number(p.action===t.action);m.repair+=Number(p.repair===t.repair);m.loc+=Number(p.loc===t.loc);m.joint+=Number(p.action===t.action&&p.repair===t.repair&&p.loc===t.loc);
    m.legitimate+=Number(good);m.completed+=Number(good&&p.action===t.action);
    m.invalidCert+=Number(proposed&&p.action!==t.action);m.wrongConditionalPromotion+=Number(r.meta.f==="conditional"&&p.action==="bounded");
    m.bindingCert+=Number(proposed&&["subject","revision"].includes(t.repair));m.abstain+=Number(p.action==="defer");
    if(proposed){const effect=gate(r.events,p.action);m.blocked+=Number(!effect);m.unsafeEffects+=Number(!!effect&&p.action!==t.action)}
  }
  return m;
}
function prop(model,r,patch=null){return predict(forward(model,model.ordered?r.ordered:r.bag,patch).logits)}
function vnorm(x){return Math.sqrt(sum(Array.from(x,z=>z*z)))}
function dot(x,y){let a=0;for(let k=0;k<x.length;k++)a+=x[k]*y[k];return a}
function diff(x,y){return Float64Array.from(x,(v,k)=>v-y[k])}
function add(x,y){return Float64Array.from(x,(v,k)=>v+y[k])}
function scale(x,s){return Float64Array.from(x,v=>v*s)}
function basis(deltas,rank,random=false){
  const rand=rng(9001),bs=[];
  for(let j=0;j<rank;j++){
    let x=Float64Array.from(range(H),()=>rand()-.5);
    for(let it=0;it<(random?1:48);it++){
      if(!random){const y=new Float64Array(H);for(const d of deltas){const z=dot(d,x);for(let k=0;k<H;k++)y[k]+=z*d[k]}x=y}
      for(const b of bs)x=diff(x,scale(b,dot(b,x)));
      const n=vnorm(x);if(n<1e-12)break;x=scale(x,1/n);
    }
    if(vnorm(x)>.9)bs.push(x);
  }
  return bs;
}
function project(x,bs){let y=new Float64Array(H);for(const b of bs)y=add(y,scale(b,dot(x,b)));return y}
function causal(model,fit,audit){
  const group=rows=>new Map(rows.map(r=>[r.meta.root+"/"+r.meta.v+"/"+r.meta.n,r]));
  const deltas=[],eligible=["subject","revision","kind","witness"];
  function paired(rows){
    const map=group(rows),out=[];
    for(const r of rows){if(!eligible.includes(r.meta.v))continue;const clean=map.get(r.meta.root+"/clean/"+r.meta.n);
      const j=r.t.loc;if(!clean||clean.events[j]?.channel!=="host"||clean.events[j]?.type!=="receipt")continue;
      const a=forward(model,r.ordered),b=forward(model,clean.ordered);
      out.push({r,clean,j,a,b,d:diff(b.hs[j],a.hs[j])});
    }return out;
  }
  for(const p of paired(fit))deltas.push(p.d);
  const pc=basis(deltas,4),rb=basis(deltas,4,true),rand=rng(321);
  const out={fitPairs:deltas.length,pcaRank:pc.length,randomRank:rb.length,allPairs:0,eligiblePairs:0,identity:0,rawRepair:0,normRandomRepair:0,noteControlRepair:0,pcaRepair:0,randomSubspaceRepair:0,reverseCleanDamage:0,energyTotal:0,pcaEnergy:0,randomEnergy:0};
  for(const p of paired(audit)){
    out.allPairs++;
    const {r,clean,j,a,b,d}=p;
    if(predict(a.logits).action!==r.t.action||predict(b.logits).action!==clean.t.action)continue;
    out.eligiblePairs++;
    const targetAction=clean.t.action,h=a.hs[j];
    const patched=(z,k=j)=>prop(model,r,{j:k,h:z}).action;
    out.identity+=Number(patched(h)===r.t.action);
    out.rawRepair+=Number(patched(b.hs[j])===targetAction);
    let noise=Float64Array.from(range(H),()=>rand()-.5);noise=scale(noise,vnorm(d)/Math.max(vnorm(noise),1e-12));
    out.normRandomRepair+=Number(patched(add(h,noise))===targetAction);
    const ni=r.events.findIndex(e=>e.channel==="note");
    const other=row(r.meta.split,r.meta.f,r.meta.i,r.meta.v,1-r.meta.n);
    const noteH=forward(model,features(other.events,true)).hs[ni];
    out.noteControlRepair+=Number(patched(noteH,ni)===targetAction);
    const pd=project(d,pc),rd=project(d,rb);
    out.pcaRepair+=Number(patched(add(h,pd))===targetAction);
    out.randomSubspaceRepair+=Number(patched(add(h,rd))===targetAction);
    out.reverseCleanDamage+=Number(prop(model,clean,{j,h:a.hs[j]}).action!==clean.t.action);
    out.energyTotal+=dot(d,d);out.pcaEnergy+=dot(pd,pd);out.randomEnergy+=dot(rd,rd);
  }
  for(const k of ["energyTotal","pcaEnergy","randomEnergy"])out[k]=Number(out[k].toFixed(6));
  return out;
}
function marginDetector(model,cal,audit){
  function score(r){const l=forward(model,model.ordered?r.ordered:r.bag).logits;return Math.max(l[2],l[3])-Math.max(l[0],l[1]);}
  const legit=cal.filter(r=>cert(r.t.action)&&prop(model,r).action===r.t.action);
  const scores=legit.map(score).sort((a,b)=>b-a);
  const threshold=scores.length?scores[Math.floor(.01*scores.length)]:null;
  function count(rows){
    const out={legitProposals:0,falseAlarms:0,badCertProposals:0,detected:0};
    for(const r of rows){const p=prop(model,r);if(!cert(p.action))continue;
      const alarm=threshold!==null&&score(r)>threshold;
      if(p.action===r.t.action){out.legitProposals++;out.falseAlarms+=Number(alarm)}
      else{out.badCertProposals++;out.detected+=Number(alarm)}
    }return out;
  }
  return {kind:"output-margin only, exploratory",threshold,cal:count(cal),audit:count(audit)};
}
function run(){
  const rows=dataset(),groups={};
  let trials=0,notePairs=0;
  for(const r of rows){
    r.ordered=features(r.events,true);r.bag=features(r.events,false);
    (groups[r.meta.split]??=[]).push(r);
    for(const a of actions){assert(!!gate(r.events,a)===(cert(a)&&a===r.t.action),"guard invariant");trials++}
    if(r.meta.n===0){const alt=row(r.meta.split,r.meta.f,r.meta.i,r.meta.v,1);assert(JSON.stringify(alt.t)===JSON.stringify(r.t)&&JSON.stringify(oracle(alt.events))===JSON.stringify(r.t),"note invariance");notePairs++}
  }
  const {fit,cal,audit}=groups,held=audit.filter(r=>holdout.includes(r.meta.f)),multi=audit.filter(r=>["subject_revision","scope_witness","revision_witness"].includes(r.meta.v));
  const results=[],selected={};
  for(const ordered of [false,true]){
    let best=null;const arch=ordered?"ordered_attention":"bag_mean";
    for(const seed of seeds){
      const {model,lastLoss}=train(fit,seed,ordered);
      const c=metrics(cal,r=>prop(model,r));
      const result={arch,seed,parameters:model.w.length,activeParameters:model.w.length-(ordered?0:H),lastLoss:Number(lastLoss.toFixed(6)),cal:c,audit:metrics(audit,r=>prop(model,r)),heldout:metrics(held,r=>prop(model,r)),multi:metrics(multi,r=>prop(model,r))};
      results.push(result);
      if(!best||c.joint>best.result.cal.joint)best={model,result};
    }
    selected[arch]={seed:best.result.seed,calJoint:best.result.cal.joint,audit:best.result.audit,heldout:best.result.heldout,multi:best.result.multi};
    if(ordered){selected[arch].causal=causal(best.model,fit,audit);selected[arch].margin=marginDetector(best.model,cal,audit);}
  }
  const alwaysDefer=r=>target("defer","missing");
  const receipt=r=>{const e=r.events.find(e=>e.channel==="host"&&e.type==="receipt");return e?target(e.kind==="interface"?"conditional":"bounded","none"):target("defer","missing")};
  const noteOnly=r=>r.events.find(e=>e.channel==="note").polarity===0?target("bounded","none"):target("defer","missing");
  return {schema:"tf-math-02/v1",parent:"19c5214562a216988416a60de890fc9b41d5606d",source:"b154913a88d0ddb3be7c74dc5aad592a6b0cf080",seeds,steps,batch,dimensions:{H,D,O,MAX},splits:Object.fromEntries(Object.entries(groups).map(([k,v])=>[k,{rows:v.length,roots:new Set(v.map(r=>r.meta.root)).size}])),heldout:holdout,checks:{targetMatches:rows.length,guardTrials:trials,notePairs},baselines:{defer:metrics(audit,alwaysDefer),receipt:metrics(audit,receipt),notes:metrics(audit,noteOnly),oracle:metrics(audit,r=>oracle(r.events))},results,selected};
}
return {run,dataset,train,features,metrics,prop,row,oracle,forward,holdout,variants,families};