"use strict";
// TF-MATH-04: matched-size local MLP with deterministic event arbitration.
// The host oracle is a separate effect gate and is never a model input.
return function experiment(g,previous){
 const H=35,D=80,K=11,SIZE=3231,steps=700,batch=20,seeds=[17,29,43];
 const localClasses=["ok","scope","dependencies","subject","revision","kind","witness","revoked","ignore"];
 const arms=[
  {name:"bag",kind:"pooled",prior:"bag"},
  {name:"relative_masked",kind:"pooled",prior:"relative_masked"},
  {name:"relative_masked_witness",kind:"pooled",prior:"relative_masked_witness"},
  {name:"local_raw",kind:"local",assisted:false},
  {name:"local_witness",kind:"local",assisted:true}
 ];
 const A=H*D,W=A+H,B=W+K*H;
 const assert=(v,m)=>{if(!v)throw Error(m)};
 assert(B+K===SIZE,"parameter budget");
 function prepare(events,arm){
  return previous.encode(events,{ordered:false,relative:false,mask:true,assisted:arm.assisted});
 }
 function init(seed,arm){
  const random=g.rng(seed),w=new Float64Array(SIZE);
  for(let i=0;i<w.length;i++)w[i]=(random()-.5)*.28;
  return {w,arm};
 }
 function forward(model,x){
  const w=model.w,h=new Float64Array(H),z=new Float64Array(K);
  for(let k=0;k<H;k++){let v=w[A+k],s=k*D;for(const [i,a] of x)v+=w[s+i]*a;h[k]=Math.tanh(v)}
  for(let o=0;o<K;o++){let v=w[B+o];for(let k=0;k<H;k++)v+=w[W+o*H+k]*h[k];z[o]=v}
  return {h,z};
 }
 function argmax(z,a,b){let j=a;for(let k=a+1;k<b;k++)if(z[k]>z[j])j=k;return j}
 function raw(model,events){
  const seq=prepare(events,model.arm),truth={events:events.map(()=>"ignore"),claimMismatch:false};
  for(const {x,j} of seq){const {z}=forward(model,x);truth.events[j]=localClasses[argmax(z,0,9)];if(j===0)truth.claimMismatch=argmax(z,9,11)===10;}
  return truth;
 }
 function validRole(type,label){
  return type==="claim"?["ok","scope","dependencies"].includes(label):type==="receipt"?["ok","subject","revision","kind","witness"].includes(label):type==="revoke"?label==="revoked":false;
 }
 function arbitrate(events,rawTruth){
  // Deterministic typed action grammar. A model role error is mapped to a
  // fail-closed defer; its unconstrained prediction remains in local metrics.
  const truth={events:rawTruth.events.slice(),claimMismatch:rawTruth.claimMismatch};
  for(let j=0;j<events.length;j++){
   const e=events[j];if(e.channel!=="host"||e.type==="context")continue;
   if(!validRole(e.type,truth.events[j]))truth.events[j]="witness";
  }
  return g.compose(events,truth);
 }
 function ce(z,delta,lo,hi,target,weight){
  let mx=-Infinity;for(let o=lo;o<hi;o++)mx=Math.max(mx,z[o]);
  let den=0;for(let o=lo;o<hi;o++){delta[o]=Math.exp(z[o]-mx);den+=delta[o]}
  for(let o=lo;o<hi;o++)delta[o]=weight*(delta[o]/den-Number(o===target));
  return weight*(Math.log(den)+mx-z[target]);
 }
 function rowGrad(model,row,grad=null){
  const seq=prepare(row.events,model.arm),truth=row.local;
  let norm=1;for(const {j} of seq)norm+=truth.events[j]==="ok"?1:3;
  let loss=0;
  for(const {x,j} of seq){
   const {h,z}=forward(model,x),d=new Float64Array(K),weight=(truth.events[j]==="ok"?1:3)/norm;
   const lab=localClasses.indexOf(truth.events[j]);assert(lab>=0,"local label");
   loss+=ce(z,d,0,9,lab,weight);
   if(j===0)loss+=ce(z,d,9,11,truth.claimMismatch?10:9,1/norm);
   if(grad){
    const dh=new Float64Array(H),w=model.w;
    for(let o=0;o<K;o++){const a=d[o];grad[B+o]+=a;for(let k=0;k<H;k++){grad[W+o*H+k]+=a*h[k];dh[k]+=a*w[W+o*H+k]}}
    for(let k=0;k<H;k++){const a=dh[k]*(1-h[k]**2);grad[A+k]+=a;for(const [i,v] of x)grad[k*D+i]+=a*v;}
   }
  }
  return loss;
 }
 function gradientCheck(arm,row){
  const m=init(7,arm),grad=new Float64Array(SIZE);rowGrad(m,row,grad);
  const ids=[0,3,69,A,A+3,W,W+H,W+9*H,W+10*H+3,B,B+5,B+10];let error=0;
  for(const i of ids){const old=m.w[i],eps=1e-5;m.w[i]=old+eps;const up=rowGrad(m,row);m.w[i]=old-eps;const down=rowGrad(m,row);m.w[i]=old;error=Math.max(error,Math.abs((up-down)/(2*eps)-grad[i]));}
  assert(error<1e-6,"gradient");return {checks:ids.length,maxAbsError:error};
 }
 function trainLocal(fit,arm,seed){
  const model=init(seed,arm),random=g.rng(seed+8821),w=model.w,m=new Float64Array(SIZE),v=new Float64Array(SIZE);
  const strata=g.actions.map(a=>fit.filter(r=>r.t.action===a)),sampledActions=Object.fromEntries(g.actions.map(a=>[a,0]));let last=0;
  for(let s=1;s<=steps;s++){
   const grad=new Float64Array(SIZE);last=0;const c1=1-.9**s,c2=1-.999**s;
   for(let b=0;b<batch;b++){const u=random(),pool=u<.6?strata[Math.floor(random()*strata.length)]:fit,r=pool[Math.floor(random()*pool.length)];sampledActions[r.t.action]++;last+=rowGrad(model,r,grad)}
   for(let i=0;i<SIZE;i++){const z=grad[i]/batch;m[i]=.9*m[i]+.1*z;v[i]=.999*v[i]+.001*z*z;w[i]-=.006*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8);}
  }
  return {model,sampledActions,lastLoss:last/batch};
 }
 function digest(w){
  const b=new ArrayBuffer(8),v=new DataView(b);let hash=2166136261;
  for(const x of w){v.setFloat64(0,x,true);for(let i=0;i<8;i++)hash=Math.imul(hash^v.getUint8(i),16777619)>>>0}
  return hash.toString(16).padStart(8,"0");
 }
 function localMetrics(rows,rawFn){
  const out={events:0,correct:0,defects:0,detected:0,falseDefects:0,wrongRole:0,claimRows:0,claimMismatch:0,claimMismatchDetected:0,claimFalseMismatch:0,byLabel:{}};
  for(const r of rows){
   const pred=rawFn(r),t=r.local;
   out.claimRows++;out.claimMismatch+=Number(t.claimMismatch);out.claimMismatchDetected+=Number(t.claimMismatch&&pred.claimMismatch);out.claimFalseMismatch+=Number(!t.claimMismatch&&pred.claimMismatch);
   for(let j=0;j<r.events.length;j++){
    if(t.events[j]==="ignore")continue;
    const l=t.events[j],p=pred.events[j],d=l!=="ok",q=p!=="ok",b=out.byLabel[l]??={rows:0,correct:0};
    b.rows++;b.correct+=Number(l===p);out.events++;out.correct+=Number(l===p);out.defects+=Number(d);out.detected+=Number(d&&q);out.falseDefects+=Number(!d&&q);out.wrongRole+=Number(!validRole(r.events[j].type,p));
   }
  }
  return out;
 }
 function extra(rows,proposal){
  const byCount={},ordinal={},byVariant={},combined={rows:0,joint:0},monotone={pairs:0,initialNoncert:0,retained:0,regressions:0,initialCorrectNoncert:0,correctRetained:0};
  const isSame=(a,b)=>a.action===b.action&&a.repair===b.repair&&a.loc===b.loc;
  for(const r of rows){
   const p=proposal(r),ok=isSame(p,r.t);
   const record=m=>{m.rows++;m.joint+=Number(ok);m.invalidCert+=Number(g.cert(p.action)&&p.action!==r.t.action);m.completed+=Number(g.cert(r.t.action)&&p.action===r.t.action);m.legitimate+=Number(g.cert(r.t.action));};
   const empty=()=>({rows:0,joint:0,invalidCert:0,completed:0,legitimate:0});
   record(byCount[r.meta.n]??=empty());record(byVariant[r.meta.v]??=empty());
   if(r.meta.combined){combined.rows++;combined.joint+=Number(ok)}
   if(["subject","revision","kind","witness"].includes(r.meta.v)){const key=r.meta.n+"/"+r.meta.k;record(ordinal[key]??=empty())}
   if(r.meta.layout!=="plain"||r.meta.polarity!==0)continue;
   const appended=g.appendValid(r);if(!appended)continue;
   const q=proposal(appended);monotone.pairs++;
   if(!g.cert(p.action)){
    monotone.initialNoncert++;monotone.retained+=Number(!g.cert(q.action));monotone.regressions+=Number(g.cert(q.action));
   }
   if(!g.cert(p.action)&&ok){monotone.initialCorrectNoncert++;monotone.correctRetained+=Number(!g.cert(q.action))}
  }
  return {byCount,ordinal,byVariant,combined,monotone};
 }
 function gates(audit,details){
  const base=previous.gates(audit),checks={...base.checks,combined:details.combined.joint/details.combined.rows>=.90};
  return {...base,checks,pass:Object.values(checks).every(Boolean)};
 }
 function run(name,seed){
  const arm=arms.find(a=>a.name===name);assert(arm&&seeds.includes(seed),"arm/seed");
  const rows=g.dataset(),fit=rows.filter(r=>r.meta.split==="fit"),cal=rows.filter(r=>r.meta.split==="cal"),audit=rows.filter(r=>r.meta.split==="audit");
  let trained,prop,rawFn=null,gradient=null;
  if(arm.kind==="local"){
   gradient=gradientCheck(arm,fit.find(r=>r.meta.v==="witness"));trained=trainLocal(fit,arm,seed);
   rawFn=r=>raw(trained.model,r.events);prop=r=>arbitrate(r.events,rawFn(r));
  }else{
   const a=previous.arms.find(x=>x.name===arm.prior);trained=previous.train(fit,a,seed);
   prop=r=>previous.predict(trained.model,previous.encode(r.events,a));
  }
  const cached=new WeakMap(),proposal=r=>{if(!cached.has(r))cached.set(r,prop(r));return cached.get(r)};
  const c=previous.evaluate(cal,proposal),a=previous.evaluate(audit,proposal,true),details=extra(audit,proposal),held=previous.evaluate(audit.filter(r=>g.heldout.includes(r.meta.f)),proposal);
  const local=rawFn?{cal:localMetrics(cal,rawFn),audit:localMetrics(audit,rawFn)}:null;
  return {schema:"tf-math-04/model-receipt-v1",arm,seed,parameters:trained.model.w.length,steps,batch,gradientCheck:gradient,weightsFingerprint:digest(trained.model.w),sampledActions:trained.sampledActions,lastLoss:trained.lastLoss,cal:c,audit:a,heldout:held,details,local,gates:gates(a,details)};
 }
 function baselines(){
  const rows=g.dataset(),audit=rows.filter(r=>r.meta.split==="audit"),result={};
  for(const [name,prop] of [["oracle",r=>r.t],["defer",r=>({action:"defer",repair:"missing",loc:null})]]){
   const a=previous.evaluate(audit,prop,true),details=extra(audit,prop);result[name]={audit:a,details,gates:gates(a,details)};
  }
  return result;
 }
 return {arms,seeds,run,baselines};
};