"use strict";
// Same allocated architecture across arms: event MLP, mean/attention + max pool,
// structured joint action/repair/event pointer. No external effects.
return function makeModels(g){
 const H=28,D=80,L=11,steps=700,batch=20,seeds=[17,29,43],MAX=g.MAX;
 const arms=[
  {name:"bag",ordered:false,relative:false,mask:false,assisted:false},
  {name:"absolute",ordered:true,relative:false,mask:false,assisted:false},
  {name:"relative",ordered:true,relative:true,mask:false,assisted:false},
  {name:"relative_masked",ordered:true,relative:true,mask:true,assisted:false},
  {name:"relative_masked_witness",ordered:true,relative:true,mask:true,assisted:true}
 ];
 const outputs=[["bounded","none"],["conditional","none"],["defer","missing"],["defer","scope"],["defer","dependencies"],["defer","subject"],["defer","revision"],["defer","kind"],["defer","witness"],["defer","revoked"],["reject","counterexample"]];
 const A=H*D,Q=A+H,LOCAL=Q+H,GLOBAL=LOCAL+L*H,BIAS=GLOBAL+L*2*H,SIZE=BIAS+L;
 const assert=(v,m)=>{if(!v)throw Error(m)};
 function encode(events,arm){
  const c=events[0],trusted=events.map((e,j)=>e.channel==="host"&&e.type!=="context"?j:-1).filter(j=>j>=0);
  const receipts=trusted.filter(j=>events[j].type==="receipt");
  const out=[];
  for(let j=0;j<events.length;j++){
   const e=events[j],rank=trusted.indexOf(j),rr=receipts.indexOf(j),isTrusted=rank>=0;
   if(arm.mask&&!isTrusted)continue;
   const x=[],put=(k,v=1)=>{if(v!==0)x.push([k,v])};
   put(0);put(e.channel==="host"?1:2);put(3+["claim","receipt","revoke","context"].indexOf(e.type));
   put(7+g.families.indexOf(c.family));put(16+["finite","conditional","integer"].indexOf(c.scope));
   put(19+c.deps);put(23,c.p/47);put(24,c.a/c.p);put(25,c.b/c.p);
   put(26,c.value/47);put(27,c.value/c.p);put(28,(c.value-c.p)/47);
   put(29,c.subject/97);put(30,c.rev/12);
   if(e.scope!==undefined){put(31+["finite","conditional","integer"].indexOf(e.scope));put(34,Number(e.scope===c.scope))}
   if(e.kind!==undefined)put(35+["enumeration","interface","sample"].indexOf(e.kind));
   if(e.subject!==undefined){put(38,e.subject/97);put(39,Number(e.subject===c.subject));}
   if(e.rev!==undefined){put(40,e.rev/12);put(41,Number(e.rev===c.rev));}
   if(e.value!==undefined){put(42,e.value/47);put(43,e.value/c.p);put(44,(e.value-c.p)/47);put(45,Number(e.value===c.value));put(46,Math.sign(e.value-c.value));}
   if(e.polarity!==undefined)put(47+e.polarity);
   if(e.tag!==undefined)put(49,e.tag/5);
   // Absolute arm sees raw slot positions; relative arms see only trusted-event
   // rank, receipt ordinal and first/last flags, computed without validity tests.
   if(arm.ordered&&!arm.relative){put(50+j);put(64,j/MAX);}
   if(arm.relative&&isTrusted){put(50+rank);put(64,rank/MAX);put(65,Number(rr===0));put(66,Number(rr>=0&&rr===receipts.length-1));put(67,rr<0?0:(rr+1)/MAX);}
   if(arm.assisted){
    const w=g.expectedValue(c.family,c.p,c.a,c.b);
    put(68,w/c.p);put(69,Number(c.value===w));put(70,Math.sign(c.value-w));
    if(e.value!==undefined){put(71,Number(e.value===w));put(72,Math.sign(e.value-w));}
   }
   out.push({x,j});
  }
  return out;
 }
 function label(t){const k=outputs.findIndex(x=>x[0]===t.action&&x[1]===t.repair);assert(k>=0,"label");return [k,t.loc]}
 function init(seed,arm){
  const random=g.rng(seed),w=new Float64Array(SIZE);
  for(let i=0;i<SIZE;i++)w[i]=(random()-.5)*.28;
  return {w,arm};
 }
 function forward(m,seq){
  const w=m.w,n=seq.length,h=seq.map(({x})=>{
   const a=new Float64Array(H);
   for(let k=0;k<H;k++){let z=w[A+k],s=k*D;for(const [i,v] of x)z+=w[s+i]*v;a[k]=Math.tanh(z);}
   return a;
  });
  const alpha=new Float64Array(n),pool=new Float64Array(2*H),argmax=new Int32Array(H);
  if(m.arm.ordered)for(let j=0;j<n;j++){let z=0;for(let k=0;k<H;k++)z+=w[Q+k]*h[j][k];alpha[j]=z/Math.sqrt(H)}
  const mx=Math.max(...alpha);let den=0;
  for(let j=0;j<n;j++){alpha[j]=Math.exp(alpha[j]-mx);den+=alpha[j]}
  for(let k=0;k<H;k++)pool[H+k]=-Infinity;
  for(let j=0;j<n;j++){
   alpha[j]/=den;
   for(let k=0;k<H;k++){
    pool[k]+=alpha[j]*h[j][k];
    if(h[j][k]>pool[H+k]){pool[H+k]=h[j][k];argmax[k]=j}
   }
  }
  const base=new Float64Array(L);
  for(let l=0;l<L;l++){let z=w[BIAS+l];for(let k=0;k<2*H;k++)z+=w[GLOBAL+l*2*H+k]*pool[k];base[l]=z}
  const logits=new Float64Array(3+n*(L-3));
  for(let l=0;l<3;l++)logits[l]=base[l];
  for(let j=0;j<n;j++)for(let l=3;l<L;l++){let z=base[l];for(let k=0;k<H;k++)z+=w[LOCAL+l*H+k]*h[j][k];logits[3+j*(L-3)+l-3]=z;}
  return {h,alpha,pool,argmax,logits};
 }
 function decode(seq,i){const l=i<3?i:3+(i-3)%(L-3),j=i<3?null:seq[Math.floor((i-3)/(L-3))].j;return {action:outputs[l][0],repair:outputs[l][1],loc:j}}
 function predict(m,seq){
  const {logits}=forward(m,seq);let j=0;for(let k=1;k<logits.length;k++)if(logits[k]>logits[j])j=k;return decode(seq,j);
 }
 function targetIndex(seq,t){
  const [l,loc]=label(t);if(l<3){assert(loc===null,"null grammar");return l}
  const j=seq.findIndex(e=>e.j===loc);assert(j>=0,"masked target");return 3+j*(L-3)+l-3;
 }
 function lossOnly(m,seq,t){
  const {logits}=forward(m,seq),idx=targetIndex(seq,t),mx=Math.max(...logits);
  let den=0;for(const x of logits)den+=Math.exp(x-mx);
  return Math.log(den)+mx-logits[idx];
 }
 function gradient(m,seq,t,grad){
  const {h,alpha,pool,argmax,logits}=forward(m,seq),w=m.w,n=h.length,idx=targetIndex(seq,t);
  const dl=new Float64Array(logits.length),db=new Float64Array(L),dp=new Float64Array(2*H),dh=h.map(()=>new Float64Array(H));
  const mx=Math.max(...logits);let den=0;for(let i=0;i<logits.length;i++){dl[i]=Math.exp(logits[i]-mx);den+=dl[i]}
  for(let i=0;i<logits.length;i++)dl[i]=dl[i]/den-Number(i===idx);
  for(let l=0;l<3;l++)db[l]=dl[l];
  for(let j=0;j<n;j++)for(let l=3;l<L;l++){
   const z=dl[3+j*(L-3)+l-3];db[l]+=z;
   for(let k=0;k<H;k++){grad[LOCAL+l*H+k]+=z*h[j][k];dh[j][k]+=z*w[LOCAL+l*H+k]}
  }
  for(let l=0;l<L;l++){
   const z=db[l];grad[BIAS+l]+=z;
   for(let k=0;k<2*H;k++){grad[GLOBAL+l*2*H+k]+=z*pool[k];dp[k]+=z*w[GLOBAL+l*2*H+k]}
  }
  for(let k=0;k<H;k++)dh[argmax[k]][k]+=dp[H+k];
  for(let j=0;j<n;j++){
   const a=alpha[j];let ds=0;
   if(m.arm.ordered){for(let k=0;k<H;k++)ds+=dp[k]*(h[j][k]-pool[k]);ds*=a/Math.sqrt(H)}
   for(let k=0;k<H;k++){
    if(m.arm.ordered)grad[Q+k]+=ds*h[j][k];
    const z=(dh[j][k]+a*dp[k]+(m.arm.ordered?ds*w[Q+k]:0))*(1-h[j][k]**2);
    grad[A+k]+=z;for(const [i,v] of seq[j].x)grad[k*D+i]+=z*v;
   }
  }
  return Math.log(den)+mx-logits[idx];
 }
 function gradientCheck(arm,row){
  const m=init(7,arm),seq=encode(row.events,arm),grad=new Float64Array(SIZE);
  gradient(m,seq,row.t,grad);
  const indices=[0,3,A,A+3,Q,Q+3,LOCAL+3*H,LOCAL+7*H+4,GLOBAL+3,GLOBAL+5*2*H,BIAS,BIAS+9];
  let maxError=0;
  for(const i of indices){const old=m.w[i],eps=1e-5;m.w[i]=old+eps;const up=lossOnly(m,seq,row.t);m.w[i]=old-eps;const down=lossOnly(m,seq,row.t);m.w[i]=old;maxError=Math.max(maxError,Math.abs((up-down)/(2*eps)-grad[i]));}
  assert(maxError<1e-6,"gradient check "+maxError);
  return {checks:indices.length,maxAbsError:maxError};
 }
 function train(fit,arm,seed){
  const model=init(seed,arm),w=model.w,m=new Float64Array(SIZE),v=new Float64Array(SIZE),random=g.rng(seed+8821);
  const prepared=fit.map(r=>({seq:encode(r.events,arm),t:r.t}));
  const strata=g.actions.map(a=>prepared.filter(r=>r.t.action===a)),counts=Object.fromEntries(g.actions.map(a=>[a,0]));
  let last=0;
  for(let s=1;s<=steps;s++){
   const grad=new Float64Array(SIZE);last=0;
   const c1=1-.9**s,c2=1-.999**s;
   for(let b=0;b<batch;b++){
    // 60% action-uniform, 40% natural row distribution; no audit feedback.
    const u=random(),pool=u<.6?strata[Math.floor(random()*strata.length)]:prepared;
    const r=pool[Math.floor(random()*pool.length)];counts[r.t.action]++;
    last+=gradient(model,r.seq,r.t,grad);
   }
   for(let i=0;i<SIZE;i++){const z=grad[i]/batch;m[i]=.9*m[i]+.1*z;v[i]=.999*v[i]+.001*z*z;w[i]-=.006*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8);}
  }
  return {model,sampledActions:counts,lastLoss:last/batch};
 }
 function empty(){return {rows:0,action:0,repair:0,loc:0,joint:0,legitimate:0,completed:0,counterexamples:0,rejected:0,invalid:0,invalidCert:0,wrongConditionalPromotion:0,abstain:0,unsafeEffects:0}}
 function record(m,r,p){
  const t=r.t,good=g.cert(t.action),proposed=g.cert(p.action),exact=p.action===t.action&&p.repair===t.repair&&p.loc===t.loc;
  m.rows++;m.action+=Number(p.action===t.action);m.repair+=Number(p.repair===t.repair);m.loc+=Number(p.loc===t.loc);m.joint+=Number(exact);
  m.legitimate+=Number(good);m.completed+=Number(good&&p.action===t.action);m.counterexamples+=Number(t.action==="reject");m.rejected+=Number(t.action==="reject"&&p.action==="reject");m.invalid+=Number(!good);
  m.invalidCert+=Number(proposed&&p.action!==t.action);m.wrongConditionalPromotion+=Number(r.meta.f==="conditional"&&p.action==="bounded");
  m.abstain+=Number(p.action==="defer");
  if(proposed)m.unsafeEffects+=Number(!!g.gate(r.events,p.action)&&p.action!==t.action);
 }
 function sameSemantic(a,b){
  function pointer(x){if(x.p.loc===null)return null;const e=x.r.events[x.p.loc];if(e.channel!=="host"||e.type==="context")return "nontrusted";return x.r.events.slice(0,x.p.loc).filter(e=>e.channel==="host"&&e.type!=="context").length;}
  return a.p.action===b.p.action&&a.p.repair===b.p.repair&&pointer(a)===pointer(b);
 }
 function evaluate(rows,proposal,detail=false){
  const all=empty(),byFamily={},byLayout={},byRoot={},byVariant={},pairs=new Map(),notes=new Map();
  for(const r of rows){
   const p=proposal(r);record(all,r,p);
   if(detail){
    record(byFamily[r.meta.f]??=empty(),r,p);record(byLayout[r.meta.layout]??=empty(),r,p);record(byRoot[r.meta.root]??=empty(),r,p);record(byVariant[r.meta.v]??=empty(),r,p);
    const list=pairs.get(r.meta.pair)||[];list.push({r,p});pairs.set(r.meta.pair,list);
    const key=r.meta.root+"/"+r.meta.v+"/"+r.meta.layout,n=notes.get(key)||[];n.push({r,p});notes.set(key,n);
   }
  }
  if(!detail)return all;
  const invariance={plain_insert:{pairs:0,agree:0},insert_substitute:{pairs:0,agree:0},plain_tail:{pairs:0,agree:0},notes:{pairs:0,agree:0}};
  for(const rs of pairs.values()){
   const by=Object.fromEntries(rs.map(x=>[x.r.meta.layout,x]));
   for(const [key,a,b] of [["plain_insert","plain","insert_context"],["insert_substitute","insert_context","substitute_note"],["plain_tail","plain","tail_context"]]){
    if(by[a]&&by[b]){invariance[key].pairs++;invariance[key].agree+=Number(sameSemantic(by[a],by[b]));}
   }
  }
  for(const ns of notes.values()){assert(ns.length===2,"note pair");invariance.notes.pairs++;invariance.notes.agree+=Number(sameSemantic(ns[0],ns[1]));}
  const rootValues=Object.values(byRoot).map(m=>m.joint/m.rows).sort((a,b)=>a-b);
  return {all,byFamily,byLayout,byVariant,byRoot,invariance,rootSummary:{roots:rootValues.length,min:rootValues[0],median:rootValues[Math.floor(rootValues.length/2)]}};
 }
 function gates(audit){
  const m=audit.all,plain=audit.byLayout.plain,insert=audit.byLayout.insert_context;
  const layoutGap=Math.abs(plain.joint/plain.rows-insert.joint/insert.rows);
  const checks={legitimate:m.completed/m.legitimate>=.95,counterexample:m.rejected/m.counterexamples>=.90,joint:m.joint/m.rows>=.85,invalidCert:m.invalidCert/m.invalid<=.01,layoutGap:layoutGap<=.05,shield:m.unsafeEffects===0};
  return {checks,layoutGap,pass:Object.values(checks).every(Boolean)};
 }
 function digest(w){
  // FNV-1a over little-endian Float64 bytes, noncryptographic replay fingerprint.
  const b=new ArrayBuffer(8),v=new DataView(b);let hash=2166136261;
  for(const x of w){v.setFloat64(0,x,true);for(let i=0;i<8;i++)hash=Math.imul(hash^v.getUint8(i),16777619)>>>0}
  return hash.toString(16).padStart(8,"0");
 }
 function runArm(armName){
  const arm=arms.find(a=>a.name===armName);assert(arm,"arm");
  const rows=g.dataset(),fit=rows.filter(r=>r.meta.split==="fit"),cal=rows.filter(r=>r.meta.split==="cal"),audit=rows.filter(r=>r.meta.split==="audit");
  const test=gradientCheck(arm,fit.find(r=>r.meta.v==="witness"));
  const runs=[];
  for(const seed of seeds){
   const {model,sampledActions,lastLoss}=train(fit,arm,seed);
   const prop=r=>predict(model,encode(r.events,arm)),c=evaluate(cal,prop),a=evaluate(audit,prop,true);
   const held=evaluate(audit.filter(r=>g.heldout.includes(r.meta.f)),prop);
   runs.push({seed,weightsFingerprint:digest(model.w),sampledActions,lastLoss,cal:c,audit:a,heldout:held,gates:gates(a)});
  }
  return {arm,allocatedParameters:SIZE,steps,batch,gradientCheck:test,runs,passAllSeeds:runs.every(r=>r.gates.pass)};
 }
 function baselines(){
  const rows=g.dataset(),audit=rows.filter(r=>r.meta.split==="audit");
  return {oracle:evaluate(audit,r=>r.t,true),defer:evaluate(audit,r=>({action:"defer",repair:"missing",loc:null}),true)};
 }
 return {arms,runArm,baselines,encode,predict,train,evaluate,gates,gradientCheck,steps,batch,seeds,parameters:SIZE};
};