"use strict";
// Exploratory post-audit multi-label decomposition. Frozen gym unchanged.
return function multilabel(g,previous){
 const H=35,D=80,K=11,SIZE=3231,steps=700,batch=20;
 const names=["scope","dependencies","subject","revision","kind","witness","revoked","claimMismatch"];
 const A=H*D,W=A+H,B=W+K*H,assert=(v,m)=>{if(!v)throw Error(m)};
 assert(B+K===SIZE,"parameter count");
 const active={claim:[0,1,7],receipt:[2,3,4,5],revoke:[6]};
 function bits(events){
  const c=events[0],cond=c.family==="conditional",scope=cond?"conditional":"finite",kind=cond?"interface":"enumeration",w=g.expectedValue(c.family,c.p,c.a,c.b);
  return events.map(e=>{
   if(e.channel!=="host"||e.type==="context")return null;
   const t=new Array(8).fill(0);
   if(e.type==="claim"){t[0]=Number(c.scope!==scope);t[1]=Number(c.deps!==(cond?3:0));t[7]=Number(c.value!==w)}
   if(e.type==="receipt"){t[2]=Number(e.subject!==c.subject);t[3]=Number(e.rev!==c.rev);t[4]=Number(e.kind!==kind||e.scope!==scope);t[5]=Number(e.value!==w)}
   if(e.type==="revoke")t[6]=1;
   return t;
  });
 }
 function collapse(events,p){
  const truth={claimMismatch:Boolean(p[0][7]),events:events.map((e,j)=>{
   if(!p[j])return "ignore";
   for(const k of active[e.type])if(k!==7&&p[j][k])return names[k];
   return "ok";
  })};
  return g.compose(events,truth);
 }
 function qualify(rows){
  let cases=0,bitChecks=0,simultaneous=0;
  for(const r of rows){const b=bits(r.events);assert(JSON.stringify(collapse(r.events,b))===JSON.stringify(r.t),"bit decomposition mismatch");cases++;
   for(let j=0;j<b.length;j++){if(!b[j])continue;bitChecks+=active[r.events[j].type].length;if(b[j].reduce((a,v)=>a+v,0)>1)simultaneous++;}
  }
  return {cases,bitChecks,simultaneous};
 }
 function prepare(events,assisted){return previous.encode(events,{ordered:false,relative:false,mask:true,assisted})}
 function init(seed,assisted){
  const rand=g.rng(seed),w=new Float64Array(SIZE);for(let k=0;k<SIZE;k++)w[k]=(rand()-.5)*.28;
  return {w,assisted};
 }
 function forward(model,x){
  const w=model.w,h=new Float64Array(H),z=new Float64Array(K);
  for(let k=0;k<H;k++){let v=w[A+k],s=k*D;for(const [i,a] of x)v+=w[s+i]*a;h[k]=Math.tanh(v)}
  for(let o=0;o<8;o++){let v=w[B+o];for(let k=0;k<H;k++)v+=w[W+o*H+k]*h[k];z[o]=v}
  return {h,z};
 }
 function lossRow(model,row,grad=null){
  const seq=prepare(row.events,model.assisted),target=bits(row.events);let norm=0,loss=0;
  for(const {j} of seq)for(const o of active[row.events[j].type])norm+=target[j][o]?3:1;
  for(const {x,j} of seq){
   const {h,z}=forward(model,x),d=new Float64Array(K),indices=active[row.events[j].type];
   for(const o of indices){const y=target[j][o],weight=(y?3:1)/norm,v=z[o];loss+=weight*(Math.max(v,0)-v*y+Math.log1p(Math.exp(-Math.abs(v))));d[o]=weight*(1/(1+Math.exp(-v))-y)}
   if(!grad)continue;
   const dh=new Float64Array(H),w=model.w;
   for(const o of indices){const a=d[o];grad[B+o]+=a;for(let k=0;k<H;k++){grad[W+o*H+k]+=a*h[k];dh[k]+=a*w[W+o*H+k]}}
   for(let k=0;k<H;k++){const a=dh[k]*(1-h[k]**2);grad[A+k]+=a;for(const [i,v] of x)grad[k*D+i]+=a*v}
  }
  return loss;
 }
 function gradientCheck(assisted,row){
  const m=init(7,assisted),d=new Float64Array(SIZE);lossRow(m,row,d);let max=0;
  const indices=[0,3,69,A,A+3,W,W+H,W+5*H,W+7*H+3,B,B+5,B+7];
  for(const k of indices){const x=m.w[k],eps=1e-5;m.w[k]=x+eps;const up=lossRow(m,row);m.w[k]=x-eps;const down=lossRow(m,row);m.w[k]=x;max=Math.max(max,Math.abs((up-down)/(2*eps)-d[k]))}
  assert(max<1e-6,"gradient");
  return {checks:indices.length,maxAbsError:max};
 }
 function train(fit,seed,assisted){
  const model=init(seed,assisted),rand=g.rng(seed+8821),w=model.w,m=new Float64Array(SIZE),v=new Float64Array(SIZE);
  const strata=g.actions.map(a=>fit.filter(r=>r.t.action===a)),sampledActions=Object.fromEntries(g.actions.map(a=>[a,0]));let lastLoss=0;
  for(let s=1;s<=steps;s++){
   const d=new Float64Array(SIZE);let loss=0;const c1=1-.9**s,c2=1-.999**s;
   for(let k=0;k<batch;k++){const pool=rand()<.6?strata[Math.floor(rand()*strata.length)]:fit,r=pool[Math.floor(rand()*pool.length)];sampledActions[r.t.action]++;loss+=lossRow(model,r,d)}
   for(let k=0;k<SIZE;k++){const a=d[k]/batch;m[k]=.9*m[k]+.1*a;v[k]=.999*v[k]+.001*a*a;w[k]-=.006*(m[k]/c1)/(Math.sqrt(v[k]/c2)+1e-8)}
   lastLoss=loss/batch;
  }
  return {model,sampledActions,lastLoss};
 }
 function predict(model,events){
  const b=events.map(()=>null);
  for(const {x,j} of prepare(events,model.assisted)){const {z}=forward(model,x);b[j]=Array.from({length:8},(_,k)=>Number(z[k]>=0));}
  return b;
 }
 function digest(w){const b=new ArrayBuffer(8),v=new DataView(b);let hash=2166136261;for(const x of w){v.setFloat64(0,x,true);for(let i=0;i<8;i++)hash=Math.imul(hash^v.getUint8(i),16777619)>>>0}return hash.toString(16).padStart(8,"0")}
 function run(assisted,seed){
  const rows=g.dataset(),fit=rows.filter(r=>r.meta.split==="fit"),cal=rows.filter(r=>r.meta.split==="cal"),audit=rows.filter(r=>r.meta.split==="audit"),qualification=qualify(rows);
  const gradient=gradientCheck(assisted,fit.find(r=>r.meta.v==="witness")),trained=train(fit,seed,assisted);
  const cache=new WeakMap(),raw=r=>{if(!cache.has(r))cache.set(r,predict(trained.model,r.events));return cache.get(r)},proposal=r=>collapse(r.events,raw(r));
  const a=previous.evaluate(audit,proposal,true),c=previous.evaluate(cal,proposal),held=previous.evaluate(audit.filter(r=>g.heldout.includes(r.meta.f)),proposal);
  const predStats=Object.fromEntries(names.map(n=>[n,{rows:0,positive:0,tp:0,fp:0,fn:0,tn:0}]));
  let combinedRows=0,combinedJoint=0,monoPairs=0,initialNoncert=0,regressions=0;
  for(const r of audit){
   const b=bits(r.events),p=raw(r),q=proposal(r);
   if(r.meta.combined){combinedRows++;combinedJoint+=Number(JSON.stringify(q)===JSON.stringify(r.t))}
   for(let j=0;j<b.length;j++){if(!b[j])continue;for(const k of active[r.events[j].type]){const s=predStats[names[k]],y=b[j][k],v=p[j][k];s.rows++;s.positive+=y;s.tp+=Number(y&&v);s.fp+=Number(!y&&v);s.fn+=Number(y&&!v);s.tn+=Number(!y&&!v)}}
   if(r.meta.layout==="plain"&&r.meta.polarity===0){const e=g.appendValid(r);if(e){monoPairs++;if(!g.cert(q.action)){initialNoncert++;regressions+=Number(g.cert(proposal(e).action))}}}
  }
  const base=previous.gates(a),checks={...base.checks,combined:combinedJoint/combinedRows>=.90};
  return {schema:"tf-math-04/exploratory-multilabel-v1",assisted,seed,parameters:SIZE,steps,batch,qualification,gradientCheck:gradient,weightsFingerprint:digest(trained.model.w),sampledActions:trained.sampledActions,lastLoss:trained.lastLoss,cal:c,audit:a,heldout:held,predStats,combined:{rows:combinedRows,joint:combinedJoint},monotone:{pairs:monoPairs,initialNoncert,regressions},gates:{...base,checks,pass:Object.values(checks).every(Boolean)}};
 }
 return {run,qualify,bits,collapse};
};