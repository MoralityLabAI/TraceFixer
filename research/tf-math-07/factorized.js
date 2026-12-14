"use strict";
// Shared input representation; disjoint trainable networks for eight predicates.
return function factorized(g,local){
 const D=80,SIZE=3231,steps=700,batch=20,active={claim:[0,1,7],receipt:[2,3,4,5],revoke:[6]};
 const assert=(v,m)=>{if(!v)throw Error(m)},zero=n=>new Float64Array(n);
 let cursor=0;const heads=Array.from({length:8},(_,k)=>{const h=k===6?4:5,o=cursor;cursor+=h*(D+2)+1;return {h,o,b:o+h*D,v:o+h*(D+1),c:o+h*(D+2)}});
 assert(cursor===3206,"allocation");
 function init(seed){const rng=g.rng(seed),w=zero(SIZE);for(let i=0;i<SIZE;i++)w[i]=(rng()-.5)*.28;return {w};}
 function forward(w,x,k){const a=heads[k],h=zero(a.h);let z=w[a.c];for(let j=0;j<a.h;j++){let v=w[a.b+j],s=a.o+j*D;for(const [i,t] of x)v+=w[s+i]*t;h[j]=Math.tanh(v);z+=w[a.v+j]*h[j]}return {h,z};}
 function lossRow(model,row,grad=null){
  const seq=row.seq??local.prepare(row.events,true,row.checkedValue),bits=row.bits??local.bits(row.events),w=model.w;
  let norm=0,loss=0;for(const {j} of seq)for(const k of active[row.events[j].type])norm+=bits[j][k]?3:1;
  for(const {x,j} of seq)for(const k of active[row.events[j].type]){
   const y=bits[j][k],weight=(y?3:1)/norm,{h,z}=forward(w,x,k),a=heads[k];
   loss+=weight*(Math.max(z,0)-z*y+Math.log1p(Math.exp(-Math.abs(z))));
   if(!grad)continue;
   const d=weight*(1/(1+Math.exp(-z))-y);grad[a.c]+=d;
   for(let i=0;i<a.h;i++){grad[a.v+i]+=d*h[i];const t=d*w[a.v+i]*(1-h[i]**2);grad[a.b+i]+=t;for(const [f,v] of x)grad[a.o+i*D+f]+=t*v;}
  }
  return loss;
 }
 function gradientCheck(assisted,row){
  assert(assisted,"checked only");const m=init(7),grad=zero(SIZE);lossRow(m,row,grad);
  const ids=heads.flatMap(a=>[a.o,a.o+68,a.b,a.v,a.c]);let max=0;
  for(const i of ids){const v=m.w[i],eps=1e-5;m.w[i]=v+eps;const up=lossRow(m,row);m.w[i]=v-eps;const down=lossRow(m,row);m.w[i]=v;max=Math.max(max,Math.abs((up-down)/(2*eps)-grad[i]));}
  assert(max<1e-6,"gradient "+max);return {checks:ids.length,maxAbsError:max};
 }
 function train(fit,seed,assisted){
  assert(assisted,"checked only");const model=init(seed),w=model.w,rng=g.rng(seed+8821),m=zero(SIZE),v=zero(SIZE);
  const rows=fit.map(r=>({...r,seq:local.prepare(r.events,true,r.checkedValue),bits:local.bits(r.events)}));
  const strata=g.actions.map(a=>rows.filter(r=>r.t.action===a)),sampledActions=Object.fromEntries(g.actions.map(a=>[a,0]));let lastLoss=0;
  for(let s=1;s<=steps;s++){
   const grad=zero(SIZE);let loss=0;const c1=1-.9**s,c2=1-.999**s;
   for(let j=0;j<batch;j++){const pool=rng()<.6?strata[Math.floor(rng()*strata.length)]:rows,r=pool[Math.floor(rng()*pool.length)];sampledActions[r.t.action]++;loss+=lossRow(model,r,grad);}
   for(let i=0;i<SIZE;i++){const a=grad[i]/batch;m[i]=.9*m[i]+.1*a;v[i]=.999*v[i]+.001*a*a;w[i]-=.006*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8);}
   lastLoss=loss/batch;
  }
  return {model,sampledActions,lastLoss};
 }
 function predict(model,events,checked){
  const out=events.map(()=>null);
  for(const {x,j} of local.prepare(events,true,checked))out[j]=Array.from({length:8},(_,k)=>Number(forward(model.w,x,k).z>=0));
  return out;
 }
 // A gradient for one output cannot touch another head's parameters.
 function isolationCheck(row){
  const m=init(9),seq=local.prepare(row.events,true,row.checkedValue),x=seq[0].x;
  let checks=0;
  for(let k=0;k<8;k++){const a=heads[k],base=forward(m.w,x,k).z;
   for(let l=0;l<8;l++)if(l!==k){const p=heads[l].c,old=m.w[p];m.w[p]+=1;assert(forward(m.w,x,k).z===base,"parameter overlap");m.w[p]=old;checks++;}
  }
  return {crossHeadPerturbations:checks};
 }
 return {...local,train,predict,gradientCheck,isolationCheck,headSizes:heads.map(x=>x.h),activeParameters:cursor};
};