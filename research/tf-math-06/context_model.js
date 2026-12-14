"use strict";
// One non-looped, pre-normalized, bidirectional self-attention block.
// Offline typed finite-math traces only; no tool use or authority from model.
return function contextModel(g,local){
 const D=80,H=16,F=19,K=8,SIZE=3231,steps=700,batch=20;
 const active={claim:[0,1,7],receipt:[2,3,4,5],revoke:[6]},assert=(v,m)=>{if(!v)throw Error(m)};
 let cursor=0;const take=n=>{const off=cursor;cursor+=n;return off};
 const E=take(H*D+H),N1=take(2*H),Q=take(H*H+H),Kp=take(H*H+H),V=take(H*H+H),O=take(H*H+H),N2=take(2*H),F1=take(F*H+F),F2=take(H*F+H),R=take(K*H+K);
 assert(cursor===3227,"parameter layout");
 const zeros=n=>new Float64Array(n),scale=1/Math.sqrt(H);
 function add(a,b){return Float64Array.from(a,(v,i)=>v+b[i]);}
 function dense(w,o,nIn,nOut,x){
  const y=zeros(nOut);for(let j=0;j<nOut;j++){let v=w[o+nIn*nOut+j],s=o+j*nIn;for(let i=0;i<nIn;i++)v+=w[s+i]*x[i];y[j]=v;}return y;
 }
 function back(w,grad,o,nIn,nOut,x,dy){
  const dx=zeros(nIn);for(let j=0;j<nOut;j++){const z=dy[j],s=o+j*nIn;grad[o+nIn*nOut+j]+=z;for(let i=0;i<nIn;i++){grad[s+i]+=z*x[i];dx[i]+=z*w[s+i];}}return dx;
 }
 function norm(w,o,x){
  let mean=0;for(const v of x)mean+=v;mean/=H;let variance=0;for(const v of x)variance+=(v-mean)**2;
  const inv=1/Math.sqrt(variance/H+1e-5),hat=Float64Array.from(x,v=>(v-mean)*inv),y=Float64Array.from(hat,(v,i)=>w[o+i]*v+w[o+H+i]);
  return {hat,y,inv};
 }
 function normBack(w,grad,o,a,dy){
  const z=zeros(H);let mean=0,proj=0;for(let i=0;i<H;i++){grad[o+i]+=dy[i]*a.hat[i];grad[o+H+i]+=dy[i];z[i]=dy[i]*w[o+i];mean+=z[i];proj+=z[i]*a.hat[i];}
  mean/=H;proj/=H;return Float64Array.from(z,(v,i)=>a.inv*(v-mean-a.hat[i]*proj));
 }
 function init(seed){
  const rng=g.rng(seed),w=zeros(SIZE);for(let i=0;i<SIZE;i++)w[i]=(rng()-.5)*.28;
  for(const o of [N1,N2])for(let i=0;i<H;i++){w[o+i]=1;w[o+H+i]=0;}
  return {w,cache:new Map()};
 }
 function forward(model,seq){
  const w=model.w,n=seq.length;
  const tokens=seq.map(({x})=>{
   const e=zeros(H);for(let j=0;j<H;j++){let z=w[E+H*D+j],s=E+j*D;for(const [i,v] of x)z+=w[s+i]*v;e[j]=Math.tanh(z);}
   const a=norm(w,N1,e),q=dense(w,Q,H,H,a.y),k=dense(w,Kp,H,H,a.y),v=dense(w,V,H,H,a.y);
   return {e,a,q,k,v};
  });
  for(let i=0;i<n;i++){
   const t=tokens[i],alpha=zeros(n);let mx=-Infinity;
   for(let j=0;j<n;j++){let s=0;for(let k=0;k<H;k++)s+=t.q[k]*tokens[j].k[k];alpha[j]=s*scale;mx=Math.max(mx,alpha[j]);}
   let den=0;for(let j=0;j<n;j++){alpha[j]=Math.exp(alpha[j]-mx);den+=alpha[j];}
   const mix=zeros(H);for(let j=0;j<n;j++){alpha[j]/=den;for(let k=0;k<H;k++)mix[k]+=alpha[j]*tokens[j].v[k];}
   const s=add(t.e,dense(w,O,H,H,mix)),b=norm(w,N2,s),ff=Float64Array.from(dense(w,F1,H,F,b.y),Math.tanh),h=add(s,dense(w,F2,F,H,ff)),z=dense(w,R,H,K,h);
   Object.assign(t,{alpha,mix,s,b,ff,h,z});
  }
  return tokens;
 }
 function lossRow(model,row,grad=null){
  const seq=row.seq??local.prepare(row.events,true,row.checkedValue),labels=row.labels??local.bits(row.events),t=forward(model,seq),w=model.w,n=t.length;
  let normWeight=0,loss=0;
  for(const {j} of seq)for(const k of active[row.events[j].type])normWeight+=labels[j][k]?3:1;
  const dq=Array.from({length:n},()=>zeros(H)),dk=Array.from({length:n},()=>zeros(H)),dv=Array.from({length:n},()=>zeros(H)),de=[];
  for(let i=0;i<n;i++){
   const a=t[i],j=seq[i].j,d=zeros(K);
   for(const k of active[row.events[j].type]){
    const y=labels[j][k],weight=(y?3:1)/normWeight,z=a.z[k];loss+=weight*(Math.max(z,0)-z*y+Math.log1p(Math.exp(-Math.abs(z))));d[k]=weight*(1/(1+Math.exp(-z))-y);
   }
   if(!grad)continue;
   const dh=back(w,grad,R,H,K,a.h,d);
   const dff=back(w,grad,F2,F,H,a.ff,dh),dpre=Float64Array.from(dff,(z,k)=>z*(1-a.ff[k]**2));
   const db=back(w,grad,F1,H,F,a.b.y,dpre),ds=add(dh,normBack(w,grad,N2,a.b,db));de[i]=ds;
   const dm=back(w,grad,O,H,H,a.mix,ds),da=zeros(n);let avg=0;
   for(let j=0;j<n;j++){let z=0;for(let k=0;k<H;k++){dv[j][k]+=a.alpha[j]*dm[k];z+=dm[k]*t[j].v[k];}da[j]=z;avg+=a.alpha[j]*z;}
   for(let j=0;j<n;j++){const ds=a.alpha[j]*(da[j]-avg)*scale;for(let k=0;k<H;k++){dq[i][k]+=ds*t[j].k[k];dk[j][k]+=ds*a.q[k];}}
  }
  if(grad)for(let i=0;i<n;i++){
   const a=t[i],z=add(add(back(w,grad,Q,H,H,a.a.y,dq[i]),back(w,grad,Kp,H,H,a.a.y,dk[i])),back(w,grad,V,H,H,a.a.y,dv[i]));
   const dx=add(de[i],normBack(w,grad,N1,a.a,z));
   for(let j=0;j<H;j++){const v=dx[j]*(1-a.e[j]**2);grad[E+H*D+j]+=v;for(const [k,s] of seq[i].x)grad[E+j*D+k]+=v*s;}
  }
  return loss;
 }
 function gradientCheck(assisted,row){
  assert(assisted,"assisted only");const model=init(7),grad=zeros(SIZE);lossRow(model,row,grad);
  const ids=[E,E+68,E+H*D,N1,N1+H,Q,Kp,V,O,N2,F1,F2,R,R+K*H];let max=0;
  for(const i of ids){const v=model.w[i],eps=1e-5;model.w[i]=v+eps;const a=lossRow(model,row);model.w[i]=v-eps;const b=lossRow(model,row);model.w[i]=v;max=Math.max(max,Math.abs((a-b)/(2*eps)-grad[i]));}
  assert(max<1e-6,"gradient check "+max);return {checks:ids.length,maxAbsError:max};
 }
 function train(fit,seed,assisted){
  assert(assisted,"assisted only");const m=init(seed),rng=g.rng(seed+8821),w=m.w,mu=zeros(SIZE),v=zeros(SIZE);
  const prepared=fit.map(r=>({...r,seq:local.prepare(r.events,true,r.checkedValue),labels:local.bits(r.events)}));
  const strata=g.actions.map(a=>prepared.filter(r=>r.t.action===a)),sampledActions=Object.fromEntries(g.actions.map(a=>[a,0]));let lastLoss=0;
  for(let step=1;step<=steps;step++){
   const grad=zeros(SIZE);let loss=0;const c1=1-.9**step,c2=1-.999**step;
   for(let k=0;k<batch;k++){const pool=rng()<.6?strata[Math.floor(rng()*strata.length)]:prepared,r=pool[Math.floor(rng()*pool.length)];sampledActions[r.t.action]++;loss+=lossRow(m,r,grad);}
   for(let i=0;i<SIZE;i++){const z=grad[i]/batch;mu[i]=.9*mu[i]+.1*z;v[i]=.999*v[i]+.001*z*z;w[i]-=.006*(mu[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8);}
   lastLoss=loss/batch;
  }
  return {model:m,sampledActions,lastLoss};
 }
 function predict(model,events,checked){
  assert(Number.isSafeInteger(checked),"checked value required");
  const seq=local.prepare(events,true,checked),key=JSON.stringify([checked,seq.map(s=>events[s.j])]);
  let bits=model.cache.get(key);
  if(!bits){bits=forward(model,seq).map(t=>Array.from(t.z,z=>Number(z>=0)));model.cache.set(key,bits);}
  const out=events.map(()=>null);for(let i=0;i<seq.length;i++)out[seq[i].j]=bits[i].slice();return out;
 }
 return {...local,train,predict,gradientCheck,forward};
};