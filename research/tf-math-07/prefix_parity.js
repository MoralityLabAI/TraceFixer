"use strict";
// A separate pure-mathematical contextual-necessity fixture. No certificate
// proposal, authority, tool invocation, or external side effect.
return function make(){
 const D=12,H=24,F=3*D,S=2*D+H*(F+1)+H+1,steps=700,batch=20,seeds=[17,29,43];
 const counts={fit:64,cal:32,audit:256},ranges={fit:[0,3],cal:[4,6],audit:[7,12]},roles=["a","b","d","q"];
 const assert=(x,m)=>{if(!x)throw Error(m)},zero=n=>new Float64Array(n);
 function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296;};}
 function feature(t){const x=zero(D),k=roles.indexOf(t.role);assert(k>=0,"role");x[0]=1;x[1+k]=1;x[5]=2*t.bit-1;x[6+k]=x[5];x[10]=t.nuisance;x[11]=t.rootScalar;return x;}
 function oracle(events){
  assert(events.at(-1).role==="q","query last");
  const prefix=events.slice(0,-1),a=prefix.filter(t=>t.role==="a"),b=prefix.filter(t=>t.role==="b");
  assert(a.length===1&&b.length===1&&prefix.every(t=>t.role!=="q"),"typed stream");
  return Number(((a[0].bit+b[0].bit)%2)!==events.at(-1).bit);
 }
 function dataset(){
  const rows=[];
  for(const split of ["fit","cal","audit"])for(let i=0;i<counts[split];i++){
   const r=rng(({fit:137119,cal:719323,audit:3847139})[split]+991*i),[lo,hi]=ranges[split],n=lo+i%(hi-lo+1),root=split+"/parity-v1/"+i,rootScalar=2*r()-1;
   const nuisance=Array.from({length:3+n},()=>2*r()-1);
   const token=(role,bit,u)=>({role,bit,nuisance:u,rootScalar});
   const ds=Array.from({length:n},(_,j)=>token("d",Number(r()>=.5),nuisance[3+j]));
   for(let a=0;a<2;a++)for(let b=0;b<2;b++)for(let q=0;q<2;q++)for(let layout=0;layout<2;layout++){
    const A=token("a",a,nuisance[0]),B=token("b",b,nuisance[1]),Q=token("q",q,nuisance[2]);
    const events=layout===0?[A,...ds,B,Q]:[B,...ds.slice().reverse(),A,Q];
    const y=Number((a^b)!==q);assert(oracle(events)===y,"independent labels");
    rows.push({split,root,n,a,b,q,layout,events,y});
   }
  }
  return rows;
 }
 function qualify(rows){
  const lookup=new Map(rows.map(r=>[[r.root,r.a,r.b,r.q,r.layout].join("/"),r])),out={rows:0,oracleChecks:0,localCollisionPairs:0,layoutPairs:0,splits:{}};
  for(const r of rows){
   assert(oracle(r.events)===r.y,"oracle");out.rows++;out.oracleChecks++;
   const s=out.splits[r.split]??={rows:0,roots:new Set(),positive:0,counts:{}};
   s.rows++;s.roots.add(r.root);s.positive+=r.y;s.counts[r.n]=(s.counts[r.n]||0)+1;
   if(r.a===0){const t=lookup.get([r.root,1,r.b,r.q,r.layout].join("/"));assert(t.y===1-r.y,"collision label");assert(JSON.stringify(Array.from(feature(t.events.at(-1))))===JSON.stringify(Array.from(feature(r.events.at(-1)))),"local input");out.localCollisionPairs++;}
   if(r.layout===0){const t=lookup.get([r.root,r.a,r.b,r.q,1].join("/"));assert(t.y===r.y,"layout");const norm=x=>x.events.map(JSON.stringify).sort();assert(JSON.stringify(norm(t))===JSON.stringify(norm(r)),"same multiset");out.layoutPairs++;}
  }
  for(const s of Object.values(out.splits)){s.roots=s.roots.size;assert(s.positive===s.rows/2,"balanced");}
  return out;
 }
 // Two learned softmax pooling heads over mathematical tokens plus the query
 // feature vector. Local mode supplies only the query to each pooling head.
 const W=2*D,B=W+H*F,V=B+H,C=V+H;assert(C+1===S,"layout");
 function init(seed){const rand=rng(seed),w=zero(S);for(let i=0;i<S;i++)w[i]=(rand()-.5)*.28;return w;}
 function encode(r,mode){const q=feature(r.events.at(-1));return {q,tokens:mode==="local"?[q]:r.events.map(feature),y:r.y};}
 function forward(w,r){
  const x=zero(F);x.set(r.q);const heads=[];
  for(let h=0;h<2;h++){
   const a=zero(r.tokens.length);let mx=-Infinity;
   for(let j=0;j<a.length;j++){let v=0;for(let k=0;k<D;k++)v+=w[h*D+k]*r.tokens[j][k];a[j]=v;mx=Math.max(mx,v);}
   let z=0;for(let j=0;j<a.length;j++){a[j]=Math.exp(a[j]-mx);z+=a[j];}
   const p=zero(D);for(let j=0;j<a.length;j++){a[j]/=z;for(let k=0;k<D;k++)p[k]+=a[j]*r.tokens[j][k];}
   x.set(p,(h+1)*D);heads.push({a,p});
  }
  const h=zero(H);let z=w[C];
  for(let i=0;i<H;i++){let u=w[B+i];for(let k=0;k<F;k++)u+=w[W+i*F+k]*x[k];h[i]=Math.tanh(u);z+=w[V+i]*h[i];}
  return {x,heads,h,z};
 }
 function loss(w,r,grad=null){
  const {x,heads,h,z}=forward(w,r),value=Math.max(z,0)-z*r.y+Math.log1p(Math.exp(-Math.abs(z)));
  if(!grad)return value;
  const dz=1/(1+Math.exp(-z))-r.y,dx=zero(F);grad[C]+=dz;
  for(let i=0;i<H;i++){
   grad[V+i]+=dz*h[i];const u=dz*w[V+i]*(1-h[i]*h[i]);grad[B+i]+=u;
   for(let k=0;k<F;k++){grad[W+i*F+k]+=u*x[k];dx[k]+=u*w[W+i*F+k];}
  }
  for(let h=0;h<2;h++){
   const {a,p}=heads[h],off=(h+1)*D;
   for(let j=0;j<a.length;j++){let t=0;for(let k=0;k<D;k++)t+=dx[off+k]*(r.tokens[j][k]-p[k]);t*=a[j];for(let k=0;k<D;k++)grad[h*D+k]+=t*r.tokens[j][k];}
  }
  return value;
 }
 function gradientCheck(r,mode){
  const w=init(7),x=encode(r,mode),g=zero(S);loss(w,x,g);let max=0;
  const idx=[0,2,5,8,12,15,20,23,W,W+12,W+35,W+F+4,B,B+H-1,V,C];
  for(const i of idx){const a=w[i],e=1e-5;w[i]=a+e;const up=loss(w,x);w[i]=a-e;const dn=loss(w,x);w[i]=a;max=Math.max(max,Math.abs((up-dn)/(2*e)-g[i]));}
  assert(max<1e-6,"gradient "+max);return {checks:idx.length,maxAbsError:max};
 }
 function train(rows,mode,seed){
  const fit=rows.filter(r=>r.split==="fit").map(r=>encode(r,mode)),w=init(seed),m=zero(S),v=zero(S),rand=rng(seed+8821);let lastLoss=0;
  for(let s=1;s<=steps;s++){
   const g=zero(S);let l=0;
   for(let j=0;j<batch;j++)l+=loss(w,fit[Math.floor(rand()*fit.length)],g);
   const c1=1-.9**s,c2=1-.999**s;for(let i=0;i<S;i++){const a=g[i]/batch;m[i]=.9*m[i]+.1*a;v[i]=.999*v[i]+.001*a*a;w[i]-=.006*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8);}
   lastLoss=l/batch;
  }
  return {w,lastLoss};
 }
 function digest(w){const b=new ArrayBuffer(8),v=new DataView(b);let h=2166136261;for(const x of w){v.setFloat64(0,x,true);for(let i=0;i<8;i++)h=Math.imul(h^v.getUint8(i),16777619)>>>0;}return h.toString(16).padStart(8,"0");}
 function evaluate(rows,predict){
  const p=new Map(),all={rows:0,correct:0,tp:0,tn:0,fp:0,fn:0,collisionPairs:0,bothCorrect:0,layoutPairs:0,layoutAgreement:0},byRoot={},byCount={};
  for(const r of rows){const z=predict(r);p.set([r.root,r.a,r.b,r.q,r.layout].join("/"),z);all.rows++;all.correct+=Number(z===r.y);all[r.y?(z?"tp":"fn"):(z?"fp":"tn")]++;for(const s of [byRoot[r.root]??={rows:0,correct:0},byCount[r.n]??={rows:0,correct:0}]){s.rows++;s.correct+=Number(z===r.y);}}
  for(const r of rows){const z=p.get([r.root,r.a,r.b,r.q,r.layout].join("/"));
   if(r.a===0){all.collisionPairs++;all.bothCorrect+=Number(z===r.y&&p.get([r.root,1,r.b,r.q,r.layout].join("/"))===1-r.y);}
   if(r.layout===0){all.layoutPairs++;all.layoutAgreement+=Number(z===p.get([r.root,r.a,r.b,r.q,1].join("/")));}
  }
  return {all,byRoot,byCount,perfectRoots:Object.values(byRoot).filter(s=>s.correct===s.rows).length,roots:Object.keys(byRoot).length};
 }
 function run(mode,seed){
  assert(["local","context"].includes(mode)&&seeds.includes(seed),"mode/seed");const rows=dataset(),qualification=qualify(rows),gradient=gradientCheck(rows.find(r=>r.split==="audit"),mode),{w,lastLoss}=train(rows,mode,seed);
  const predict=r=>Number(forward(w,encode(r,mode)).z>=0),cal=evaluate(rows.filter(r=>r.split==="cal"),predict),audit=evaluate(rows.filter(r=>r.split==="audit"),predict);
  if(mode==="local"){assert(audit.all.correct===audit.all.rows/2&&audit.all.bothCorrect===0,"local upper bound");}
  const gates={auditAccuracy:audit.all.correct/audit.all.rows>=.99,pairedBothCorrect:audit.all.bothCorrect/audit.all.collisionPairs>=.98,layoutInvariant:audit.all.layoutAgreement===audit.all.layoutPairs};
  return {schema:"tf-math-07/prefix-parity-v1",mode,seed,parameters:S,activeAttentionParameters:mode==="local"?0:2*D,steps,batch,qualification,gradient,weightsFingerprint:digest(w),lastLoss,cal,audit,gates,pass:mode==="context"&&Object.values(gates).every(Boolean)};
 }
 function exact(){const rows=dataset();return {schema:"tf-math-07/prefix-parity-exact-v1",qualification:qualify(rows),audit:evaluate(rows.filter(r=>r.split==="audit"),r=>oracle(r.events))};}
 return {dataset,qualify,run,exact,parameters:S,counts,ranges,steps,batch,seeds};
};