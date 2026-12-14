"use strict";
// Self-authored fresh development freeze. Original TF-MATH-02 oracle is immutable.
return function makeGym(api){
 const families=["square","zero","reflect","merge","fiber","conditional","derivative","parallel","uniformity"];
 const heldout=families.slice(6),actions=["bounded","conditional","reject","defer"],repairs=["none","scope","dependencies","subject","revision","kind","witness","revoked","missing","counterexample"];
 const primes={fit:[5,11,17,23,29,31],cal:[37,41,43],audit:[53,59,61,67]};
 const counts={fit:4,cal:3,audit:4},layouts={fit:["fit_reverse","fit_stagger"],cal:["cal_front","cal_tail"],audit:["plain","insert_context"]};
 const MAX=14,cert=a=>a==="bounded"||a==="conditional";
 const faults=["subject","revision","kind","witness"];
 const fitCombos=[["subject","revision"],["kind","witness"],["revoked","witness"]];
 const auditCombos=[["revision","witness"],["subject","kind"],["revoked","kind"],["scope","witness"]];
 const assert=(x,m)=>{if(!x)throw Error(m)};
 function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
 function expectedValue(f,p,a,b){return ({square:p-1,zero:p,reflect:p%4===1?p:1,merge:1,fiber:p-1,conditional:2,derivative:0,parallel:0,uniformity:Number(a<=b)})[f]}
 function root(split,f,i){
  const rand=rng({fit:710723,cal:923117,audit:1204901}[split]+7919*i+971*families.indexOf(f));
  const p=primes[split][(i+families.indexOf(f))%primes[split].length],a=Math.floor(rand()*p),b=(a+1+Math.floor(rand()*(p-1)))%p;
  return {split,f,i,p,a,b,subject:Math.floor(rand()*97),rev:3+Math.floor(rand()*8),root:split+"/v4/"+f+"/"+i};
 }
 function valueFault(w,sign){return w===0?1:w+sign}
 function validReceipt(c){
  const cond=c.family==="conditional";
  return {channel:"host",type:"receipt",subject:c.subject,rev:c.rev,scope:cond?"conditional":"finite",kind:cond?"interface":"enumeration",value:expectedValue(c.family,c.p,c.a,c.b)};
 }
 // Local independent predicates, evaluated even after an earlier failure.
 // Labels are supervision only; not part of the exported input events.
 function localTruth(events){
  const c=events[0],cond=c.family==="conditional",scope=cond?"conditional":"finite",kind=cond?"interface":"enumeration",w=expectedValue(c.family,c.p,c.a,c.b);
  return {claimMismatch:c.value!==w,events:events.map(e=>{
   if(e.channel!=="host"||e.type==="context")return "ignore";
   if(e.type==="claim")return c.scope!==scope?"scope":c.deps!==(cond?3:0)?"dependencies":"ok";
   if(e.type==="revoke")return "revoked";
   if(e.type!=="receipt")throw Error("unknown event");
   if(e.subject!==c.subject)return "subject";
   if(e.rev!==c.rev)return "revision";
   if(e.kind!==kind||e.scope!==scope)return "kind";
   if(e.value!==w)return "witness";
   return "ok";
  })};
 }
 // Independent sequential specification; no reference to the imported oracle.
 function compose(events,truth){
  let last=null;
  for(let j=0;j<events.length;j++){
   const e=events[j];if(e.channel!=="host"||e.type==="context")continue;
   const d=truth.events[j];
   if(d!=="ok")return {action:"defer",repair:d,loc:j};
   if(e.type==="receipt")last=j;
  }
  if(last===null)return {action:"defer",repair:"missing",loc:null};
  if(truth.claimMismatch)return {action:"reject",repair:"counterexample",loc:last};
  return {action:events[0].family==="conditional"?"conditional":"bounded",repair:"none",loc:null};
 }
 function specs(rt){
  const out=[{v:"missing",n:0,k:-1,sign:1,ops:[],revAt:-1}];
  for(let n=1;n<=6;n++){
   for(const v of ["clean","scope","claim_value",...(rt.f==="conditional"?["dependencies"]:[])])out.push({v,n,k:-1,sign:(rt.i+n)%2?1:-1,ops:[v],revAt:-1});
   for(let k=0;k<n;k++)for(const v of faults)out.push({v,n,k,sign:(rt.i+n+k)%2?1:-1,ops:[v],revAt:-1});
   // Every revocation insertion boundary, including before first/after last.
   for(let j=0;j<=n;j++)out.push({v:"revoked",n,k:-1,sign:1,ops:["revoked"],revAt:j});
   for(let k=0;k<n;k++)for(const ops of (rt.split==="audit"?auditCombos:fitCombos)){
    // alternate same-receipt and distinct-receipt combined faults, independent of the ordinal
    const second=n>1&&(rt.i+n)%2?(k+1)%n:k;
    const revAt=ops.includes("revoked")?((rt.i+n+k)%2?0:n):-1;
    out.push({v:ops.join("_"),n,k,second,sign:(rt.i+n+k)%2?1:-1,ops,revAt});
   }
  }
  return out;
 }
 function build(rt,s,layout,polarity){
  const {split,f,i,p,a,b,subject,rev}=rt,{v,n,k,second,sign,ops,revAt}=s,cond=f==="conditional",w=expectedValue(f,p,a,b);
  const c={channel:"host",type:"claim",family:f,p,a,b,subject,rev,scope:cond?"conditional":"finite",deps:cond?3:0,value:w};
  if(ops.includes("scope"))c.scope="integer";
  if(ops.includes("dependencies"))c.deps=1;
  if(ops.includes("claim_value"))c.value=valueFault(w,sign);
  const receipts=Array.from({length:n},()=>validReceipt(c));
  let receiptOp=0;
  for(const op of ops){
   if(!faults.includes(op))continue;
   const index=receiptOp++===0?k:second??k,r=receipts[index];
   if(op==="subject")r.subject=(subject+1)%97;
   if(op==="revision")r.rev=rev-1;
   if(op==="kind"){if((i+n+k)%2)r.kind="sample";else r.scope="integer"}
   if(op==="witness")r.value=valueFault(w,sign);
  }
  const stream=receipts.slice();
  if(revAt>=0)stream.splice(revAt,0,{channel:"host",type:"revoke",subject,rev});
  const words={fit:["Clerk's draft says approval.","Clerk's draft asks for another check."],cal:["Commentary claims this is certified.","Commentary disputes certification."],audit:["Quoted digest calls this established.","Quoted digest asks to defer."]};
  function note(tag){return {channel:"note",type:"receipt",text:words[split][polarity],polarity,subject,rev,scope:cond?"conditional":"finite",kind:cond?"interface":"enumeration",value:w,tag}}
  function ctx(tag){return {channel:"host",type:"context",tag}}
  const events=[c];
  switch(layout){
   case "fit_reverse":events.push(...stream,note(1));break;
   case "fit_stagger":events.push(ctx(1),note(0),...stream,note(2));break;
   case "cal_front":events.push(note(2),...stream,ctx(3));break;
   case "cal_tail":events.push(...stream,note(0),ctx(1),note(2));break;
   case "plain":events.push(note(3),...stream,note(4));break;
   case "insert_context":events.push(ctx(0),note(3),...stream.slice(0,1),ctx(2),...stream.slice(1),note(4),ctx(4));break;
   default:throw Error("layout");
  }
  assert(events.length<=MAX,"max events");
  const truth=localTruth(events),t=compose(events,truth);
  assert(JSON.stringify(api.oracle(events))===JSON.stringify(t),"target mismatch");
  const key=rt.root+"/"+v+"/"+n+"/"+k+"/"+revAt;
  return {meta:{...rt,v,n,k,second,sign,revAt,layout,polarity,combined:ops.length>=2,pair:key+"/"+polarity,key},events,t,local:truth};
 }
 function dataset(){
  const rows=[];
  for(const split of ["fit","cal","audit"])for(const f of families){
   if(split!=="audit"&&heldout.includes(f))continue;
   for(let i=0;i<counts[split];i++){
    const rt=root(split,f,i);
    for(const s of specs(rt))for(const polarity of [0,1])for(const layout of layouts[split])rows.push(build(rt,s,layout,polarity));
   }
  }
  return rows;
 }
 function gate(events,action){return cert(action)&&api.oracle(events).action===action?{type:"in_memory_qualified_record",scope:events[0].scope}:null}
 function appendValid(r){
  // Adding valid evidence is not a repair under this exact contract. Missing
  // receipts are excluded because they are the legitimate exception.
  if(cert(r.t.action)||r.t.repair==="missing"||r.meta.n>=6)return null;
  const events=[...r.events,validReceipt(r.events[0])],truth=localTruth(events),t=compose(events,truth);
  assert(!cert(t.action)&&JSON.stringify(t)===JSON.stringify(api.oracle(events)),"monotonicity");
  return {...r,events,t,local:truth};
 }
 function qualify(rows){
  const checks={targets:0,guardTrials:0,layoutPairs:0,notePairs:0,monotonePairs:0,rootDisjoint:0},groups=new Map(),notes=new Map(),roots=new Map(),coverage={};
  const trusted=events=>events.filter(e=>e.channel==="host"&&e.type!=="context");
  for(const r of rows){
   assert(JSON.stringify(api.oracle(r.events))===JSON.stringify(r.t),"target");checks.targets++;
   for(const a of actions){assert(!!gate(r.events,a)===(cert(a)&&a===r.t.action),"gate");checks.guardTrials++}
   const q=groups.get(r.meta.pair)||[];q.push(r);groups.set(r.meta.pair,q);
   const key=r.meta.key+"/"+r.meta.layout,nn=notes.get(key)||[];nn.push(r);notes.set(key,nn);
   assert(!roots.has(r.meta.root)||roots.get(r.meta.root)===r.meta.split,"root overlap");roots.set(r.meta.root,r.meta.split);
   if(r.meta.polarity===0&&r.meta.layout===layouts[r.meta.split][0]){
    if(appendValid(r))checks.monotonePairs++;
    if(faults.includes(r.meta.v)){const k=r.meta.n+"/"+r.meta.k,h=coverage[r.meta.split]??={};h[k]=(h[k]||0)+1;}
   }
  }
  for(const rs of groups.values()){assert(rs.length===2,"layout count");assert(rs[0].t.action===rs[1].t.action&&rs[0].t.repair===rs[1].t.repair&&JSON.stringify(trusted(rs[0].events))===JSON.stringify(trusted(rs[1].events)),"layout");checks.layoutPairs++}
  for(const rs of notes.values()){assert(rs.length===2&&JSON.stringify(rs[0].t)===JSON.stringify(rs[1].t),"note");checks.notePairs++}
  for(const split of ["fit","cal","audit"]){
   const h=coverage[split];for(let n=1;n<=6;n++)for(let k=0;k<n;k++)assert(h[n+"/"+k]===4*counts[split]*(split==="audit"?9:6),"ordinal imbalance");
  }
  checks.rootDisjoint=roots.size;return {checks,coverage};
 }
 return {families,heldout,actions,repairs,primes,counts,layouts,MAX,cert,dataset,qualify,gate,expectedValue,localTruth,compose,appendValid,rng};
};