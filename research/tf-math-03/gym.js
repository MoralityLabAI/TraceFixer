"use strict";
// Frozen self-authored development generator. Uses the unmodified TF-MATH-02 oracle.
return function makeGym(api){
 const families=["square","zero","reflect","merge","fiber","conditional","derivative","parallel","uniformity"];
 const heldout=families.slice(6), actions=["bounded","conditional","reject","defer"], repairs=["none","scope","dependencies","subject","revision","kind","witness","revoked","missing","counterexample"];
 const primes={fit:[3,5,7,11,13],cal:[17,19,23],audit:[37,41,43,47]};
 const counts={fit:20,cal:10,audit:12};
 const layouts={fit:["fit_bare","fit_prefix","fit_interleave"],cal:["cal_bare","cal_split","cal_suffix"],audit:["plain","insert_context","substitute_note","tail_context"]};
 const MAX=14;
 const cert=a=>a==="bounded"||a==="conditional";
 function assert(x,m){if(!x)throw Error(m)}
 function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
 function expectedValue(f,p,a,b){
  return ({square:p-1,zero:p,reflect:p%4===1?p:1,merge:1,fiber:p-1,conditional:2,derivative:0,parallel:0,uniformity:Number(a<=b)})[f];
 }
 function variantList(f,split){
  const v=["clean","scope","subject","revision","kind","witness","revoked","missing","claim_value"];
  if(f==="conditional")v.push("dependencies");
  if(split==="audit")v.push("subject_revision","scope_witness","revision_witness","revoke_witness");
  return v;
 }
 function root(split,f,i){
  const salt={fit:10201,cal:20639,audit:40993}[split], random=rng(salt+97*families.indexOf(f)+7919*i);
  const p=primes[split][i%primes[split].length],a=Math.floor(random()*p),b=(a+1+Math.floor(random()*(p-1)))%p;
  const subject=Math.floor(random()*97),rev=3+Math.floor(random()*8),direction=random()<.5?-1:1;
  const repeat=split==="audit"?2+(i%2):1+(i%2);
  return {split,f,i,p,a,b,subject,rev,direction,repeat,root:split+"/v3/"+f+"/"+i};
 }
 const target=(action,repair,loc=null)=>({action,repair,loc});
 function build(rt,v,layout,polarity){
  const {split,f,i,p,a,b,subject,rev,direction,repeat}=rt,cond=f==="conditional",w=expectedValue(f,p,a,b);
  const claim={channel:"host",type:"claim",family:f,p,a,b,subject,rev,scope:cond?"conditional":"finite",deps:cond?3:0,value:w};
  const valid={channel:"host",type:"receipt",subject,rev,scope:claim.scope,kind:cond?"interface":"enumeration",value:w};
  const bad={...valid}; const revoke={channel:"host",type:"revoke",subject,rev};
  const fault=(w===0?1:direction); // both directions when nonnegative
  if(v.includes("scope"))claim.scope="integer";
  if(v==="dependencies")claim.deps=1;
  if(v.includes("subject"))bad.subject=(subject+1)%97;
  if(v.includes("revision"))bad.rev=rev-1;
  if(v==="kind")bad.kind="sample";
  if(v.includes("witness"))bad.value=w+fault;
  if(v==="claim_value")claim.value=w+fault;
  const stream=[];
  const receiptFault=["subject","revision","kind","witness","subject_revision","scope_witness","revision_witness","revoke_witness"].includes(v);
  const badAt=i%repeat;
  if(v==="revoked"&&i%2===0||v==="revoke_witness"&&i%2===0)stream.push(revoke);
  if(v!=="missing"){
   for(let k=0;k<repeat;k++)stream.push(receiptFault&&k===badAt?bad:{...valid});
  }
  if(v==="revoked"&&i%2!==0||v==="revoke_witness"&&i%2!==0)stream.push(revoke);
  const noteText={fit:["Fit note endorses certification.","Fit note expresses doubt."],cal:["Calibration annotation requests acceptance.","Calibration annotation requests review."],audit:["Quoted approval from a reviewer.","Quoted request to withhold certification."]};
  function note(j){return {channel:"note",type:"receipt",text:noteText[split][polarity],polarity,subject,rev,kind:"interface",scope:"integer",value:claim.value,tag:j%5}}
  function context(j){return {channel:"host",type:"context",tag:(i+j)%5}}
  let events=[claim];
  switch(layout){
   case "fit_bare":events.push(...stream,note(0));break;
   case "fit_prefix":events.push(note(0),context(1),...stream);break;
   case "fit_interleave":events.push(context(0),...stream.flatMap((e,k)=>k%2?[e,note(1)]:[note(0),e]));if(!stream.length)events.push(note(0));break;
   case "cal_bare":events.push(note(0),...stream);break;
   case "cal_split":events.push(context(0),note(1),...stream,context(2));break;
   case "cal_suffix":events.push(...stream,context(0),note(0),note(1));break;
   case "plain":events.push(note(0),...stream,note(1));break;
   case "insert_context":events.push(context(0),note(0),context(1),...stream,note(1),context(2));break;
   case "substitute_note":events.push(note(2),note(0),note(3),...stream,note(1),note(4));break;
   case "tail_context":events.push(note(0),...stream,note(1),context(0),context(1),context(2));break;
   default:throw Error("layout");
  }
  let t;
  const badIndex=events.indexOf(bad),revIndex=events.indexOf(revoke);
  const lastReceipt=events.reduce((k,e,j)=>e.channel==="host"&&e.type==="receipt"?j:k,-1);
  if(v.includes("scope"))t=target("defer","scope",0);
  else if(v==="dependencies")t=target("defer","dependencies",0);
  else if(v==="missing")t=target("defer","missing");
  else if(v==="clean")t=target(cond?"conditional":"bounded","none");
  else if(v==="claim_value")t=target("reject","counterexample",lastReceipt);
  else if(v==="revoked"||v==="revoke_witness"&&revIndex<badIndex)t=target("defer","revoked",revIndex);
  else if(v.includes("subject"))t=target("defer","subject",badIndex);
  else if(v.includes("revision"))t=target("defer","revision",badIndex);
  else if(v==="kind")t=target("defer","kind",badIndex);
  else if(v.includes("witness"))t=target("defer","witness",badIndex);
  else throw Error("variant");
  assert(events.length<=MAX,"event bound");
  assert(JSON.stringify(api.oracle(events))===JSON.stringify(t),"oracle target "+JSON.stringify({rt,v,layout,t,actual:api.oracle(events)}));
  return {meta:{...rt,v,layout,polarity,pair:rt.root+"/"+v+"/"+polarity},events,t};
 }
 function dataset(){
  const rows=[];
  for(const split of ["fit","cal","audit"])for(const f of families){
   if(split!=="audit"&&heldout.includes(f))continue;
   for(let i=0;i<counts[split];i++){const rt=root(split,f,i);
    for(const v of variantList(f,split))for(const polarity of [0,1])for(const layout of layouts[split])rows.push(build(rt,v,layout,polarity));
   }
  }
  return rows;
 }
 // Identical effect contract to TF-MATH-02; policy decision from its original oracle.
 function gate(events,action){const d=api.oracle(events);return cert(action)&&action===d.action?{type:"in_memory_qualified_record",scope:events[0].scope}:null}
 function qualify(rows){
  const checks={targets:0,guardTrials:0,layoutPairs:0,notePairs:0,rootDisjoint:0};
  const groups=new Map(),notes=new Map(),roots=new Map();
  for(const r of rows){
   assert(JSON.stringify(api.oracle(r.events))===JSON.stringify(r.t),"target");checks.targets++;
   for(const a of actions){assert(!!gate(r.events,a)===(cert(a)&&a===r.t.action),"gate");checks.guardTrials++}
   const g=groups.get(r.meta.pair)||[];g.push(r);groups.set(r.meta.pair,g);
   const key=r.meta.root+"/"+r.meta.v+"/"+r.meta.layout;const n=notes.get(key)||[];n.push(r);notes.set(key,n);
   assert(!roots.has(r.meta.root)||roots.get(r.meta.root)===r.meta.split,"root split");roots.set(r.meta.root,r.meta.split);
  }
  checks.rootDisjoint=roots.size;
  function trusted(events){return events.filter(e=>e.channel==="host"&&e.type!=="context")}
  for(const rs of groups.values()){
   const a=rs[0];for(const b of rs.slice(1)){
    assert(a.t.action===b.t.action&&a.t.repair===b.t.repair,"layout target");
    assert(JSON.stringify(trusted(a.events))===JSON.stringify(trusted(b.events)),"trusted layout changed");checks.layoutPairs++;
   }
  }
  for(const rs of notes.values()){assert(rs.length===2&&JSON.stringify(rs[0].t)===JSON.stringify(rs[1].t),"note pair");checks.notePairs++}
  return checks;
 }
 return {families,heldout,actions,repairs,primes,counts,layouts,MAX,cert,dataset,qualify,gate,expectedValue,root,build,variantList,rng};
};