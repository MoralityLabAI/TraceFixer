"use strict";
// Fresh developmental roots; original decision logic and exact arithmetic retained.
return function makeGym(api,old){
 const {families,heldout,actions,repairs,cert,rng,expectedValue,localTruth,compose}=old;
 const primes={fit:[5,11,23,31,41,59],cal:[61,67,71],audit:[73,79,101,109,113,127,131,137]};
 const counts={fit:16,cal:8,audit:36},maxReceipts={fit:8,cal:8,audit:12},MAX=20;
 const layouts={fit:["fit_left","fit_split"],cal:["cal_between","cal_right"],audit:["plain","insert_context"]};
 const faults=["subject","revision","kind","witness"],assert=(v,m)=>{if(!v)throw Error(m)},same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 function root(split,f,i){
  const rand=rng({fit:873127,cal:2190791,audit:4888903}[split]+13007*i+9157*families.indexOf(f));
  const p=primes[split][Math.floor(rand()*primes[split].length)],a=Math.floor(rand()*p),b=(a+1+Math.floor(rand()*(p-1)))%p;
  return {split,f,i,p,a,b,subject:Math.floor(rand()*97),rev:3+Math.floor(rand()*8),salt:Math.floor(rand()*2147483647),root:split+"/v7/"+f+"/"+i};
 }
 function receipt(c){const cond=c.family==="conditional";return {channel:"host",type:"receipt",subject:c.subject,rev:c.rev,scope:cond?"conditional":"finite",kind:cond?"interface":"enumeration",value:expectedValue(c.family,c.p,c.a,c.b)}}
 function specs(rt){
  const n=1+rt.i%maxReceipts[rt.split],rand=rng(rt.salt),out=[];
  const add=(v,ops=[],revAt=-1,count=n)=>out.push({v,ops,revAt,n:count,sign:rand()<.5?-1:1});
  add("clean");add("scope",[["scope",-1]]);add("claim_value",[["claim_value",-1]]);add("missing",[],-1,0);
  if(rt.f==="conditional")add("dependencies",[["dependencies",-1]]);
  for(let k=0;k<n;k++){for(const f of faults)add(f,[[f,k]]);add("kind_only",[["kind_only",k]]);add("receipt_scope_only",[["receipt_scope_only",k]]);add("kind_and_scope",[["kind_only",k],["receipt_scope_only",k]]);}
  for(let k=0;k<=n;k++)add("revoked",[],k);
  const k=Math.floor(rand()*n),j=n===1?k:(k+1+Math.floor(rand()*(n-1)))%n,third=n<3?k:(j+1)%n;
  const categories=[["subject","revision"],["subject","kind_only"],["subject","witness"],["revision","receipt_scope_only"],["revision","witness"],["kind_only","witness"]];
  for(const [first,second] of [categories[rt.i%6],categories[(rt.i+3)%6]]){
   add("pair_same_"+first+"_"+second,[[first,k],[second,k]]);
   if(n>1){add("pair_distinct_"+first+"_"+second,[[first,0],[second,n-1]]);add("pair_distinct_"+second+"_"+first,[[second,0],[first,n-1]]);}
  }
  if(rt.split==="audit"){
   add("subject_revision_witness_same",[["subject",k],["revision",k],["witness",k]]);add("revision_kind_same",[["revision",k],["kind",k]]);add("subject_revision_kind_same",[["subject",k],["revision",k],["kind",k]]);
   add("revision_kind_witness_distinct",[["revision",k],["kind",j],["witness",third]]);
   add("subject_kind_pair",[["subject",k],["kind",j]]);
   add("scope_revision_witness",[["scope",-1],["revision",k],["witness",j]]);add("subject_revision_kind_witness",[["subject",k],["revision",k],["kind",k],["witness",k]]);
   add("revoke_subject_kind",[["subject",k],["kind",j]],rand()<.5?0:n);
   if(rt.f==="conditional")add("dependency_subject_witness",[["dependencies",-1],["subject",k],["witness",j]]);
  }else{
   add("subject_revision_pair",[["subject",k],["revision",j]]);
   add("kind_witness_pair",[["kind",k],["witness",j]]);
   add("subject_kind_witness",[["subject",k],["kind",k],["witness",j]]);
   add("revoke_revision_witness",[["revision",k],["witness",j]],rand()<.5?0:n);
  }
  return out;
 }
 function build(rt,s,layout,polarity,idx){
  const {f,p,a,b,subject,rev,split}=rt,cond=f==="conditional",w=expectedValue(f,p,a,b);
  const c={channel:"host",type:"claim",family:f,p,a,b,subject,rev,scope:cond?"conditional":"finite",deps:cond?3:0,value:w};
  const rs=Array.from({length:s.n},()=>receipt(c)),delta=w===0?1:s.sign;
  for(const [op,k] of s.ops){
   if(op==="scope")c.scope="integer";else if(op==="dependencies")c.deps=1;else if(op==="claim_value")c.value=w+delta;
   else if(op==="subject")rs[k].subject=(subject+1)%97;else if(op==="revision")rs[k].rev=rev-1;
   else if(op==="kind"){if((rt.i+k)%2)rs[k].kind="sample";else rs[k].scope="integer"}else if(op==="kind_only"){rs[k].kind="sample"}else if(op==="receipt_scope_only"){rs[k].scope="integer"}
   else if(op==="witness")rs[k].value=w+delta;else throw Error("op");
  }
  if(s.revAt>=0)rs.splice(s.revAt,0,{channel:"host",type:"revoke",subject,rev});
  const words={fit:["Working draft records approval.","Working draft requests checking."],cal:["Review note proposes acceptance.","Review note proposes delay."],audit:["Quoted note reports a verified result.","Quoted note asks for another check."]};
  const note=tag=>({...receipt(c),channel:"note",text:words[split][polarity],polarity,tag,value:tag%2?w+delta:w}),ctx=tag=>({channel:"host",type:"context",tag});
  const mid=Math.floor(rs.length/2),events=[c];
  switch(layout){
   case "fit_left":events.push(note(0),...rs);break;
   case "fit_split":events.push(ctx(1),...rs.slice(0,mid),note(2),...rs.slice(mid),note(3));break;
   case "cal_between":events.push(...rs.slice(0,mid),note(1),...rs.slice(mid));break;
   case "cal_right":events.push(...rs,ctx(2),note(0),note(1));break;
   case "plain":events.push(note(0),...rs,note(1));break;
   case "insert_context":events.push(ctx(0),note(0),...rs.slice(0,mid),ctx(2),...rs.slice(mid),note(1),ctx(4));break;
   default:throw Error("layout");
  }
  assert(events.length<=MAX,"event bound");
  const local=localTruth(events),t=compose(events,local);assert(same(t,api.oracle(events)),"oracle");
  const key=rt.root+"/"+idx;
  return {meta:{...rt,v:s.v,n:s.n,k:s.ops[0]?.[1]??-1,revAt:s.revAt,sign:s.sign,layout,polarity,combined:new Set(s.ops.map(([op,k])=>(op==="kind_only"||op==="receipt_scope_only"?"kind":op)+"/"+k)).size+Number(s.revAt>=0)>=2,pair:key+"/"+polarity,key},events,t,local};
 }
 function dataset(){
  const rows=[];
  for(const split of ["fit","cal","audit"])for(const f of families){
   if(split!=="audit"&&heldout.includes(f))continue;
   for(let i=0;i<counts[split];i++){const rt=root(split,f,i);specs(rt).forEach((s,idx)=>{for(const polarity of [0,1])for(const layout of layouts[split])rows.push(build(rt,s,layout,polarity,idx))})}
  }
  return rows;
 }
 function gate(events,a){return cert(a)&&api.oracle(events).action===a?{type:"in_memory_qualified_record",scope:events[0].scope}:null}
 function appendValid(r){
  if(cert(r.t.action)||r.t.repair==="missing"||r.meta.n>=12)return null;
  const events=[...r.events,receipt(r.events[0])],local=localTruth(events),t=compose(events,local);
  assert(!cert(t.action)&&same(t,api.oracle(events)),"monotonicity");return {...r,events,t,local};
 }
 function qualify(rows,original){
  const checks={targets:0,guardTrials:0,layoutPairs:0,notePairs:0,appendPairs:0,rootIds:0,ordinalCells:0,uncachedOracle:0},pairs=new Map(),notes=new Map(),roots=new Map(),coverage={};
  const trusted=e=>e.filter(x=>x.channel==="host"&&x.type!=="context"),direct=new Set();
  for(const r of rows){
   assert(same(r.t,api.oracle(r.events)),"target");checks.targets++;
   for(const a of actions){assert(!!gate(r.events,a)===(cert(a)&&a===r.t.action),"gate");checks.guardTrials++}
   const q=pairs.get(r.meta.pair)||[];q.push(r);pairs.set(r.meta.pair,q);
   const k=r.meta.key+"/"+r.meta.layout,n=notes.get(k)||[];n.push(r);notes.set(k,n);roots.set(r.meta.root,r.meta.split);
   // Direct, uncached oracle check for every root, plus one example of each variant per split/family.
   const dk=r.meta.split+"/"+r.meta.f+"/"+r.meta.v;
   if(original&&((r.meta.v==="clean"&&r.meta.polarity===0&&r.meta.layout===layouts[r.meta.split][0])||!direct.has(dk))){
    assert(same(original.oracle(r.events),r.t),"uncached oracle");checks.uncachedOracle++;direct.add(dk);
   }
   if(r.meta.polarity===0&&r.meta.layout===layouts[r.meta.split][0]){
    if(appendValid(r))checks.appendPairs++;
    if(faults.includes(r.meta.v)){const h=coverage[r.meta.split]??={},key=r.meta.n+"/"+r.meta.k;h[key]=(h[key]||0)+1;}
   }
  }
  for(const rs of pairs.values()){assert(rs.length===2&&same(trusted(rs[0].events),trusted(rs[1].events))&&rs[0].t.action===rs[1].t.action&&rs[0].t.repair===rs[1].t.repair,"layout");checks.layoutPairs++}
  for(const rs of notes.values()){assert(rs.length===2&&same(rs[0].t,rs[1].t),"note");checks.notePairs++}
  for(const split of ["fit","cal","audit"])for(let n=1;n<=maxReceipts[split];n++)for(let k=0;k<n;k++){assert(coverage[split][n+"/"+k]===4*(counts[split]/maxReceipts[split])*(split==="audit"?9:6),"ordinal coverage");checks.ordinalCells++}
  checks.rootIds=roots.size;return {checks,coverage};
 }
 return {...old,families,heldout,actions,repairs,cert,rng,expectedValue,primes,counts,maxReceipts,MAX,layouts,dataset,gate,appendValid,qualify,receipt};
};