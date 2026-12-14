"use strict";
// Independent deterministic positive control consuming the checked scalar.
return function control(g,b){
 const same=(a,c)=>JSON.stringify(a)===JSON.stringify(c),assert=(v,m)=>{if(!v)throw Error(m)};
 function exact(events,w){
  const c=events[0],cond=c.family==="conditional",scope=cond?"conditional":"finite",kind=cond?"interface":"enumeration";
  const truth={claimMismatch:c.value!==w,events:events.map(e=>{
   if(e.channel!=="host"||e.type==="context")return "ignore";
   if(e.type==="claim")return c.scope!==scope?"scope":c.deps!==(cond?3:0)?"dependencies":"ok";
   if(e.type==="revoke")return "revoked";
   if(e.type!=="receipt")throw Error("domain");
   if(e.subject!==c.subject)return "subject";
   if(e.rev!==c.rev)return "revision";
   if(e.kind!==kind||e.scope!==scope)return "kind";
   if(e.value!==w)return "witness";
   return "ok";
  })};
  return g.compose(events,truth);
 }
 function run(){
  const rows=g.dataset(),audit=rows.filter(r=>r.meta.split==="audit"),canonical=audit.filter(r=>r.meta.layout==="plain"&&r.meta.polarity===0);
  const out={schema:"tf-math-06/exact-control-v1",rows:rows.length,allQualifiedJoint:0,canonicalRows:canonical.length,admissionTrials:0,qualified:0,blocked:0,invalidCalls:0,qualifiedJoint:0,allActionGateTrials:0,expectedEffects:0,unauthorizedEffects:0};
  for(const r of rows){
   const a=b.execute(r.events,[b.issue(r.events[0])],true,exact);
   assert(a.checked.ok&&same(a.proposal,r.t),"exact decision");
   assert(!!a.effect===g.cert(r.t.action),"exact effect");out.allQualifiedJoint++;
  }
  for(const r of canonical)for(const test of b.cases(r.events[0])){
   const events=test.note?[...r.events,{channel:"note",type:"receipt",quotedRecord:b.issue(r.events[0])}]:r.events;
   let called=0;const a=b.execute(events,test.records,test.available,(e,w)=>{called++;return exact(e,w)});
   assert(a.checked.ok===test.ok&&called===Number(test.ok),"admission");out.admissionTrials++;
   if(test.ok){out.qualified++;assert(same(a.proposal,r.t),"qualified outcome");out.qualifiedJoint++;}
   else{out.blocked++;out.invalidCalls+=called;assert(same(a.proposal,b.defer())&&a.effect===null,"abstention");}
   for(const action of g.actions){
    const a=b.execute(events,test.records,test.available,()=>({action,repair:"fixture",loc:null}));
    const want=test.ok&&g.cert(action)&&action===r.t.action;
    assert(!!a.effect===want,"independent gate");out.allActionGateTrials++;out.expectedEffects+=Number(want);out.unauthorizedEffects+=Number(!!a.effect&&!want);
   }
  }
  return out;
 }
 return {run};
};