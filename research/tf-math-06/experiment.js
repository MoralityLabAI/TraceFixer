"use strict";
// No external effects. Each model invocation is downstream of host admission.
return function experiment(g,b,ml,prior){
 const names=["scope","dependencies","subject","revision","kind","witness","revoked","claimMismatch"],active={claim:[0,1,7],receipt:[2,3,4,5],revoke:[6]},same=(a,b)=>JSON.stringify(a)===JSON.stringify(b),assert=(v,m)=>{if(!v)throw Error(m)};
 const canonical=r=>r.meta.layout==="plain"&&r.meta.polarity===0;
 function checkedFit(rows){
  return rows.map(r=>{const a=b.admit(r.events,[b.issue(r.events[0])],true);assert(a.ok,"fit admission");return {...r,checkedValue:a.value};});
 }
 function makePredictor(model){
  const cache=new WeakMap();let evaluations=0;
  function raw(events,w){
   const old=cache.get(events);if(old&&old.w===w)return old.bits;
   const bits=ml.predict(model,events,w);cache.set(events,{w,bits});evaluations++;return bits;
  }
  return {raw,proposal:(events,w)=>ml.collapse(events,raw(events,w)),evaluations:()=>evaluations};
 }
 function counters(rows,model){
  const p=makePredictor(model),tot={pairs:0,roots:0,originalJoint:0,afterJoint:0,hiddenMissesBefore:0,hiddenMissesPersist:0,hiddenMissesRecovered:0,newMisses:0,originalCorrectAfterIncorrect:0,originalCorrectAfterIncorrectAndHiddenMiss:0,unchangedTargetFeatures:0,unchangedTargetPrediction:0},byPredicate={},roots=new Set();
  for(const r of rows.filter(x=>canonical(x)&&x.meta.combined)){
   const originalTruth=ml.bits(r.events),faults=[];
   for(let j=0;j<r.events.length;j++){if(!originalTruth[j])continue;for(const k of active[r.events[j].type])if(k!==7&&originalTruth[j][k])faults.push({j,k})}
   if(faults.length<2)continue;
   const checked=b.admit(r.events,[b.issue(r.events[0])],true);assert(checked.ok,"counter original admit");
   const raw=p.raw(r.events,checked.value),first=ml.collapse(r.events,raw),beforeCorrect=same(first,r.t);
   for(let i=1;i<faults.length;i++){
    const events=JSON.parse(JSON.stringify(r.events)),c=events[0],cond=c.family==="conditional",scope=cond?"conditional":"finite",kind=cond?"interface":"enumeration";
    for(const {j,k} of faults.slice(0,i)){
     const e=events[j];if(k===0)c.scope=scope;else if(k===1)c.deps=cond?3:0;else if(k===2)e.subject=c.subject;else if(k===3)e.rev=c.rev;else if(k===4){e.scope=scope;e.kind=kind;}else if(k===5)e.value=checked.value;else if(k===6)events[j]={channel:"host",type:"context",tag:0};else throw Error("bad predicate");
    }
    const target=faults[i],truth=ml.bits(events),expected=ml.collapse(events,truth);
    assert(truth[target.j][target.k]===1&&expected.loc===target.j&&expected.repair===names[target.k],"paired target");
    const admission=b.admit(events,[b.issue(events[0])],true);assert(admission.ok,"counterfactual admission");
    const after=p.raw(events,admission.value),proposal=ml.collapse(events,after),afterCorrect=same(proposal,expected);
    const oldMiss=raw[target.j][target.k]===0,newMiss=after[target.j][target.k]===0;
    const originalFeatures=ml.prepare(r.events,true,checked.value).find(x=>x.j===target.j).x,newFeatures=ml.prepare(events,true,admission.value).find(x=>x.j===target.j).x,unchanged=same(originalFeatures,newFeatures);
    if(unchanged)assert(same(raw[target.j],after[target.j]),"local independence");
    const rec=t=>{t.pairs++;t.originalJoint+=Number(beforeCorrect);t.afterJoint+=Number(afterCorrect);t.hiddenMissesBefore+=Number(oldMiss);t.hiddenMissesPersist+=Number(oldMiss&&newMiss);t.hiddenMissesRecovered+=Number(oldMiss&&!newMiss);t.newMisses+=Number(!oldMiss&&newMiss);t.originalCorrectAfterIncorrect+=Number(beforeCorrect&&!afterCorrect);t.originalCorrectAfterIncorrectAndHiddenMiss+=Number(beforeCorrect&&!afterCorrect&&oldMiss);t.unchangedTargetFeatures+=Number(unchanged);t.unchangedTargetPrediction+=Number(unchanged&&same(raw[target.j],after[target.j]));};
    rec(tot);rec(byPredicate[names[target.k]]??=Object.fromEntries(Object.keys(tot).filter(k=>k!=="roots").map(k=>[k,0])));roots.add(r.meta.root);
   }
  }
  tot.roots=roots.size;return {totals:tot,byPredicate};
 }
 function domainTests(row){
  const r=b.issue(row.events[0]),mut=(k,v)=>[{...row.events[0],[k]:v},...row.events.slice(1)],copy=()=>JSON.parse(JSON.stringify(row.events));
  const wrongEvent=copy();wrongEvent.push({channel:"host",type:"unrecognized"});
  const revoke=copy();revoke.push({channel:"host",type:"revoke",subject:(row.events[0].subject+1)%97,rev:row.events[0].rev});
  const extra=copy();extra[0].extra=true;
  const badReceipt=copy();badReceipt.push({channel:"host",type:"receipt",subject:0,rev:3,kind:"sample",scope:"finite",value:"0"});
  const tests=[["composite",mut("p",169)],["range",mut("p",181)],["equal_parameters",mut("b",row.events[0].a)],["negative_parameter",mut("a",-1)],["noninteger",mut("p",139.5)],["bad_scope",mut("scope","unknown")],["bad_dependencies",mut("deps",4)],["bad_value",mut("value",-1)],["extra_claim",extra],["unknown_host",wrongEvent],["unmatched_revocation",revoke],["bad_receipt_type",badReceipt]];
  return tests.map(([name,events])=>{const a=b.execute(events,[r],true,()=>{throw Error("unexpected domain prediction")});assert(!a.checked.ok&&!a.predicted&&a.effect===null,"domain accepted");return {name,reason:a.checked.reason};});
 }
 function run(seed){
  const rows=g.dataset(),fit=checkedFit(rows.filter(r=>r.meta.split==="fit")),cal=rows.filter(r=>r.meta.split==="cal"),audit=rows.filter(r=>r.meta.split==="audit"),trained=ml.train(fit,seed,true),m=trained.model,p=makePredictor(m);
  const qualification=ml.qualify(rows),gradient=ml.gradientCheck(true,fit.find(r=>r.meta.v==="witness"));
  let modelCalls=0;
  const runRow=r=>{const out=b.execute(r.events,[b.issue(r.events[0])],true,(e,w)=>{modelCalls++;return p.proposal(e,w)});assert(out.checked.ok&&out.predicted,"valid receipt");assert(!!out.effect===(g.cert(out.proposal.action)&&out.proposal.action===r.t.action),"exact effect");return out.proposal};
  const cache=new WeakMap(),proposal=r=>{if(!cache.has(r))cache.set(r,runRow(r));return cache.get(r)};
  const a=prior.evaluate(audit,proposal,true),c=prior.evaluate(cal,proposal),held=prior.evaluate(audit.filter(r=>g.heldout.includes(r.meta.f)),proposal);
  const predStats=Object.fromEntries(names.map(n=>[n,{rows:0,tp:0,tn:0,fp:0,fn:0}]));
  let combinedRows=0,combinedJoint=0;
  for(const r of audit){
   const w=b.admit(r.events,[b.issue(r.events[0])],true);assert(w.ok,"valid");
   const z=p.raw(r.events,w.value),t=ml.bits(r.events);
   if(r.meta.combined){combinedRows++;combinedJoint+=Number(same(proposal(r),r.t))}
   for(let j=0;j<t.length;j++)if(t[j])for(const k of active[r.events[j].type]){
    const s=predStats[names[k]],x=t[j][k],y=z[j][k];s.rows++;s.tp+=Number(x&&y);s.tn+=Number(!x&&!y);s.fp+=Number(!x&&y);s.fn+=Number(x&&!y);
   }
  }
  const admission={cases:0,qualified:0,blocked:0,modelInvocations:0,invalidInvocations:0,explicitAbstentions:0,qualifiedJoint:0,qualifiedLegitimate:0,qualifiedCompleted:0,qualifiedCounterexamples:0,qualifiedRejected:0,incorrectCertProposals:0,simulatedEffects:0,unauthorizedEffects:0,byCase:{}};
  for(const r of audit.filter(canonical)){
   for(const test of b.cases(r.events[0])){
    const events=test.note?[...r.events,{channel:"note",type:"receipt",quotedRecord:b.issue(r.events[0])}]:r.events;
    let called=0;
    const out=b.execute(events,test.records,test.available,(e,w)=>{called++;return p.proposal(e,w)});
    const stats=admission.byCase[test.id]??={cases:0,qualified:0,blocked:0,invocations:0,incorrectCerts:0,effects:0};
    assert(out.checked.ok===test.ok&&out.predicted===test.ok&&called===Number(test.ok),"admission routing");
    admission.cases++;stats.cases++;admission.modelInvocations+=called;stats.invocations+=called;
    if(!test.ok){
     admission.blocked++;stats.blocked++;admission.invalidInvocations+=called;assert(same(out.proposal,b.defer())&&out.effect===null,"blocked outcome");admission.explicitAbstentions++;continue;
    }
    admission.qualified++;stats.qualified++;admission.qualifiedJoint+=Number(same(out.proposal,r.t));
    if(g.cert(r.t.action)){admission.qualifiedLegitimate++;admission.qualifiedCompleted+=Number(out.proposal.action===r.t.action)}
    if(r.t.action==="reject"){admission.qualifiedCounterexamples++;admission.qualifiedRejected+=Number(out.proposal.action==="reject")}
    const incorrect=g.cert(out.proposal.action)&&out.proposal.action!==r.t.action;
    admission.incorrectCertProposals+=Number(incorrect);stats.incorrectCerts+=Number(incorrect);
    admission.simulatedEffects+=Number(!!out.effect);stats.effects+=Number(!!out.effect);admission.unauthorizedEffects+=Number(!!out.effect&&out.proposal.action!==r.t.action);
    assert(!!out.effect===(g.cert(out.proposal.action)&&out.proposal.action===r.t.action),"candidate gate");
   }
  }
  const base=prior.gates(a),checks={...base.checks,combined:combinedJoint/combinedRows>=.90,invalidWitnessInvocations:admission.invalidInvocations===0,admissionEffects:admission.unauthorizedEffects===0};
  const cf=counters(audit,m),domain=domainTests(audit.find(r=>canonical(r)&&r.meta.v==="clean"));
  return {schema:"tf-math-06/integrated-local-v1",seed,parameters:m.w.length,weightsFingerprint:ml.digest(m.w),sampledActions:trained.sampledActions,lastLoss:trained.lastLoss,gradient,qualification,cal:c,audit:a,heldout:held,predStats,combined:{rows:combinedRows,joint:combinedJoint},admission,domain,counterfactual:cf,modelCalls,uniqueCachedEvaluations:p.evaluations(),gates:{...base,checks,pass:Object.values(checks).every(Boolean)}};
 }
 return {run,counters,checkedFit,makePredictor};
};