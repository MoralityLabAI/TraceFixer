"use strict";
// Exact anchor adapter extends the prior local experiment's measurement only.
// The host admission path, optimizer, sampling and original metrics are unchanged.
return function loadStrong(source,g,b,ml,prior){
 const edits=[
 ['unchangedTargetFeatures:0,unchangedTargetPrediction:0}',
  'unchangedTargetFeatures:0,unchangedTargetPrediction:0,distinctPairs:0,distinctOriginalCorrect:0,distinctAfterCorrect:0,distinctRegression:0}'],
 ['const rec=t=>{t.pairs++;',
  'const distinct=unchanged&&faults.slice(0,i).every(f=>f.j!==target.j);const rec=t=>{t.distinctPairs+=Number(distinct);t.distinctOriginalCorrect+=Number(distinct&&beforeCorrect);t.distinctAfterCorrect+=Number(distinct&&afterCorrect);t.distinctRegression+=Number(distinct&&beforeCorrect&&!afterCorrect);t.pairs++;'],
 ['let combinedRows=0,combinedJoint=0;',
  'let combinedRows=0,combinedJoint=0;const emptyBits=()=>({events:0,eventExact:0,trajectories:0,trajectoryExact:0,defects:0,defectRepairPointer:0,predicates:Array.from({length:8},()=>[0,0,0,0])});const strong={all:emptyBits(),byFamily:{},byRoot:{}};'],
 ['if(r.meta.combined){combinedRows++;combinedJoint+=Number(same(proposal(r),r.t))}',
  'if(r.meta.combined){combinedRows++;combinedJoint+=Number(same(proposal(r),r.t))}const groups=[strong.all,strong.byFamily[r.meta.f]??=emptyBits(),strong.byRoot[r.meta.root]??=emptyBits()];let trajectoryExact=true;const actual=proposal(r);for(const s of groups){s.trajectories++;if(r.t.action==="defer"&&r.t.loc!==null){s.defects++;s.defectRepairPointer+=Number(actual.repair===r.t.repair&&actual.loc===r.t.loc&&actual.action===r.t.action)}}for(let j=0;j<t.length;j++){if(!t[j])continue;let exact=true;for(const k of active[r.events[j].type]){const x=t[j][k],y=z[j][k],idx=x?(y?0:3):(y?2:1);for(const s of groups)s.predicates[k][idx]++;if(x!==y)exact=false;}for(const s of groups){s.events++;s.eventExact+=Number(exact)}trajectoryExact&&=exact;}for(const s of groups)s.trajectoryExact+=Number(trajectoryExact);'],
 ['const cf=counters(audit,m),domain=domainTests(audit.find(r=>canonical(r)&&r.meta.v==="clean"));',
  'const cf=counters(audit,m),domain=domainTests(audit.find(r=>canonical(r)&&r.meta.v==="clean"));const st=strong.all,ct=cf.totals;const rates=Object.fromEntries(names.map((n,k)=>{const [tp,tn,fp,fn]=st.predicates[k];return [n,{tp,tn,fp,fn,precision:tp+fp?tp/(tp+fp):null,recall:tp+fn?tp/(tp+fn):null}]}));const supported=Object.values(rates).filter(r=>r.tp+r.fn>0);Object.assign(checks,{predicatePrecision:supported.every(r=>r.precision!==null&&r.precision>=.99),predicateRecall:supported.every(r=>r.recall>=.99),eventBits:st.eventExact/st.events>=.99,trajectoryBits:st.trajectoryExact/st.trajectories>=.99,defectRepairPointer:st.defectRepairPointer/st.defects>=.99,laterRecall:ct.pairs>0&&(ct.pairs-ct.hiddenMissesBefore)/ct.pairs>=.99&&(ct.pairs-ct.hiddenMissesPersist-ct.newMisses)/ct.pairs>=.99,distinctRegression:ct.distinctPairs>0&&ct.distinctRegression===0});strong.rates=rates;strong.predicateOrder=names;strong.confusionOrder=["tp","tn","fp","fn"];'],
 ['schema:"tf-math-06/integrated-local-v1"','schema:"tf-math-07/strong-local-v1"'],
 ['admission,domain,counterfactual:cf,modelCalls','admission,domain,strong,counterfactual:cf,modelCalls']
 ];
 for(const [a,b] of edits){if(source.split(a).length!==2)throw Error("strong anchor "+a);source=source.replace(a,b)}
 return new Function(source)()(g,b,ml,prior);
};