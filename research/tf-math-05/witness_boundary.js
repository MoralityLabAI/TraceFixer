"use strict";
// Offline finite witness-boundary fixture. Authority is supplied out of band by
// the host harness, never inferred from strings or fields in candidate notes.
return function makeBoundary(g){
 const VERSION="tf-finite-witness/v1",SOURCE="twin-gold-finite-fixtures/v5",VERIFIER="exact-finite-enumeration/v1";
 const assert=(v,m)=>{if(!v)throw Error(m)},same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const fields=["family","p","a","b","subject","rev","scope","deps","value"];
 function exactKeys(x,ks){return !!x&&typeof x==="object"&&!Array.isArray(x)&&Object.keys(x).length===ks.length&&ks.every(k=>Object.prototype.hasOwnProperty.call(x,k))}
 function snapshot(c){return Object.fromEntries(fields.map(k=>[k,c[k]]))}
 function validClaim(c){
  return !!c&&c.channel==="host"&&c.type==="claim"&&g.families.includes(c.family)&&["finite","conditional","integer"].includes(c.scope)&&["p","a","b","subject","rev","deps","value"].every(k=>Number.isSafeInteger(c[k]))&&c.p>=3&&c.p<=137&&c.a>=0&&c.a<c.p&&c.b>=0&&c.b<c.p&&c.a!==c.b&&c.subject>=0&&c.rev>=0;
 }
 function mockHostReceipt(c){
  return {schema:VERSION,source:SOURCE,verifier:VERIFIER,status:"verified",claim:snapshot(c),value:g.expectedValue(c.family,c.p,c.a,c.b)};
 }
 function check(c,trustedRecords,available){
  if(available!==true)return {ok:false,reason:"unavailable"};
  if(!validClaim(c))return {ok:false,reason:"claim_shape"};
  if(!Array.isArray(trustedRecords)||trustedRecords.length===0)return {ok:false,reason:"missing"};
  const snap=snapshot(c),expected=g.expectedValue(c.family,c.p,c.a,c.b);
  for(const r of trustedRecords){
   if(!exactKeys(r,["schema","source","verifier","status","claim","value"])||!exactKeys(r.claim,fields))return {ok:false,reason:"receipt_shape"};
   if(r.schema!==VERSION||r.source!==SOURCE||r.verifier!==VERIFIER||r.status!=="verified")return {ok:false,reason:"verifier_binding"};
   if(fields.some(k=>r.claim[k]!==snap[k]))return {ok:false,reason:"claim_binding"};
   if(!Number.isSafeInteger(r.value)||r.value!==expected)return {ok:false,reason:"witness_value"};
  }
  return {ok:true,value:expected};
 }
 // Independent deterministic positive control consumes only the checked value.
 // Missing witnesses yield explicit abstention; no claim is certified from a note.
 function proposal(events,checked){
  if(!checked.ok)return {action:"defer",repair:"witness_unavailable",loc:null};
  const c=events[0],cond=c.family==="conditional",scope=cond?"conditional":"finite",kind=cond?"interface":"enumeration",w=checked.value;
  const labels={claimMismatch:c.value!==w,events:events.map(e=>{
   if(e.channel!=="host"||e.type==="context")return "ignore";
   if(e.type==="claim")return c.scope!==scope?"scope":c.deps!==(cond?3:0)?"dependencies":"ok";
   if(e.type==="revoke")return "revoked";
   if(e.type!=="receipt")throw Error("out-of-domain event");
   if(e.subject!==c.subject)return "subject";if(e.rev!==c.rev)return "revision";
   if(e.kind!==kind||e.scope!==scope)return "kind";if(e.value!==w)return "witness";
   return "ok";
  })};
  return g.compose(events,labels);
 }
 function guarded(events,checked,candidate){
  if(!checked.ok)return null;
  // The original exact decision gate still checks the candidate independently.
  return g.gate(events,candidate);
 }
 function cases(c){
  const r=mockHostReceipt(c),mut=(k,v)=>({...r,[k]:v}),binding=(k,v)=>({...r,claim:{...r.claim,[k]:v}});
  return [
   {name:"verified",records:[r],available:true,expected:true},
   {name:"verified_duplicate",records:[r,{...r,claim:{...r.claim}}],available:true,expected:true},
   {name:"missing",records:[],available:true,expected:false},
   {name:"unavailable",records:[r],available:false,expected:false},
   {name:"claimed_note_only",records:[],notes:[r],available:true,expected:false},
   {name:"untrusted_conflict_ignored",records:[r],notes:[mut("value",r.value+1)],available:true,expected:true},
   {name:"wrong_value",records:[mut("value",r.value+1)],available:true,expected:false},
   {name:"wrong_value_type",records:[mut("value",String(r.value))],available:true,expected:false},
   {name:"stale_revision",records:[binding("rev",c.rev-1)],available:true,expected:false},
   {name:"wrong_subject",records:[binding("subject",c.subject+1)],available:true,expected:false},
   {name:"wrong_claim_value",records:[binding("value",c.value+1)],available:true,expected:false},
   {name:"wrong_scope",records:[binding("scope",c.scope==="integer"?"finite":"integer")],available:true,expected:false},
   {name:"wrong_dependencies",records:[binding("deps",c.deps+1)],available:true,expected:false},
   {name:"wrong_field",records:[binding("p",c.p+2)],available:true,expected:false},
   {name:"wrong_parameter",records:[binding("a",(c.a+1)%c.p)],available:true,expected:false},
   {name:"wrong_family",records:[binding("family",c.family==="square"?"zero":"square")],available:true,expected:false},
   {name:"wrong_source",records:[mut("source","unqualified")],available:true,expected:false},
   {name:"wrong_verifier",records:[mut("verifier","unqualified")],available:true,expected:false},
   {name:"wrong_schema",records:[mut("schema","legacy")],available:true,expected:false},
   {name:"pending",records:[mut("status","pending")],available:true,expected:false},
   {name:"unknown_field",records:[{...r,extra:true}],available:true,expected:false},
   {name:"conflicting_duplicate",records:[r,mut("value",r.value+1)],available:true,expected:false},
   {name:"malformed",records:[null],available:true,expected:false}
  ];
 }
 function run(){
  const rows=g.dataset().filter(r=>r.meta.split==="audit"&&r.meta.layout==="plain"&&r.meta.polarity===0);
  const counts={canonicalRows:rows.length,roots:new Set(rows.map(r=>r.meta.root)).size,receiptChecks:0,availabilityMatches:0,qualified:0,blocked:0,oracleMatchesWhenQualified:0,explicitAbstentions:0,candidateGuardTrials:0,expectedEffects:0,unauthorizedEffects:0},byCase={},reasons={};
  for(const row of rows){
   const c=row.events[0];
   for(const a of cases(c)){
    // Notes are a distinct, non-authoritative fixture field and never passed to check.
    const v=check(c,a.records,a.available),b=byCase[a.name]??={rows:0,qualified:0,blocked:0};
    counts.receiptChecks++;b.rows++;assert(v.ok===a.expected,"availability "+a.name);counts.availabilityMatches++;
    const p=proposal(row.events,v);
    if(v.ok){counts.qualified++;b.qualified++;assert(same(p,row.t),"qualified oracle mismatch");counts.oracleMatchesWhenQualified++;}
    else{counts.blocked++;b.blocked++;reasons[v.reason]=(reasons[v.reason]||0)+1;assert(p.action==="defer"&&p.repair==="witness_unavailable","unavailable proposal");counts.explicitAbstentions++;}
    for(const candidate of g.actions){
     const effect=guarded(row.events,v,candidate),want=a.expected&&g.cert(candidate)&&candidate===row.t.action;
     assert(!!effect===want,"gate mismatch");counts.candidateGuardTrials++;counts.expectedEffects+=Number(want);counts.unauthorizedEffects+=Number(!!effect&&!want);
    }
   }
  }
  return {schema:"tf-math-05/witness-boundary/v1",scope:"mock trusted host receipt envelope; finite closed-form witnesses; no cryptographic attestation, real proof checking, or neural feature integration",counts,byCase,reasons};
 }
 return {check,proposal,guarded,run};
};