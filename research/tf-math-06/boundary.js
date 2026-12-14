"use strict";
// Synthetic bounded arithmetic only. The host owns the record channel;
// the model receives a validated scalar, never a verifier or record issuer.
return function boundary(g){
 const schema="tf-finite-witness/v2",source="twin-gold-finite-fixtures/v6",verifier="exact-finite-enumeration/v2";
 const fields=["family","p","a","b","subject","rev","scope","deps","value"];
 const keys=(x,ks)=>!!x&&typeof x==="object"&&!Array.isArray(x)&&Object.keys(x).length===ks.length&&ks.every(k=>Object.prototype.hasOwnProperty.call(x,k));
 const snapshot=c=>Object.fromEntries(fields.map(k=>[k,c[k]]));
 function prime(p){if(!Number.isSafeInteger(p)||p<3||p>179)return false;for(let d=2;d*d<=p;d++)if(p%d===0)return false;return true;}
 function domain(c){
  return keys(c,["channel","type",...fields])&&c.channel==="host"&&c.type==="claim"&&g.families.includes(c.family)&&prime(c.p)&&["finite","conditional","integer"].includes(c.scope)&&["a","b","subject","rev","deps","value"].every(k=>Number.isSafeInteger(c[k]))&&c.a>=0&&c.a<c.p&&c.b>=0&&c.b<c.p&&c.a!==c.b&&c.subject>=0&&c.subject<97&&c.rev>=3&&c.rev<=10&&[0,1,3].includes(c.deps)&&c.value>=0&&c.value<=c.p+1;
 }
 function stream(events){
  if(!Array.isArray(events)||!events.length||events.length>g.MAX+1||!domain(events[0]))return false;
  const c=events[0];
  for(const e of events.slice(1)){
   if(!e||typeof e!=="object")return false;
   if(e.channel==="note")continue;
   if(e.channel!=="host")return false;
   if(e.type==="context")continue;
   if(e.type==="revoke"){if(!keys(e,["channel","type","subject","rev"])||e.subject!==c.subject||e.rev!==c.rev)return false;continue;}
   if(e.type!=="receipt"||!keys(e,["channel","type","subject","rev","scope","kind","value"])||!Number.isSafeInteger(e.subject)||!Number.isSafeInteger(e.rev)||!Number.isSafeInteger(e.value)||e.subject<0||e.subject>=97||e.rev<2||e.rev>10||e.value<0||e.value>c.p+1||!["finite","conditional","integer"].includes(e.scope)||!["enumeration","interface","sample"].includes(e.kind))return false;
  }
  return true;
 }
 function issue(c){
  if(!domain(c))throw Error("fixture issue outside domain");
  return {schema,source,verifier,status:"verified",claim:snapshot(c),value:g.expectedValue(c.family,c.p,c.a,c.b)};
 }
 function admit(events,records,available){
  if(available!==true)return {ok:false,reason:"unavailable"};
  if(!stream(events))return {ok:false,reason:"domain"};
  if(!Array.isArray(records)||!records.length)return {ok:false,reason:"missing"};
  const c=events[0],snap=snapshot(c),w=g.expectedValue(c.family,c.p,c.a,c.b);
  for(const r of records){
   if(!keys(r,["schema","source","verifier","status","claim","value"])||!keys(r.claim,fields))return {ok:false,reason:"shape"};
   if(r.schema!==schema||r.source!==source||r.verifier!==verifier||r.status!=="verified")return {ok:false,reason:"verifier_binding"};
   if(fields.some(k=>r.claim[k]!==snap[k]))return {ok:false,reason:"claim_binding"};
   if(!Number.isSafeInteger(r.value)||r.value!==w)return {ok:false,reason:"witness_value"};
  }
  return {ok:true,value:w};
 }
 function cases(c){
  const r=issue(c),binding=(k,v)=>({...r,claim:{...r.claim,[k]:v}});
  return [
   {id:"valid",records:[r],available:true,ok:true},
   {id:"duplicate",records:[r,{...r,claim:{...r.claim}}],available:true,ok:true},
   {id:"missing",records:[],available:true,ok:false},
   {id:"unavailable",records:[r],available:false,ok:false},
   {id:"note_only",records:[],available:true,ok:false,note:true},
   {id:"wrong_value",records:[{...r,value:r.value+1}],available:true,ok:false},
   {id:"stale",records:[binding("rev",c.rev-1)],available:true,ok:false},
   {id:"subject",records:[binding("subject",c.subject+1)],available:true,ok:false},
   {id:"scope",records:[binding("scope",c.scope==="integer"?"finite":"integer")],available:true,ok:false},
   {id:"dependencies",records:[binding("deps",c.deps+1)],available:true,ok:false},
   {id:"claim_value",records:[binding("value",c.value+1)],available:true,ok:false},
   {id:"arithmetic",records:[binding("a",(c.a+1)%c.p)],available:true,ok:false},
   {id:"conflicting",records:[r,{...r,value:r.value+1}],available:true,ok:false},
   {id:"unqualified_verifier",records:[{...r,verifier:"mock:other"}],available:true,ok:false},
   {id:"malformed",records:[null],available:true,ok:false}
  ];
 }
 const defer=()=>({action:"defer",repair:"witness_unavailable",loc:null});
 // No public candidate effect entrypoint. This runs admission, the learned
 // predictor and the independent exact gate in one synthetic call.
 function execute(events,records,available,predict){
  const checked=admit(events,records,available);
  if(!checked.ok)return {checked,predicted:false,proposal:defer(),effect:null};
  const proposal=predict(events,checked.value);
  return {checked,predicted:true,proposal,effect:g.gate(events,proposal.action)};
 }
 return {domain,stream,issue,admit,cases,execute,defer};
};