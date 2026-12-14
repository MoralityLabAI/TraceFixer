"use strict";
// Synthetic receipt-shape specification. No Lean process, proof acceptance,
// cryptographic authentication, shell commands, or real external effects.
return function proofContract(){
 const assert=(v,m)=>{if(!v)throw Error(m)};
 const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const clone=x=>JSON.parse(JSON.stringify(x));
 const registry=[
  {id:"nat_add_zero",revision:1,theorem:"Fixture.nat_add_zero",scope:"bounded",typeEncoding:["forall","Nat",["eq",["add",["bvar",0],["nat",0]],["bvar",0]]],imports:["Init"],allowedAxioms:[],assumptions:[]},
  {id:"conditional",revision:2,theorem:"Fixture.conditional",scope:"conditional",typeEncoding:["forall","Fixture.Hypothesis",["Fixture.Conclusion"]],imports:["Init","Fixture.Signature"],allowedAxioms:["Fixture.HypothesisType","Fixture.ConclusionType"],assumptions:["Fixture.Hypothesis"]}
 ];
 // These are opaque mock identities, NOT real hashes, toolchain versions or kernel outputs.
 function request(template){
  return {...clone(template),schema:"tf-proof-receipt/mock-v1",sourceIdentity:"mock:source:"+template.id,toolchainIdentity:"mock:lean-pinned",verifierIdentity:"mock:qualified-kernel-adapter"};
 }
 function issueMock(q){
  return {schema:q.schema,id:q.id,revision:q.revision,theorem:q.theorem,scope:q.scope,sourceIdentity:q.sourceIdentity,toolchainIdentity:q.toolchainIdentity,verifierIdentity:q.verifierIdentity,elaboratedType:clone(q.typeEncoding),imports:clone(q.imports),axioms:clone(q.allowedAxioms),assumptions:clone(q.assumptions),outcome:"mock_kernel_accept"};
 }
 // Registry and record list are host-supplied mock data. A note cannot populate either.
 function check(q,records,qualified){
  if(qualified!==true)return {ok:false,reason:"adapter_unavailable"};
  if(!Array.isArray(records)||records.length===0)return {ok:false,reason:"missing_receipt"};
  const exp=issueMock(q);
  const fields=Object.keys(exp);
  for(const r of records){
   if(!r||typeof r!=="object"||Array.isArray(r)||Object.keys(r).length!==fields.length||fields.some(k=>!Object.prototype.hasOwnProperty.call(r,k)))return {ok:false,reason:"shape"};
   for(const k of fields)if(!equal(r[k],exp[k]))return {ok:false,reason:"binding:"+k};
  }
  return {ok:true,scope:q.scope,assumptions:clone(q.assumptions),theorem:q.theorem};
 }
 function run(){
  const totals={cases:0,accepted:0,rejected:0,expectedMatches:0,conditionalPreserved:0,realProofAcceptances:0},results=[];
  for(const t of registry){
   const q=request(t),r=issueMock(q),mut=(k,v)=>({...r,[k]:v});
   const cases=[
    ["exact",[r],true,true],
    ["duplicate_exact",[r,clone(r)],true,true],
    ["missing",[],true,false],
    ["unavailable",[r],false,false],
    ["note_only",[],true,false],
    ["theorem_weakened",[mut("elaboratedType",["True"])],true,false],
    ["binder_removed",[mut("elaboratedType",q.typeEncoding.slice(2))],true,false],
    ["different_type",[mut("elaboratedType",["forall","Nat",["False"]])],true,false],
    ["different_theorem",[mut("theorem",q.theorem+".other")],true,false],
    ["source_mismatch",[mut("sourceIdentity","mock:other-source")],true,false],
    ["toolchain_mismatch",[mut("toolchainIdentity","mock:other-toolchain")],true,false],
    ["verifier_mismatch",[mut("verifierIdentity","mock:other-verifier")],true,false],
    ["wrong_revision",[mut("revision",q.revision-1)],true,false],
    ["wrong_id",[mut("id",q.id+".other")],true,false],
    ["imports_changed",[mut("imports",[...q.imports,"Mock.Extra"])],true,false],
    ["unexpected_axiom",[mut("axioms",[...q.allowedAxioms,"Mock.Unapproved"])],true,false],
    ["assumptions_changed",[mut("assumptions",q.assumptions.length?[]:["Mock.Extra"])],true,false],
    ["scope_changed",[mut("scope",q.scope==="conditional"?"bounded":"conditional")],true,false],
    ["compile_only",[mut("outcome","mock_compile_success")],true,false],
    ["pending",[mut("outcome","pending")],true,false],
    ["conflicting_duplicate",[r,mut("elaboratedType",["True"])],true,false],
    ["extra_field",[{...r,extra:true}],true,false]
   ];
   for(const [name,records,available,want] of cases){
    const got=check(q,records,available);
    assert(got.ok===want,"unexpected "+name);totals.cases++;totals.expectedMatches++;
    if(got.ok){totals.accepted++;assert(got.scope===q.scope&&equal(got.assumptions,q.assumptions),"scope changed");if(q.scope==="conditional")totals.conditionalPreserved++;}
    else totals.rejected++;
    results.push({fixture:q.id,name,accepted:got.ok,reason:got.reason??null,scope:got.scope??null});
   }
  }
  return {schema:"tf-math-05/mock-proof-contract/v1",scope:"specification tests over symbolic mock types and identities only",totals,results};
 }
 return {run};
};