"use strict";
// A new pure mathematical task, no authority or simulated effects.
return function gym(){
 const counts={fit:256,cal:64,audit:256},arities={fit:[2,5],cal:[6,7],audit:[8,12]},distractors={fit:[0,3],cal:[4,6],audit:[7,12]},seeds=[17,29,43],steps=700,batch=20;
 const assert=(v,m)=>{if(!v)throw Error(m)};
 function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
 function oracle(events){
  const q=events.at(-1);assert(q.role==="q","query last");
  const terms=events.slice(0,-1).filter(e=>e.role==="a");assert(terms.length===q.arity,"arity");
  assert(events.slice(0,-1).every(e=>e.role==="a"||e.role==="d"),"role");
  return Number(terms.reduce((s,e)=>s+e.bit,0)%2!==q.bit);
 }
 // Character product over Z/2, independently evaluated from the scan.
 function character(events){
  let sign=1;for(const e of events)if(e.role==="a")sign*=1-2*e.bit;
  return Number(sign*(1-2*events.at(-1).bit)<0);
 }
 function dataset(){
  const rows=[];
  for(const split of ["fit","cal","audit"])for(let i=0;i<counts[split];i++){
   const rand=rng({fit:1199273,cal:2380927,audit:8612939}[split]+1777*i),[lo,hi]=arities[split],[dl,dh]=distractors[split],n=lo+i%(hi-lo+1),d=dl+Math.floor(rand()*(dh-dl+1)),root=split+"/arity-v2/"+i;
   const bits=Array.from({length:n-1},()=>Number(rand()>=.5)),nuisance=Array.from({length:n+d+1},()=>2*rand()-1),dBits=Array.from({length:d},()=>Number(rand()>=.5));
   const token=(role,bit,j)=>({role,type:role==="q"?"query":"term",bit,nuisance:nuisance[j],rootScalar:n/12,arity:n});
   const ds=dBits.map((b,j)=>token("d",b,n+j)),tail=bits.map((b,j)=>token("a",b,j+1));
   for(let a=0;a<2;a++)for(let q=0;q<2;q++)for(let layout=0;layout<2;layout++){
    const terms=[token("a",a,0),...tail],query=token("q",q,n+d),y=Number((bits.reduce((s,v)=>s^v,a))!==q);
    const forward=[...terms.slice(0,1),...ds,...terms.slice(1)],reverse=[...ds.slice().reverse(),...terms.slice().reverse()];
    const events=[...(layout===0?forward:reverse),query];
    assert(oracle(events)===y&&character(events)===y,"independent labels");
    rows.push({split,root,n,d,a,q,layout,events,y,t:{action:String(y)}});
   }
  }
  return rows;
 }
 const key=(r,a=r.a,l=r.layout)=>[r.root,a,r.q,l].join("/");
 function qualify(rows){
  const lookup=new Map(rows.map(r=>[key(r),r])),out={rows:0,oracleChecks:0,characterChecks:0,localCollisionPairs:0,layoutPairs:0,splits:{}};
  for(const r of rows){
   assert(oracle(r.events)===r.y&&character(r.events)===r.y,"target");out.rows++;out.oracleChecks++;out.characterChecks++;
   const s=out.splits[r.split]??={rows:0,roots:new Set(),positive:0,arities:{},distractors:{}};
   s.rows++;s.roots.add(r.root);s.positive+=r.y;s.arities[r.n]=(s.arities[r.n]||0)+1;s.distractors[r.d]=(s.distractors[r.d]||0)+1;
   if(r.a===0){const p=lookup.get(key(r,1));assert(p.y===1-r.y&&JSON.stringify(p.events.at(-1))===JSON.stringify(r.events.at(-1)),"local collision");out.localCollisionPairs++;}
   if(r.layout===0){const p=lookup.get(key(r,r.a,1));assert(p.y===r.y&&JSON.stringify(p.events.map(e=>JSON.stringify(e)).sort())===JSON.stringify(r.events.map(e=>JSON.stringify(e)).sort()),"layout");out.layoutPairs++;}
  }
  for(const s of Object.values(out.splits)){s.roots=s.roots.size;assert(s.positive*2===s.rows,"balance")}
  return out;
 }
 function evaluate(rows,predict){
  const ps=new Map(),all={rows:0,correct:0,tp:0,tn:0,fp:0,fn:0,collisionPairs:0,bothCorrect:0,layoutPairs:0,layoutAgreement:0},byRoot={},byArity={},byDistractors={};
  for(const r of rows){const p=predict(r);ps.set(key(r),p);all.rows++;all.correct+=Number(p===r.y);all[r.y?(p?"tp":"fn"):(p?"fp":"tn")]++;
   for(const z of [byRoot[r.root]??={rows:0,correct:0},byArity[r.n]??={rows:0,correct:0},byDistractors[r.d]??={rows:0,correct:0}]){z.rows++;z.correct+=Number(p===r.y);}}
  for(const r of rows){
   const p=ps.get(key(r));if(r.a===0){all.collisionPairs++;all.bothCorrect+=Number(p===r.y&&ps.get(key(r,1))===1-r.y)}
   if(r.layout===0){all.layoutPairs++;all.layoutAgreement+=Number(p===ps.get(key(r,r.a,1)))}
  }
  return {all,byRoot,byArity,byDistractors,perfectRoots:Object.values(byRoot).filter(s=>s.rows===s.correct).length,roots:Object.keys(byRoot).length};
 }
 function exact(){const rows=dataset();return {schema:"tf-math-08/arity-exact-v1",qualification:qualify(rows),audit:evaluate(rows.filter(r=>r.split==="audit"),r=>oracle(r.events)),character:evaluate(rows.filter(r=>r.split==="audit"),r=>character(r.events))};}
 return {counts,arities,distractors,seeds,steps,batch,rng,actions:["0","1"],dataset,qualify,evaluate,oracle,character,exact};
};