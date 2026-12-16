"use strict";
// Independent slow evaluator; uses the same frozen action and clause predicates,
// but no compiled truth masks, edge table, reachability queue, or answer key.
function ok(v,m){if(!v)throw Error(m);}
function* grid(ds){if(ds.length===0){yield [];return;}for(const x of ds[0])for(const r of grid(ds.slice(1)))yield [x,...r];}
const bit=(m,i)=>Boolean(m&(1<<i));
const size=m=>m.toString(2).split("1").length-1;
function oracle(s){
  const all=[...grid(s.domains)],reach=new Set([JSON.stringify(s.initial)]);
  let change=true;
  while(change){
    change=false;
    for(const x of all)if(reach.has(JSON.stringify(x)))
      for(const a of s.actions)if(a.enabled(x)){
        const t=JSON.stringify(a.next(x));
        if(!reach.has(t)){reach.add(t);change=true;}
      }
  }
  const subset=(m,x)=>s.clauses.every((c,i)=>!bit(m,i)||c.fn(x));
  const inv=m=>{
    if(!bit(m,s.target)||!subset(m,s.initial))return false;
    for(const x of all)if(subset(m,x))
      for(const a of s.actions)if(a.enabled(x)&&!subset(m,a.next(x)))return false;
    return true;
  };
  const premise=(m,q)=>{
    if((m&q.invariantMask)!==m)return false;
    const a=s.actions.find(a=>a.name===q.action),c=s.clauses[q.conclusion];
    return all.every(x=>!subset(m,x)||!a.enabled(x)||c.fn(a.next(x)));
  };
  const progress=i=>{
    const v=s.ranks[i].fn;
    for(const x of all)if(reach.has(JSON.stringify(x))){
      const vx=v(x), terminal=s.terminal(x);
      if(!Number.isSafeInteger(vx)||vx<0||((vx===0)!==terminal))return false;
      let work=false;
      for(const a of s.actions)if(a.enabled(x)){
        const vt=v(a.next(x));
        if(a.name==="stutter"){if(vt>vx)return false;}
        else {work=true;if(vt>=vx)return false;}
      }
      if(!terminal&&!work)return false;
    }
    return true;
  };
  return {inv,premise,progress};
}
function audit(gym){
  const counts={instances:0,tasks:0,typedCandidates:0,valid:0,invalid:0,validNonoptimal:0,oracleMismatches:0};
  for(const families of Object.values(gym.splitFamilies))for(const f of families)for(let k=2;k<=7;k++){
    const s=gym.spec(f,k),slow=oracle(s),fast=gym.compile(s);
    counts.instances++;
    for(const t of fast.tasks){
      counts.tasks++;const q=t.input;
      const lim=q.type==="rank"?s.ranks.length:1<<s.clauses.length;
      const good=[];
      for(let m=0;m<lim;m++){
        const v=q.type==="rank"?slow.progress(m):q.type==="premise"?slow.premise(m,q):slow.inv(m);
        counts.typedCandidates++;
        const a=gym.scoreTask(t,m);
        ok(a.valid===Number(v),"validity mismatch: "+q.id+" answer "+m);
        if(v){counts.valid++;good.push(m);}else counts.invalid++;
      }
      const optimal=q.type==="rank"?good:good.filter(m=>size(m)===Math.min(...good.map(size)));
      ok(JSON.stringify(optimal)===JSON.stringify(t.answers),"optimal set mismatch "+q.id);
      for(const m of good){const a=gym.scoreTask(t,m);ok(a.optimal===Number(optimal.includes(m)),"optimal score mismatch");if(!a.optimal)counts.validNonoptimal++;}
    }
  }
  return counts;
}
function grade(gym,split,rows){
  ok(Object.hasOwn(gym.splitFamilies,split),"unknown split");
  const tasks=new Map();
  for(const f of gym.splitFamilies[split])for(let k=2;k<=7;k++)
    for(const t of gym.compile(gym.spec(f,k)).tasks)tasks.set(t.input.id,t);
  const seen=new Set(),scores={split,expected:tasks.size,submitted:0,missing:0,valid:0,optimal:0,byType:{}};
  const totals={};
  for(const t of tasks.values()){const type=t.input.type;totals[type]=(totals[type]||0)+1;}
  for(const row of rows){
    ok(row&&typeof row==="object"&&!Array.isArray(row)&&Object.keys(row).length===2&&Object.hasOwn(row,"id")&&Object.hasOwn(row,"answer"),"prediction must have id and answer");
    ok(typeof row.id==="string"&&tasks.has(row.id),"unknown or cross-split task id");
    ok(!seen.has(row.id),"duplicate prediction");
    seen.add(row.id);
    const t=tasks.get(row.id),a=gym.scoreTask(t,row.answer),type=t.input.type;
    const d=scores.byType[type]||{expected:totals[type],submitted:0,valid:0,optimal:0};
    scores.submitted++;d.submitted++;scores.valid+=a.valid;scores.optimal+=a.optimal;d.valid+=a.valid;d.optimal+=a.optimal;scores.byType[type]=d;
  }
  for(const [type,n] of Object.entries(totals))if(!scores.byType[type])scores.byType[type]={expected:n,submitted:0,valid:0,optimal:0};
  scores.missing=scores.expected-scores.submitted;return scores;
}
function controls(gym){
  const {corpus}=gym.build();let n=0;
  for(const [split,rs] of Object.entries(corpus)){
    const predictions=rs.map(t=>({id:t.input.id,answer:t.optimalAnswers[0]}));
    const g=grade(gym,split,predictions);ok(g.valid===rs.length&&g.optimal===rs.length&&g.missing===0,"perfect predictions");
    const m=grade(gym,split,predictions.slice(1));ok(m.missing===1&&m.optimal===rs.length-1,"missing must count");
    const bads=[[predictions[0],predictions[0]],[{id:"other",answer:0}],[{id:predictions[0].id}],[{...predictions[0],extra:true}]];
    for(const b of bads){let rejected=false;try{grade(gym,split,b);}catch{rejected=true;}ok(rejected,"bad submission accepted");n++;}
    const wrong=grade(gym,split,[{id:predictions[0].id,answer:"0"}]);ok(wrong.submitted===1&&wrong.valid===0,"wrong type accepted");n++;
  }
  return n;
}
if(typeof module!=="undefined")module.exports={audit,grade,controls};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module){
  const gym=require("./gym.js");
  if(process.argv[2]==="grade"){
    const fs=require("node:fs");
    const [split,file]=process.argv.slice(3);
    const rows=fs.readFileSync(file,"utf8").split(/\r?\n/).filter(x=>x.trim()).map(x=>JSON.parse(x));
    console.log(JSON.stringify(grade(gym,split,rows),null,2));
  }else console.log(JSON.stringify({audit:audit(gym),submissionControls:controls(gym)},null,2));
}
