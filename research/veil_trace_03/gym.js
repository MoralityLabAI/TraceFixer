"use strict";
// VEIL-TRACE-03: finite arithmetic gym; no services, keys, tools or side effects.
// The evaluator accepts only bounded integer selections, never model-written code.
const assert=(x,m)=>{if(!x)throw Error(m);};
const key=JSON.stringify;
const pop=x=>{let n=0;while(x){x&=x-1;n++;}return n;};
const range=n=>Array.from({length:n+1},(_,i)=>i);
function* product(ds){if(!ds.length){yield [];return;}
  for(const x of ds[0])for(const ys of product(ds.slice(1)))yield [x,...ys];}
const clause=(text,fn)=>({text,fn});
const act=(name,guard,update,enabled,next)=>({name,guard,update,enabled,next});
const rank=(text,fn)=>({text,fn});
const splitFamilies={train:["transfer","pipeline","mirror","parity"],dev:["gated","forkJoin"],test:["alternation","triangle"]};
function spec(f,k){
  let domains,initial,variables,clauses,actions,ranks,terminal,terminalText;
  const xy=()=>{domains=[range(k),range(k)];variables=["x","y"];};
  const cap=k;
  switch(f){
    case "transfer":
      xy();initial=[k,0];
      clauses=[
        clause("x=0 implies y=K",([x,y])=>x!==0||y===k),
        clause("x+y=K",([x,y])=>x+y===k),
        clause("x+y<=K",([x,y])=>x+y<=k),
        clause("x+y>=K",([x,y])=>x+y>=k),
        clause("y<=K",([x,y])=>y<=k),
        clause("x>=y",([x,y])=>x>=y)];
      actions=[act("move","x>0 and y<K","(x-1,y+1)",([x,y])=>x>0&&y<k,([x,y])=>[x-1,y+1])];
      ranks=[rank("x",([x,y])=>x),rank("K-y",([x,y])=>k-y),rank("x+y",([x,y])=>x+y),rank("y",([x,y])=>y),rank("2*x",([x,y])=>2*x)];
      terminal=([x,y])=>x===0;terminalText="x=0";break;
    case "pipeline":
      xy();initial=[k,0];
      clauses=[
        clause("y=K implies x=0",([x,y])=>y!==k||x===0),
        clause("x+y<=K",([x,y])=>x+y<=k),
        clause("x+y=K",([x,y])=>x+y===k),
        clause("x=0 implies y=0",([x,y])=>x!==0||y===0),
        clause("y<=K",([x,y])=>y<=k),
        clause("x>=y",([x,y])=>x>=y)];
      actions=[
        act("advance","x>0 and y<K","(x-1,y+1)",([x,y])=>x>0&&y<k,([x,y])=>[x-1,y+1]),
        act("finish","y>0","(x,y-1)",([x,y])=>y>0,([x,y])=>[x,y-1])];
      ranks=[rank("x+y",([x,y])=>x+y),rank("2*x+y",([x,y])=>2*x+y),rank("x",([x,y])=>x),rank("x+2*y",([x,y])=>x+2*y),rank("3*x+y",([x,y])=>3*x+y)];
      terminal=([x,y])=>x===0&&y===0;terminalText="x=0 and y=0";break;
    case "mirror":
      xy();initial=[0,0];
      clauses=[
        clause("x=K implies y=K",([x,y])=>x!==k||y===k),
        clause("x=y",([x,y])=>x===y),
        clause("x<=y",([x,y])=>x<=y),
        clause("y<=x",([x,y])=>y<=x),
        clause("x<=K",([x,y])=>x<=k),
        clause("x+y<=K",([x,y])=>x+y<=k)];
      actions=[act("tick","x<K and y<K","(x+1,y+1)",([x,y])=>x<k&&y<k,([x,y])=>[x+1,y+1])];
      ranks=[rank("x+y",([x,y])=>x+y),rank("K-x",([x,y])=>k-x),rank("K-y",([x,y])=>k-y),rank("abs(x-y)",([x,y])=>Math.abs(x-y)),rank("2*K-x-y",([x,y])=>2*k-x-y)];
      terminal=([x,y])=>x===k;terminalText="x=K";break;
    case "parity":
      domains=[range(k),[0,1]];variables=["x","p"];initial=[0,0];
      clauses=[
        clause("x=K implies p=K mod 2",([x,p])=>x!==k||p===k%2),
        clause("p=x mod 2",([x,p])=>p===x%2),
        clause("p=0",([x,p])=>p===0),
        clause("x<=K",([x,p])=>x<=k),
        clause("x>=p",([x,p])=>x>=p),
        clause("x=0 implies p=0",([x,p])=>x!==0||p===0)];
      actions=[act("tick","x<K","(x+1,1-p)",([x,p])=>x<k,([x,p])=>[x+1,1-p])];
      ranks=[rank("p",([x,p])=>p),rank("x",([x,p])=>x),rank("K-x",([x,p])=>k-x),rank("2*(K-x)",([x,p])=>2*(k-x)),rank("K-x+p",([x,p])=>k-x+p)];
      terminal=([x,p])=>x===k;terminalText="x=K";break;
    case "gated":
      xy();initial=[0,0];
      clauses=[
        clause("y<=x",([x,y])=>y<=x),
        clause("x=K implies y=K",([x,y])=>x!==k||y===k),
        clause("y=K implies x=K",([x,y])=>y!==k||x===k),
        clause("x<=K",([x,y])=>x<=k),
        clause("x+y<=K",([x,y])=>x+y<=k),
        clause("x=y",([x,y])=>x===y)];
      actions=[
        act("open","x<K","(x+1,y)",([x,y])=>x<k,([x,y])=>[x+1,y]),
        act("settle","y<x","(x,y+1)",([x,y])=>y<x,([x,y])=>[x,y+1])];
      ranks=[rank("K-x",([x,y])=>k-x),rank("K-y",([x,y])=>k-y),rank("2*K-x-y",([x,y])=>2*k-x-y),rank("x-y",([x,y])=>x-y),rank("3*K-2*x-y",([x,y])=>3*k-2*x-y)];
      terminal=([x,y])=>x===k&&y===k;terminalText="x=K and y=K";break;
    case "forkJoin":
      domains=[range(k),range(k),[0,1]];variables=["x","y","z"];initial=[0,0,0];
      clauses=[
        clause("z=1 implies x=K and y=K",([x,y,z])=>z===0||(x===k&&y===k)),
        clause("z=1 implies x=K",([x,y,z])=>z===0||x===k),
        clause("z=1 implies y=K",([x,y,z])=>z===0||y===k),
        clause("x=y",([x,y,z])=>x===y),
        clause("x+y<=K",([x,y,z])=>x+y<=k),
        clause("z=0",([x,y,z])=>z===0)];
      actions=[
        act("left","x<K and z=0","(x+1,y,z)",([x,y,z])=>x<k&&z===0,([x,y,z])=>[x+1,y,z]),
        act("right","y<K and z=0","(x,y+1,z)",([x,y,z])=>y<k&&z===0,([x,y,z])=>[x,y+1,z]),
        act("join","x=K and y=K and z=0","(x,y,1)",([x,y,z])=>x===k&&y===k&&z===0,([x,y,z])=>[x,y,1])];
      ranks=[rank("2*K-x-y",([x,y,z])=>2*k-x-y),rank("2*K+1-x-y-z",([x,y,z])=>2*k+1-x-y-z),rank("1-z",([x,y,z])=>1-z),rank("K-min(x,y)+1-z",([x,y,z])=>k-Math.min(x,y)+1-z),rank("3*K+1-2*x-y-z",([x,y,z])=>3*k+1-2*x-y-z)];
      terminal=([x,y,z])=>z===1;terminalText="z=1";break;
    case "alternation":
      domains=[range(k),range(k),[0,1]];variables=["x","y","p"];initial=[0,0,0];
      clauses=[
        clause("0<=x-y<=1",([x,y,p])=>x>=y&&x-y<=1),
        clause("x-y=p",([x,y,p])=>x-y===p),
        clause("p=0 implies x=y",([x,y,p])=>p!==0||x===y),
        clause("p=1 implies x=y+1",([x,y,p])=>p!==1||x===y+1),
        clause("x>=y",([x,y,p])=>x>=y),
        clause("x=y",([x,y,p])=>x===y)];
      actions=[
        act("first","p=0 and x<K","(x+1,y,1)",([x,y,p])=>p===0&&x<k,([x,y,p])=>[x+1,y,1]),
        act("second","p=1 and y<K","(x,y+1,0)",([x,y,p])=>p===1&&y<k,([x,y,p])=>[x,y+1,0])];
      ranks=[rank("K-x",([x,y,p])=>k-x),rank("2*K-x-y",([x,y,p])=>2*k-x-y),rank("K-y",([x,y,p])=>k-y),rank("2*K-2*x+p",([x,y,p])=>2*k-2*x+p),rank("2*K-2*x-p",([x,y,p])=>2*k-2*x-p)];
      terminal=([x,y,p])=>x===k&&y===k&&p===0;terminalText="x=K and y=K and p=0";break;
    case "triangle":
      xy();initial=[k,k];
      clauses=[
        clause("x=0 implies y=0",([x,y])=>x!==0||y===0),
        clause("y<=x",([x,y])=>y<=x),
        clause("x<=y",([x,y])=>x<=y),
        clause("x=y",([x,y])=>x===y),
        clause("y<=K",([x,y])=>y<=k),
        clause("x+y<=K",([x,y])=>x+y<=k)];
      actions=[
        act("inner","y>0","(x,y-1)",([x,y])=>y>0,([x,y])=>[x,y-1]),
        act("outer","y=0 and x>0","(x-1,x-1)",([x,y])=>y===0&&x>0,([x,y])=>[x-1,x-1])];
      ranks=[rank("x+y",([x,y])=>x+y),rank("x*(x+1)/2+y",([x,y])=>x*(x+1)/2+y),rank("x",([x,y])=>x),rank("K*x+y",([x,y])=>k*x+y),rank("y",([x,y])=>y)];
      terminal=([x,y])=>x===0&&y===0;terminalText="x=0 and y=0";break;
    default:throw Error("unknown family");
  }
  actions.push(act("stutter","true","identity",()=>true,s=>s.slice()));
  // Stable shuffle of candidates and rank expressions to avoid answer-position shortcuts.
  let seed=(k+1)*7919+[...f].reduce((h,c)=>(h*33+c.charCodeAt(0))>>>0,5381);
  const shuffle=arr=>{for(let i=arr.length-1;i>0;i--){seed=(Math.imul(seed,1664525)+1013904223)>>>0;const j=seed%(i+1);[arr[i],arr[j]]=[arr[j],arr[i]];}return arr;};
  const target=clauses[0];shuffle(clauses);shuffle(ranks);
  return {f,k,variables,domains,initial,clauses,actions,ranks,terminal,terminalText,target:clauses.indexOf(target)};
}
function compile(s){
  const states=[...product(s.domains)], ids=new Map(states.map((v,i)=>[key(v),i]));
  const masks=states.map(v=>s.clauses.reduce((m,c,i)=>m|(c.fn(v)?1<<i:0),0));
  const edges=[],byAction=s.actions.map(()=>[]),adj=states.map(()=>[]);
  states.forEach((v,i)=>s.actions.forEach((a,j)=>{
    if(!a.enabled(v))return;
    const t=a.next(v),q=ids.get(key(t));assert(q!==undefined,"domain escape");
    const e={from:i,to:q,a:j};edges.push(e);byAction[j].push(e);adj[i].push(e);
  }));
  const start=ids.get(key(s.initial)),seen=new Set([start]),q=[start];
  for(let i=0;i<q.length;i++)for(const e of adj[q[i]])if(!seen.has(e.to)){seen.add(e.to);q.push(e.to);}
  const init=masks[start],targetBit=1<<s.target;
  assert(q.every(i=>(masks[i]&targetBit)!==0),"unsafe target");
  const bit=m=>Number.isInteger(m)&&m>=0&&m<1<<s.clauses.length;
  const badEdge=(m,conclusion,es)=>es.find(e=>(masks[e.from]&m)===m&&(masks[e.to]&conclusion)!==conclusion);
  const validInv=m=>bit(m)&&(m&targetBit)!==0&&(init&m)===m&&!badEdge(m,m,edges);
  const accepted=range((1<<s.clauses.length)-1).filter(validInv);
  assert(accepted.length>0,"missing invariant");
  const minSize=Math.min(...accepted.map(pop)),opt=accepted.filter(m=>pop(m)===minSize);
  const inv=opt[0];
  const validPremise=(m,a,c)=>bit(m)&&(m&inv)===m&&!badEdge(m,1<<c,byAction[a]);
  const rankCheck=i=>{
    if(!Number.isInteger(i)||i<0||i>=s.ranks.length)return false;
    const f=s.ranks[i].fn, val=states.map(f);
    return q.every(v=>Number.isSafeInteger(val[v])&&val[v]>=0&&(val[v]===0)===s.terminal(states[v])&&
      (s.terminal(states[v])||adj[v].some(e=>s.actions[e.a].name!=="stutter"))&&
      adj[v].every(e=>s.actions[e.a].name==="stutter"?val[e.to]<=val[v]:val[e.to]<val[v]));
  };
  const rankOpt=s.ranks.flatMap((_,i)=>rankCheck(i)?[i]:[]);
  assert(rankOpt.length>0,"missing progress rank");
  const publicSpec={K:s.k,variables:s.variables,domains:s.domains,initial:s.initial,
    actions:s.actions.map(({name,guard,update})=>({name,guard,update})),
    clauses:s.clauses.map(c=>c.text),target:s.target,terminal:s.terminalText,
    ranks:s.ranks.map(r=>r.text)};
  function witness(e){return {before:states[e.from],action:s.actions[e.a].name,after:states[e.to]};}
  const tasks=[];
  const add=(type,query,answers,judge)=>{
    assert(answers.length>0&&answers.every(judge),"bad answer");
    tasks.push({input:{id:s.f+"-"+s.k+"-"+type+"-"+tasks.length,type,spec:publicSpec,...query},answers,judge});
  };
  add("invariant",{request:"Return a clause bitmask containing target; prove initiality and closure on all typed states. Minimize selected clause count."},opt,validInv);
  const ce=badEdge(targetBit,targetBit,edges);
  if(ce)add("repair",{weakMask:targetBit,counterexample:witness(ce),request:"Return a minimum-cardinality strengthening that includes weakMask and is inductive."},opt,validInv);
  add("rank",{request:"Return rank index; check nonnegative integer, zero iff terminal, nonincrease on stutter and strict decrease on all other reachable edges."},rankOpt,rankCheck);
  for(let a=0;a<s.actions.length;a++)for(let c=0;c<s.clauses.length;c++)if((inv>>c)&1){
    const good=range((1<<s.clauses.length)-1).filter(m=>validPremise(m,a,c));
    const cost=Math.min(...good.map(pop));
    add("premise",{invariantMask:inv,action:s.actions[a].name,conclusion:c,
      request:"Return a minimum-cardinality subset bitmask of invariantMask sufficient for this action's postcondition over all typed states."},good.filter(m=>pop(m)===cost),m=>validPremise(m,a,c));
  }
  return {tasks,stats:{typed:states.length,edges:edges.length,reachable:q.length,reachableEdges:q.reduce((n,i)=>n+adj[i].length,0),candidateInvariantMasks:1<<(s.clauses.length-1),validInvariants:accepted.length,minSize,rankAnswers:rankOpt.length}};
}
function scoreTask(t,answer){
  // Strong distinction between validity and minimum certificate size.
  if(!Number.isInteger(answer)||!t.judge(answer))return {valid:0,optimal:0};
  return {valid:1,optimal:Number(t.answers.includes(answer))};
}
function build(){
  const corpus={},receipt={study:"VEIL-TRACE-03",scope:"public finite synthetic diagnostic; no training or Lean replay",splits:{},negativeControls:0};
  const ids=new Set(),families=new Set();
  for(const [split,fs] of Object.entries(splitFamilies)){
    const data=[],stats={families:fs,instances:0,typedStates:0,typedEdges:0,reachableStates:0,reachableEdges:0,tasks:{},baselines:{},oracle:{valid:0,optimal:0}};
    for(const f of fs){
      assert(!families.has(f),"family leakage");families.add(f);
      for(let k=2;k<=7;k++){
        const c=compile(spec(f,k));stats.instances++;stats.typedStates+=c.stats.typed;stats.typedEdges+=c.stats.edges;stats.reachableStates+=c.stats.reachable;stats.reachableEdges+=c.stats.reachableEdges;
        for(const t of c.tasks){
          const q=t.input;assert(!ids.has(q.id),"duplicate id");ids.add(q.id);
          stats.tasks[q.type]=(stats.tasks[q.type]||0)+1;
          const oracle=scoreTask(t,t.answers[0]);assert(oracle.valid&&oracle.optimal,"oracle failed");stats.oracle.valid+=oracle.valid;stats.oracle.optimal+=oracle.optimal;
          for(const bad of [-1,999,0.25,"0",null,{},[]]){const z=scoreTask(t,bad);assert(!z.valid&&!z.optimal,"malformed answer accepted");receipt.negativeControls++;}
          const baseline=q.type==="rank"?0:q.type==="premise"?q.invariantMask:1<<q.spec.target;
          const z=scoreTask(t,baseline), bs=stats.baselines[q.type]||{n:0,valid:0,optimal:0};
          bs.n++;bs.valid+=z.valid;bs.optimal+=z.optimal;stats.baselines[q.type]=bs;
          // Freeze exact answer sets separately; public diagnostic only, not sealed.
          data.push({input:q,optimalAnswers:t.answers});
        }
      }
    }
    corpus[split]=data;receipt.splits[split]=stats;
  }
  return {corpus,receipt};
}
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module){
  const fs=require("node:fs"),path=require("node:path"),out=process.argv[2]||".";
  const {corpus,receipt}=build();fs.mkdirSync(out,{recursive:true});
  for(const [split,rows] of Object.entries(corpus)){
    fs.writeFileSync(path.join(out,split+".jsonl"),rows.map(x=>key(x.input)).join("\n")+"\n");
    fs.writeFileSync(path.join(out,split+".answers.jsonl"),rows.map(x=>key({id:x.input.id,optimalAnswers:x.optimalAnswers})).join("\n")+"\n");
  }
  fs.writeFileSync(path.join(out,"receipt.json"),JSON.stringify(receipt,null,2)+"\n");
}

if(typeof module!=="undefined")module.exports={spec,compile,scoreTask,build,splitFamilies};
