"use strict";
// Synthetic finite relational-counter mathematics. No external state or actions.
const ok=(v,m)=>{if(!v)throw Error(m);};
const bit=i=>1<<i, has=(m,i)=>Boolean(m&bit(i)), pop=m=>{let n=0;while(m){m&=m-1;n++;}return n;};
const ids=n=>Array.from({length:n},(_,i)=>i);
const families={train:["chainCopy","cyclicRotate","starSwap","maxPropagation"],dev:["minPropagation","reverseCopy"],test:["pairSort","neighborMix"]};
const configs=[[4,3,10],[5,2,14],[5,3,16],[6,3,18]];
function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296;};}
function shuffle(xs,rand){for(let i=xs.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[xs[i],xs[j]]=[xs[j],xs[i]];}return xs;}
function spec(f,m,q,n){
  const clauses=[],distractors=[];
  for(let i=0;i<m;i++)for(let j=i+1;j<m;j++)clauses.push({op:"eq",i,j});
  for(let i=0;i<m;i++)for(let j=0;j<m;j++)if(i!==j)distractors.push({op:"le",i,j});
  const rand=rng(314159+f.split("").reduce((a,c)=>Math.imul(a,31)+c.charCodeAt(0),0)+n*97);
  shuffle(distractors,rand);clauses.push(...distractors.slice(0,n-clauses.length));ok(clauses.length===n,"clause count");
  shuffle(clauses,rand);
  const target=clauses.findIndex(c=>c.op==="eq"&&c.i===0&&c.j===1);
  const actions=[];
  const add=(op,i,j)=>actions.push({op,i,j});
  switch(f){
    case "chainCopy":for(let i=0;i<m-1;i++)add("copy",i,i+1);break;
    case "cyclicRotate":add("rotate");break;
    case "starSwap":for(let j=1;j<m;j++)add("swap",0,j);break;
    case "maxPropagation":for(let i=0;i<m-1;i++)add("max",i,i+1);break;
    case "minPropagation":for(let i=0;i<m-1;i++)add("min",i,i+1);break;
    case "reverseCopy":for(let i=0;i<m;i++)add("copy",i,(i+m-1)%m);break;
    case "pairSort":for(let i=0;i<m-1;i++)add("sort",i,i+1);break;
    case "neighborMix":for(let i=0;i<m;i++)add("average",i,(i+1)%m);break;
    default:throw Error("family");
  }
  add("tick");add("stutter");
  return {id:f+"-"+m+"-"+q+"-"+n,f,m,q,n,target,clauses,actions,initial:ids(m).map(()=>0)};
}
function test(c,x){return c.op==="eq"?x[c.i]===x[c.j]:x[c.i]<=x[c.j];}
function next(a,x,q){
  const y=x.slice(),{op,i,j}=a;
  switch(op){
    case "copy":y[i]=x[j];break;
    case "swap":y[i]=x[j];y[j]=x[i];break;
    case "max":y[i]=Math.max(x[i],x[j]);break;
    case "min":y[i]=Math.min(x[i],x[j]);break;
    case "sort":y[i]=Math.min(x[i],x[j]);y[j]=Math.max(x[i],x[j]);break;
    case "average":y[i]=Math.floor((x[i]+x[j])/2);break;
    case "rotate":return x.slice(1).concat(x[0]);
    case "tick":return x.map(v=>(v+1)%q);
    case "stutter":break;
    default:throw Error("action");
  }
  return y;
}
function* states(m,q){if(m===0){yield [];return;}for(let v=0;v<q;v++)for(const r of states(m-1,q))yield [v,...r];}
function graph(s){
  ok(Number.isInteger(s.n)&&s.n>=1&&s.n<=26,"clause count bound");
  const xs=[...states(s.m,s.q)],mask=x=>s.clauses.reduce((a,c,i)=>a|(test(c,x)?bit(i):0),0);
  const masks=xs.map(mask),index=x=>x.reduce((a,v)=>a*s.q+v,0),pairs=[],seen=new Set();
  let transitions=0,unchanged=0;
  xs.forEach((x,i)=>s.actions.forEach(a=>{
    const y=next(a,x,s.q),j=index(y),pre=masks[i],post=masks[j];
    ok(j>=0&&j<xs.length&&JSON.stringify(xs[j])===JSON.stringify(y),"domain");
    transitions++;
    if((pre&~post)===0){unchanged++;return;}
    const k=pre+post*2**s.n;
    if(!seen.has(k)){seen.add(k);pairs.push({pre,post,before:x,after:y,action:a});}
  }));
  const weak=bit(s.target),bad=pairs.filter(e=>(e.pre&weak)===weak&&(e.post&weak)!==weak);
  ok(bad.length>=2,"insufficient distinct truth-pair witnesses: "+s.id);
  const witnesses=[bad[0],bad[Math.floor(bad.length/2)],bad[bad.length-1]].filter((e,i,a)=>a.indexOf(e)===i);
  const init=masks[index(s.initial)];
  ok(init===(1<<s.n)-1,"unexpected initiality");
  const eq=s.clauses.reduce((m,c,i)=>m|(c.op==="eq"?bit(i):0),0);
  ok(!pairs.some(e=>(e.pre&eq)===eq&&(e.post&eq)!==eq),"known diagonal invariant fails");
  return {s,pairs,witnesses,init,stats:{states:xs.length,clauseEvaluations:xs.length*s.n,transitions,nonviolatingTransitions:unchanged,distinctPairs:pairs.length,weakViolatingPairs:bad.length,witnesses:witnesses.length}};
}
const bad=(m,e)=>(m&e.pre)===m&&(m&e.post)!==m;
function engine(g){
  const cache=g.witnesses.slice(),stats={candidates:0,pairChecks:0,cachedChecks:0,newChecks:0,discovered:0,orderCalls:0,orderChoices:0,featureEvaluations:0,recurrentUpdates:0,heuristicChecks:0,duplicatePrunes:0};
  function counter(m){
    stats.candidates++;
    ok((m&g.init)===m,"initiality");
    for(const e of cache){stats.cachedChecks++;stats.pairChecks++;if(bad(m,e))return e;}
    for(const e of g.pairs){stats.newChecks++;stats.pairChecks++;if(bad(m,e)){cache.push(e);stats.discovered++;return e;}}
    return null;
  }
  return {cache,stats,counter};
}
function* combinations(xs,k,start=0,m=0){
  if(k===0){yield m;return;}
  for(let i=start;i<=xs.length-k;i++)yield* combinations(xs,k-1,i+1,m|bit(xs[i]));
}
function enumeration(g){
  const en=engine(g),t=bit(g.s.target),xs=ids(g.s.n).filter(i=>i!==g.s.target);
  for(let k=1;k<=g.s.n;k++)for(const u of combinations(xs,k-1)){
    const m=u|t;if(!en.counter(m))return {answer:m,size:k,stats:en.stats};
  }
  throw Error("no enumeration solution");
}
function features(g,m,e,i,zeroWitness=false){
  const s=g.s,c=s.clauses[i],t=s.clauses[s.target],x=new Float64Array(32),scale=s.q-1;
  const selected=s.clauses.filter((_,j)=>has(m,j)),same=(a,b)=>a===b;
  const degree=j=>selected.reduce((n,a)=>n+Number(a.i===j||a.j===j),0);
  x[0]=Number(c.op==="eq");x[1]=Number(c.op==="le");x[2]=pop(m)/s.n;x[3]=s.m/6;x[4]=s.q/3;x[5]=s.n/18;
  x[6]=Number(c.i===t.i||c.i===t.j);x[7]=Number(c.j===t.i||c.j===t.j);
  x[8]=Math.abs(c.i-c.j)/(s.m-1);x[9]=degree(c.i)/s.n;x[10]=degree(c.j)/s.n;
  x[11]=selected.filter(a=>a.op==="eq").length/Math.max(1,selected.length);
  x[12]=s.actions.filter(a=>a.i===c.i||a.j===c.i).length/s.actions.length;
  x[13]=s.actions.filter(a=>a.i===c.j||a.j===c.j).length/s.actions.length;
  x[14]=s.actions.filter(a=>(a.i===c.i&&a.j===c.j)||(a.i===c.j&&a.j===c.i)).length/s.actions.length;
  x[15]=s.actions.length/8;x[16]=Number(c.i===0||c.j===0);x[17]=Number(c.i===s.m-1||c.j===s.m-1);
  x[18]=Number(selected.some(a=>a.i===c.i&&a.j===c.j||a.i===c.j&&a.j===c.i));
  x[19]=Number(selected.some(a=>(a.i===c.i||a.j===c.i)&&(a.i===c.j||a.j===c.j)));
  if(!zeroWitness){
    const u=e.before,v=e.after;
    x[20]=u[c.i]/scale;x[21]=u[c.j]/scale;x[22]=v[c.i]/scale;x[23]=v[c.j]/scale;
    x[24]=(u[c.i]-u[c.j])/scale;x[25]=(v[c.i]-v[c.j])/scale;
    x[26]=Number(has(e.post,i));x[27]=Number(e.action.i===c.i||e.action.j===c.i);
    x[28]=Number(e.action.i===c.j||e.action.j===c.j);x[29]=pop(e.pre)/s.n;
    x[30]=pop(e.pre&~e.post)/s.n;x[31]=Number(u[c.i]!==v[c.i]||u[c.j]!==v[c.j]);
  }
  return x;
}
function branching(g,policy,model=null,w=null,depth=0,zero=false){
  const en=engine(g),start=bit(g.s.target);
  for(let bound=1;bound<=g.s.n;bound++){
    const visited=new Set();
    function walk(m){
      if(visited.has(m)){en.stats.duplicatePrunes++;return null;}
      visited.add(m);
      const e=en.counter(m);if(!e)return m;
      if(pop(m)===bound)return null;
      const opts=ids(g.s.n).filter(i=>has(g.init&~e.pre&~m,i));
      en.stats.orderCalls++;en.stats.orderChoices+=opts.length;
      if(policy==="hits"){
        const scores=new Map(opts.map(i=>{
          let v=0;
          for(const ce of en.cache){en.stats.heuristicChecks++;if(bad(m,ce)&&!has(ce.pre,i))v++;}
          return [i,v];
        }));
        opts.sort((a,b)=>scores.get(b)-scores.get(a)||a-b);
      }else if(policy==="learned"){
        const scores=new Map(opts.map(i=>{
          en.stats.featureEvaluations++;en.stats.recurrentUpdates+=depth;
          return [i,model.forward(w,features(g,m,e,i,zero),depth).score];
        }));
        opts.sort((a,b)=>scores.get(b)-scores.get(a)||a-b);
      }
      for(const i of opts){const a=walk(m|bit(i));if(a!==null)return a;}
      return null;
    }
    const answer=walk(start);if(answer!==null)return {answer,size:pop(answer),stats:en.stats};
  }
  throw Error("no branching solution");
}
// Direct full-domain verification uses actual clauses and transitions, not masks.
function verify(s,m){
  ok(Number.isInteger(s.n)&&s.n>=1&&s.n<=30,"clause count bound");
  if(!Number.isSafeInteger(m)||m<0||m>=(1<<s.n)||!has(m,s.target))return {valid:false,checks:0};
  const cs=s.clauses.filter((_,i)=>has(m,i)),holds=x=>cs.every(c=>test(c,x));
  if(!holds(s.initial))return {valid:false,checks:0};
  let checks=0;
  for(const x of states(s.m,s.q))if(holds(x))for(const a of s.actions){
    checks++;if(!holds(next(a,x,s.q)))return {valid:false,checks};
  }
  return {valid:true,checks};
}
function dataset(){
  const out={};for(const [split,fs] of Object.entries(families))out[split]=fs.flatMap(f=>configs.map(([m,q,n])=>graph(spec(f,m,q,n))));
  return out;
}
function symbolic(data){
  const out={study:"VEIL-TRACE-06",scope:"synthetic finite counter relations",splits:{}};
  for(const [split,gs] of Object.entries(data)){
    out.splits[split]=gs.map(g=>{
      const ordered=enumeration(g),natural=branching(g,"natural"),hits=branching(g,"hits");
      ok(ordered.size===natural.size&&ordered.size===hits.size,"minimum disagreement");
      for(const a of [ordered,natural,hits]){a.direct=verify(g.s,a.answer);ok(a.direct.valid,"direct verification failure");}
      return {id:g.s.id,graph:g.stats,minimum:ordered.size,ordered,natural,hits};
    });
  }
  return out;
}
function teacherRows(gs,oracles){
  const rows=[];
  for(let k=0;k<gs.length;k++){
    const g=gs[k],cert=oracles[k].ordered.answer;let m=bit(g.s.target),steps=0;
    while(true){
      const e=g.witnesses.find(e=>bad(m,e))||g.pairs.find(e=>bad(m,e));
      if(!e)break;
      const as=ids(g.s.n).filter(i=>has(g.init&~e.pre&~m,i)),labels=as.map(i=>Number(has(cert,i)));
      ok(labels.some(Boolean),"teacher must extend through witness");
      const distinct=g.witnesses.find(w=>w.pre!==e.pre)||g.witnesses.find(w=>w!==e);
      ok(distinct,"probe witness");
      const row={id:g.s.id+"-"+steps++,xs:as.map(i=>features(g,m,e,i)),valid:labels,optimal:labels,
        probe:as.map(i=>Number(!has(distinct.pre,i)))};
      rows.push(row);m|=bit(as[labels.indexOf(1)]);
      ok((m&cert)===m,"teacher path");
    }
    ok(pop(m)===pop(cert),"teacher ended at smaller certificate");
  }
  return rows;
}
if(typeof module!=="undefined")module.exports={dataset,symbolic,branching,verify,teacherRows,features};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(symbolic(dataset()),null,2));
