"use strict";
// Exploratory structural certificate, derived after preregistered runs.
// This exploits a mathematical property of these synthetic relational families.
const ok=(v,m)=>{if(!v)throw Error(m);};
const bit=i=>1<<i,has=(m,i)=>Boolean(m&bit(i));
const pop=m=>{let n=0;while(m){m&=m-1;n++;}return n;};
function apply(a,x,q){
  const y=x.slice(),i=a.i,j=a.j;
  switch(a.op){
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
function witness(s,m){
  const par=Array.from({length:s.m},(_,i)=>i);
  const root=i=>{while(par[i]!==i)i=par[i];return i;};
  const cs=s.clauses.filter((_,i)=>has(m,i));
  for(const c of cs)par[root(c.i)]=root(c.j);
  const j=par.findIndex((_,i)=>root(i)!==root(0));
  ok(j>=2,"disconnected target component");
  const low=["minPropagation","pairSort","neighborMix"].includes(s.f);
  let x=par.map((_,i)=>root(i)===root(0)?Number(low):Number(!low));
  const holds=v=>cs.every(c=>c.op==="eq"?v[c.i]===v[c.j]:v[c.i]<=v[c.j]);
  ok(holds(x),"component assignment violates candidate");
  const path=[];
  const add=(op,i,j)=>{
    const a=s.actions.find(a=>a.op===op&&(i===undefined||a.i===i&&a.j===j));
    ok(a,"missing path action");path.push(a);
  };
  switch(s.f){
    case "chainCopy":for(let i=j-1;i>=1;i--)add("copy",i,i+1);break;
    case "cyclicRotate":for(let i=0;i<s.m;i++)add("rotate");break;
    case "starSwap":add("swap",0,j);break;
    case "maxPropagation":for(let i=j-1;i>=1;i--)add("max",i,i+1);break;
    case "minPropagation":for(let i=j-1;i>=1;i--)add("min",i,i+1);break;
    case "reverseCopy":for(let k=j;k<s.m;k++)add("copy",(k+1)%s.m,k);break;
    case "pairSort":for(let i=j-1;i>=1;i--)add("sort",i,i+1);break;
    case "neighborMix":for(let i=j-1;i>=1;i--)add("average",i,i+1);break;
    default:throw Error("family");
  }
  for(let k=0;k<path.length;k++){
    const y=apply(path[k],x,s.q);if(!holds(y))return k+1;x=y;
  }
  throw Error("no violating transition");
}
function run(search){
  const ds=search.dataset(),out={study:"VEIL-TRACE-06",scope:"post hoc structural shortcut",splits:{}};
  for(const [split,gs] of Object.entries(ds)){
    out.splits[split]=gs.map(g=>{
      const s=g.s;let m=0,clauseVisits=0;
      for(let i=0;i<s.clauses.length;i++){const c=s.clauses[i];clauseVisits++;if(c.op==="eq"&&c.j===c.i+1)m|=bit(i);}
      ok(pop(m)===s.m-1&&has(m,s.target),"adjacent certificate");
      const direct=search.verify(s,m);ok(direct.valid,"certificate invalid");
      let lowerMasks=0,steps=0,maxSteps=0;
      for(let u=0;u<(1<<s.n);u++){
        if(!has(u,s.target)||pop(u)>=s.m-1)continue;
        const n=witness(s,u);lowerMasks++;steps+=n;maxSteps=Math.max(maxSteps,n);
      }
      return {id:s.id,answer:m,size:pop(m),clauseVisits,direct,lowerMasks,steps,maxSteps};
    });
  }
  return out;
}
if(typeof module!=="undefined")module.exports={run};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(run(require("./search.js")),null,2));
