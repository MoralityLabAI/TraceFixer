"use strict";
// Supervised witness-branch proposal ordering only; exact finite checker is authoritative.
const ok=(v,m)=>{if(!v)throw Error(m);};
const budgets=[1000,10000,100000];
function probeRows(model,w,depth,rows,mode){
  const xs=[],ys=[];
  for(const row of rows)for(let i=0;i<row.xs.length;i++){
    const x=row.xs[i];
    xs.push(Array.from(mode==="raw"?x:model.forward(w,x,depth).hs[depth]));
    ys.push(row.probe[i]);
  }
  return {xs,ys};
}
function probeFit(data){
  const {xs,ys}=data,d=xs[0].length,n=ys.length;
  const means=Array.from({length:d},(_,j)=>xs.reduce((s,x)=>s+x[j],0)/n);
  const scales=means.map((m,j)=>Math.max(1e-4,Math.sqrt(xs.reduce((s,x)=>s+(x[j]-m)**2,0)/n)));
  const transform=x=>x.map((v,j)=>(v-means[j])/scales[j]);
  const zs=xs.map(transform),w=Array(d+1).fill(0);
  const sigmoid=x=>1/(1+Math.exp(-Math.max(-40,Math.min(40,x))));
  const score=z=>w[d]+z.reduce((s,v,j)=>s+v*w[j],0);
  for(let e=0;e<250;e++){
    const g=Array(d+1).fill(0);
    for(let i=0;i<n;i++){
      const err=sigmoid(score(zs[i]))-ys[i];g[d]+=err;
      for(let j=0;j<d;j++)g[j]+=err*zs[i][j];
    }
    for(let j=0;j<=d;j++)w[j]-=.08*(g[j]/n+(j===d?0:.01*w[j]));
  }
  return x=>Number(score(transform(x))>=0);
}
function probeScore(data,predict){
  const z={n:data.ys.length,pos:0,neg:0,tp:0,tn:0};
  for(let i=0;i<z.n;i++){
    const y=data.ys[i],p=predict(data.xs[i]);
    if(y){z.pos++;z.tp+=p;}else{z.neg++;z.tn+=1-p;}
  }
  z.accuracy=(z.tp+z.tn)/z.n;
  z.balanced=z.pos&&z.neg?((z.tp/z.pos)+(z.tn/z.neg))/2:null;
  return z;
}
function run(search,model){
  const ds=search.dataset(),sym=search.symbolic(ds);
  const teacher=Object.fromEntries(Object.entries(ds).map(([s,gs])=>[s,search.teacherRows(gs,sym.splits[s])]));
  // Only train teacher labels passed to optimizer. Other teacher paths used for probe evaluation after training.
  const rows=teacher.train.map(({xs,valid,optimal})=>({xs,valid,optimal}));
  ok(rows.length===48,"frozen train count");
  const out={study:"VEIL-TRACE-06",scope:"offline teacher imitation and exact search; no model-generated proof trusted",parameters:553,
    teacherRows:Object.fromEntries(Object.entries(teacher).map(([s,rs])=>[s,{rows:rs.length,candidates:rs.reduce((a,r)=>a+r.xs.length,0)}])),
    budgets,runs:[],probes:[]};
  function summary(rows){
    const n=rows.length,tot={n,verified:0,pairChecks:0,candidates:0,featureEvaluations:0,recurrentUpdates:0,orderCalls:0,heuristicChecks:0,directTransitionChecks:0,budgetSuccess:budgets.map(()=>0)};
    for(const r of rows){
      ok(r.direct.valid,"direct validation");
      tot.verified++;for(const k of ["pairChecks","candidates","featureEvaluations","recurrentUpdates","orderCalls","heuristicChecks"])tot[k]+=r.stats[k];
      tot.directTransitionChecks+=r.direct.checks;
      budgets.forEach((b,i)=>tot.budgetSuccess[i]+=Number(r.stats.pairChecks<=b));
    }
    return tot;
  }
  out.baselines={};
  for(const [split,rs] of Object.entries(sym.splits))out.baselines[split]=Object.fromEntries(["ordered","natural","hits"].map(k=>[k,summary(rs.map(r=>r[k]))]));
  function probe(name,w,depth,mode){
    const pp=Object.fromEntries(Object.entries(teacher).map(([s,rs])=>[s,probeRows(model,w,depth,rs,mode)]));
    const clf=probeFit(pp.train);
    return {name,depth,metrics:Object.fromEntries(Object.entries(pp).map(([s,data])=>[s,probeScore(data,clf)]))};
  }
  out.probes.push(probe("raw",null,0,"raw"));
  for(const seed of [17,43,101])for(const depth of [1,4]){
    const frozen=model.init(seed),w=frozen.slice(),fit=model.train(w,rows,depth,12,seed);
    out.probes.push({...probe("frozen",frozen,depth,"hidden"),seed});
    out.probes.push({...probe("trained",w,depth,"hidden"),seed});
    const arms={};
    for(const [name,zero,d,weights] of [["learned",false,depth,w],["zero_witness",true,depth,w],["frozen",false,depth,frozen]]){
      const perSplit={},instances={};
      for(const [split,gs] of Object.entries(ds)){
        const rr=gs.map((g,i)=>{
          const a=search.branching(g,"learned",model,weights,d,zero);
          ok(a.size===sym.splits[split][i].minimum,"minimum disagreement");
          a.direct=search.verify(g.s,a.answer);ok(a.direct.valid,"direct proof failed");
          return {id:g.s.id,...a};
        });
        instances[split]=rr;perSplit[split]=summary(rr);
      }
      arms[name]={summary:perSplit,instances};
    }
    out.runs.push({seed,depth,...fit,arms});
  }
  return out;
}
function compact(rr){
  return {...rr,runs:rr.runs.map(x=>({...x,arms:Object.fromEntries(Object.entries(x.arms).map(([k,v])=>[k,{summary:v.summary,instances:Object.fromEntries(Object.entries(v.instances).map(([s,rs])=>[s,rs.map(t=>[t.id,t.answer,t.size,t.stats.pairChecks,t.stats.candidates,t.stats.featureEvaluations,t.stats.recurrentUpdates,t.direct.checks])]))}]))}))};
}
if(typeof module!=="undefined")module.exports={run,compact};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(compact(run(require("./search.js"),require("../veil_trace_04/pilot.js")))));
