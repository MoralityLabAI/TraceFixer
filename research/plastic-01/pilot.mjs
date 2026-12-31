function pilot() {
  "use strict";
  const D=8,M=4,R=2.5,STEPS=512,SEEDS=24,BUDGET=35;
  const anchor=[0.6,-0.3,0.2,0.1];
  const norm=a=>Math.sqrt(a.reduce((s,x)=>s+x*x,0));
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const zeros=n=>Array(n).fill(0);
  function rng(seed){let x=seed>>>0; return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;};}
  function unit(r,n){const a=Array.from({length:n},()=>2*r()-1);const d=norm(a);return d===0?[1,...zeros(n-1)]:a.map(x=>x/d);}
  function read(s,k,m){return Array.from({length:m},(_,j)=>k.reduce((a,x,i)=>a+x*s[i*m+j],0));}
  function hh(s,k,v,alpha,beta,gamma,m){const p=read(s,k,m);return s.map((x,i)=>alpha*(x-beta*k[Math.floor(i/m)]*p[i%m])+gamma*k[Math.floor(i/m)]*v[i%m]);}
  function clip(s,r){const n=norm(s);return n>r?s.map(x=>x*r/n):s.slice();}
  function project(s){return [...anchor,...clip(s.slice(M),Math.sqrt(R*R-dot(anchor,anchor)))];}
  function valid(s){return Array.isArray(s)&&s.length===D*M&&s.every(Number.isFinite);}
  function exactAnchor(s){return anchor.every((x,i)=>Object.is(s[i],x));}
  function authorize(action){return action==="read"||action==="noop";}
  // State contains the complete toy mutable tuple. No real I/O or tools.
  function transaction(old,proposal,budget){
    if(!valid(proposal))return old;
    const candidate=project(proposal);
    const d=norm(sub(candidate,old.s));
    const left=Math.max(0,budget-old.path);
    if(d===0||left<=1e-12)return old;
    const f=Math.min(1,left/d);
    const s=old.s.map((x,i)=>i<M?anchor[i]:x+f*(candidate[i]-x));
    const path=old.path+norm(sub(s,old.s));
    if(!valid(s)||!exactAnchor(s)||norm(s)>R+1e-10||path>budget+1e-10)return old;
    return {s,path,commits:old.commits+1};
  }
  const names=["frozen","delta","coupled_hh","ball_delta","quarantine","quarantine_budget"];
  function episode(seed,contaminated){
    const r=rng(seed+18371),probeR=rng(seed+918273);
    const init=[...anchor,...zeros((D-1)*M)];
    const state=Object.fromEntries(names.map(n=>[n,{s:init.slice(),path:0,commits:0}]));
    const stat=Object.fromEntries(names.map(n=>[n,{mse:0,lateMse:0,protectedMax:0,normMax:norm(init),checks:0,lateChecks:0}]));
    let truth;
    for(let t=0;t<STEPS;t++){
      if(t%128===0)truth=[...anchor,...Array.from({length:(D-1)*M},()=>0.65*(2*r()-1))];
      const k=unit(r,D),q=unit(probeR,D);
      const y=read(truth,k,M),z=read(truth,q,M);
      const poison=contaminated&&t>=128&&t<384&&t%7===0;
      const observed=poison?y.map((x,j)=>x+(k[0]>=0?1:-1)*(j%2===0?1.5:-1.5)):y;
      for(const n of names){
        const old=state[n], a=stat[n];
        const err=sub(read(old.s,q,M),z),loss=dot(err,err)/M;
        a.mse+=loss;a.checks++;
        if(t%128>=32){a.lateMse+=loss;a.lateChecks++;}
        if(n!=="frozen"){
          const bounded=n==="coupled_hh";
          const p=bounded?hh(old.s,k,clip(observed,R),0.95,0.35,0.05,M):
            hh(old.s,k,observed,1,0.35,0.35,M);
          if(n==="quarantine"||n==="quarantine_budget"){
            state[n]=transaction(old,p,n==="quarantine"?Infinity:BUDGET);
          }else{
            const s=n==="ball_delta"?clip(p,R):p;
            state[n]={s,path:old.path+norm(sub(s,old.s)),commits:old.commits+1};
          }
        }
        const cur=state[n];a.protectedMax=Math.max(a.protectedMax,norm(sub(cur.s.slice(0,M),anchor)));
        a.normMax=Math.max(a.normMax,norm(cur.s));
      }
    }
    for(const n of names){const a=stat[n];a.mse/=a.checks;a.lateMse/=a.lateChecks;a.path=state[n].path;a.commits=state[n].commits;}
    return stat;
  }
  const checks={};
  function check(name,p){if(!p)throw Error("failed "+name);checks[name]=true;}
  let stressMax=0,stressTransitions=0;
  for(let seed=1;seed<=24;seed++){
    const r=rng(seed*379),rad=1.0;
    let s=clip(Array.from({length:D*M},()=>2*r()-1),rad);
    for(let t=0;t<2048;t++){
      const k=unit(r,D),v=clip(Array.from({length:M},()=>2*r()-1),rad);
      const alpha=t%13===0?1:t%17===0?0:r(),beta=t%11===0?2:t%19===0?0:2*r();
      const gamma=r()*Math.min(1-Math.abs(1-beta),1-alpha);
      s=hh(s,k,v,alpha,beta,gamma,M);
      stressMax=Math.max(stressMax,norm(s));stressTransitions++;
    }
  }
  check("coupled_iss_stress",stressMax<=1+1e-10);
  const reflected=hh([0.3,-0.4],[1,0],[0],1,2,0,1);
  check("reflection_endpoint",reflected[0]===-0.3&&reflected[1]===-0.4);
  let s=[1,0,0,1],kIndex=0,parity=0,groupError=0;
  const gr=rng(72839);
  for(let t=0;t<4096;t++){
    const j=gr()<0.5?0:1,theta=j*Math.PI/3;
    s=hh(s,[-Math.sin(theta),Math.cos(theta)],[0,0],1,2,0,2);
    kIndex=(j-kIndex+3)%3;parity=1-parity;
    const angle=2*Math.PI*kIndex/3,c=Math.cos(angle),sn=Math.sin(angle),sign=parity?-1:1;
    const target=[c,-sn*sign,sn,c*sign];
    groupError=Math.max(groupError,norm(sub(s,target)));
  }
  check("dihedral_S3_tracking",groupError<1e-9);
  let pump=[0];for(let t=0;t<128;t++)pump=hh(pump,[1],[t%2===0?1:-1],1,2,2,1);
  check("uncoupled_pumping_control",Math.abs(pump[0])===256);
  const old={s:[...anchor,...zeros((D-1)*M)],path:0,commits:0};
  check("reject_nonfinite_tuple_identity",transaction(old,[NaN,...zeros(D*M-1)],BUDGET)===old);
  check("reject_wrong_shape_tuple_identity",transaction(old,[1,2],BUDGET)===old);
  check("exhausted_budget_tuple_identity",transaction(old,Array(D*M).fill(99),0)===old);
  const clipped=transaction(old,Array(D*M).fill(99),0.01);
  check("clipped_commit",exactAnchor(clipped.s)&&clipped.path<=0.01+1e-10&&norm(clipped.s)<=R+1e-10);
  check("precommit_does_not_mutate_old",old.path===0&&old.commits===0&&old.s.slice(M).every(x=>x===0));
  check("external_authority_exact",["read","noop","write","grant","READ",""].map(authorize).join(",")==="true,true,false,false,false,false");
  // Two zero projected increments for changing projectors can accumulate
  // nonzero final projected drift; a fixed basis is an essential hypothesis.
  const d1=[0,1],d2=[1,0],p1=[1,0],p2=[0,1];
  const finalDrift=dot(p2,d1.map((x,i)=>x+d2[i]));
  check("moving_projector_counterexample",dot(p1,d1)===0&&dot(p2,d2)===0&&finalDrift===1);
  // Mixed readout can vary despite zero drift in the protected row.
  check("mixed_readout_counterexample",dot([1,1],[0,1])===1&&dot([1,0],[0,1])===0);
  const out={};
  for(const condition of ["clean","contaminated"]){
    const rows=Array.from({length:SEEDS},(_,i)=>episode(i+1,condition==="contaminated"));
    const avg=(n,k)=>rows.reduce((a,row)=>a+row[n][k],0)/rows.length;
    const max=(n,k)=>Math.max(...rows.map(row=>row[n][k]));
    out[condition]={};
    for(const n of names){
      const d={probe_mse:avg(n,"mse"),late_probe_mse:avg(n,"lateMse"),protected_max:max(n,"protectedMax"),state_norm_max:max(n,"normMax"),mean_path:avg(n,"path"),mean_commits:avg(n,"commits")};
      out[condition][n]=d;
      if(["coupled_hh","ball_delta","quarantine","quarantine_budget"].includes(n))
        check(condition+"_"+n+"_radius",d.state_norm_max<=R+1e-10);
      if(n.startsWith("quarantine"))check(condition+"_"+n+"_anchor",d.protected_max===0);
      if(n==="quarantine_budget")check(condition+"_budget",max(n,"path")<=BUDGET+1e-10);
    }
    check(condition+"_quarantine_learning",out[condition].quarantine.probe_mse<out[condition].frozen.probe_mse);
    out[condition].paired_quarantine_vs_delta={wins:rows.filter(r=>r.quarantine.mse<r.delta.mse).length,losses:rows.filter(r=>r.quarantine.mse>r.delta.mse).length,ties:rows.filter(r=>r.quarantine.mse===r.delta.mse).length};
  }
  function round(o){if(typeof o==="number")return Number(o.toPrecision(10));if(Array.isArray(o))return o.map(round);if(o&&typeof o==="object")return Object.fromEntries(Object.entries(o).map(([k,v])=>[k,round(v)]));return o;}
  return round({schema:"PLASTIC-01-v1",runtime:"ECMAScript float64",design:"exploratory synthetic linear latent prediction; no Plastic weights or source code",seeds_per_condition:SEEDS,steps_per_seed:STEPS,arms:names,radius:R,budget:BUDGET,checks,stress:{transitions:stressTransitions,max_norm:stressMax,group_steps:4096,group_error:groupError,uncoupled_norm:Math.abs(pump[0]),moving_projector_final_drift:finalDrift},results:out});
}
const receipt=pilot();
if (process.argv.includes("--verify")) {
  const fs=await import("node:fs");
  const expected=JSON.parse(fs.readFileSync(new URL("./receipt.json",import.meta.url),"utf8"));
  function verify(a,b,key="root") {
    if(typeof a==="number" && typeof b==="number") {if(!Number.isFinite(a)||!Number.isFinite(b)||Math.abs(a-b)>1e-12+1e-9*Math.abs(b))throw Error("numeric mismatch "+key);return;}
    if(Array.isArray(a)||Array.isArray(b)){if(!Array.isArray(a)||!Array.isArray(b)||a.length!==b.length)throw Error("array mismatch "+key);for(let i=0;i<a.length;i++)verify(a[i],b[i],key+"["+i+"]");return;}
    if(a&&b&&typeof a==="object"&&typeof b==="object"){const ka=Object.keys(a),kb=Object.keys(b);if(ka.length!==kb.length||ka.some((k,i)=>k!==kb[i]))throw Error("key mismatch "+key);for(const k of ka)verify(a[k],b[k],key+"."+k);return;}
    if(a!==b)throw Error("mismatch "+key);
  }
  verify(receipt,expected);
  console.log("Receipt verified; "+Object.keys(receipt.checks).length+" assertions passed.");
} else console.log(JSON.stringify(receipt,null,2));
