"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),E=require("./engine.js");
const range=(a,b)=>Array.from({length:b-a+1},(_,i)=>a+i),v=(name,a,b)=>({name,values:range(a,b)});
const eq=(a,b)=>["eq",a,b],le=(a,b)=>["le",a,b],gt=(a,b)=>["gt",a,b],lt=(a,b)=>["lt",a,b],and=(...a)=>["and",...a],add=(...a)=>a.length===1?a[0]:["+",...a];
const act=(guard,updates,stutter=false)=>({guard,updates,stutter});
const hash=s=>{let h=2166136261;for(const c of s)h=Math.imul(h^c.charCodeAt(0),16777619);return h>>>0;};
function rng(seed){let x=seed>>>0;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;};}
function shuffled(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
function base(f,k,width){
  let variables,initial,target,support,actions,progress,alternatives=[];
  if(f==="modular_transfer"){
    variables=[v("x",0,k-1),v("y",0,k-1)];initial=[0,0];
    target=["implies",eq("x",0),eq("y",0)];support=[eq(["mod",add("x","y"),k],0)];
    alternatives=range(1,k-1).map(i=>["implies",eq("x",i),eq("y",(k-i)%k)]);
    alternatives.push(le(["mod",add("x","y"),k],0));
    actions=[act(true,{x:["mod",add("x",1),k],y:["mod",["-","y",1],k]})];
  }else if(f==="ordered_pipeline"){
    const names=range(0,width-1).map(i=>"x"+i);variables=names.map(n=>v(n,0,k));initial=names.map(()=>0);
    target=le(names.at(-1),names[0]);support=names.slice(1,-1).map((n,i)=>le(n,names[i]));
    for(let i=0;i<names.length;i++)for(let j=i+1;j<names.length;j++)alternatives.push(le(names[j],names[i]),le(names[j],add(names[i],1)));
    actions=names.map((n,i)=>act(i===0?lt(n,k):lt(n,names[i-1]),{[n]:add(n,1)}));
  }else if(f==="nonlinear_energy"){
    variables=[v("x",0,k+1),v("y",0,k*k)];initial=[0,k*k];target=le("x",k);
    support=[le(add(["*","x","x"],"y"),k*k)];
    const energy=add(["*","x","x"],"y");alternatives=[eq(energy,k*k),["ge",energy,k*k],eq(["mod",energy,2],(k*k)%2),eq(["mod",energy,3],(k*k)%3)];
    actions=[act(and(lt("x",k+1),["ge","y",add(["*",2,"x"],1)]),{x:add("x",1),y:["-","y",add(["*",2,"x"],1)]})];
  }else if(f==="phase_cycle"){
    variables=[v("phase",0,1),v("x",0,k),v("y",0,k)];initial=[0,0,0];
    target=["implies",eq("phase",1),eq("x",k)];support=[["implies",eq("phase",0),eq("x","y")]];
    alternatives=[["implies",eq("phase",0),le("x","y")],["implies",eq("phase",0),le("y","x")],["implies",eq("phase",1),le("y","x")]];
    actions=[act(and(eq("phase",0),lt("x",k),lt("y",k)),{x:add("x",1),y:add("y",1)}),act(and(eq("phase",0),eq("y",k)),{phase:1}),act(and(eq("phase",1),gt("y",0)),{y:["-","y",1]}),act(and(eq("phase",1),eq("y",0)),{phase:0,x:0,y:0})];
  }else if(f==="lexicographic_meter"){
    const max=k*(k+1)+k;variables=[v("i",0,k),v("j",0,k),v("r",0,max)];initial=[k,k,max];target=["ge","r",0];
    support=[eq("r",add(["*",k+1,"i"],"j"))];
    const encoded=add(["*",k+1,"i"],"j");alternatives=[le("r",encoded),["ge","r",encoded],eq(["mod","r",k+1],["mod","j",k+1])];
    actions=[act(and(gt("j",0),gt("r",0)),{j:["-","j",1],r:["-","r",1]}),act(and(eq("j",0),gt("i",0),gt("r",0)),{i:["-","i",1],j:k,r:["-","r",1]})];
    progress={rank:width===1?["r"]:["i","j"],terminal:and(eq("i",0),eq("j",0))};
  }else if(f==="guarded_escrow"){
    const rs=range(0,width-1).map(i=>"r"+i),chain=["held",...rs];
    variables=[v("available",0,k+1),v("held",-1,k+1),...rs.map((n,i)=>v(n,i===rs.length-1?0:-1,k+1))];
    initial=[k,0,...rs.map(()=>0)];target=le("available",k);
    support=[eq(add("available","held"),k),...rs.map((n,i)=>le(n,chain[i]))];
    alternatives=[le(add("available","held"),k),["ge",add("available","held"),k],...rs.map((n,i)=>eq(n,chain[i]))];
    actions=[act(and(gt("available",0),...chain.map(n=>lt(n,k+1))),Object.fromEntries([["available",["-","available",1]],...chain.map(n=>[n,add(n,1)])])),act(and(gt(rs.at(-1),0),lt("available",k+1),...chain.slice(0,-1).map(n=>gt(n,-1))),Object.fromEntries([["available",add("available",1)],...chain.map(n=>[n,["-",n,1]])]))];
  }else if(f==="queue_accounting"){
    variables=[v("enqueued",0,k),v("dequeued",0,k),v("occupancy",0,k)];initial=[0,0,0];target=le("dequeued","enqueued");
    support=[eq("occupancy",["-","enqueued","dequeued"])];
    const gap=["-","enqueued","dequeued"];alternatives=[le("occupancy",gap),["ge","occupancy",gap],eq(["mod","occupancy",2],["mod",gap,2])];
    actions=[act(and(lt("enqueued",k),lt("occupancy",k)),{enqueued:add("enqueued",1),occupancy:add("occupancy",1)}),act(and(gt("occupancy",0),lt("dequeued",k)),{dequeued:add("dequeued",1),occupancy:["-","occupancy",1]})];
  }else if(f==="guarded_mutex"){
    const names=range(0,k-1).map(i=>"owner"+i),sum=add(...names);variables=[v("gate",0,1),...names.map(n=>v(n,0,1))];initial=variables.map(()=>0);target=le(sum,1);support=[eq("gate",sum)];
    alternatives=[le(sum,"gate"),le("gate",sum),...names.map(n=>["implies",eq(n,1),eq("gate",1)])];
    actions=names.flatMap(n=>[act(eq("gate",0),{[n]:1,gate:1}),act(eq(n,1),{[n]:0,gate:0})]);
  }else throw Error("unknown family");
  actions.push(act(true,{},true));
  const existing=new Set([target,...support].map(e=>JSON.stringify(e)));
  alternatives=alternatives.filter(e=>{const key=JSON.stringify(e);if(existing.has(key))return false;existing.add(key);return true;});
  return {variables,initial:[initial],target,support,alternatives,actions,progress};
}
function reachable(b){
  const q=b.initial.map(s=>s.slice()),seen=new Set(q.map(s=>JSON.stringify(s)));
  for(let i=0;i<q.length;i++)for(let ai=0;ai<b.actions.length;ai++){
    const p=E.step(b,q[i],ai);if(p===null)continue;const key=JSON.stringify(p);if(!seen.has(key)){seen.add(key);q.push(p);}
  }
  return q;
}
function noise(b,count,r){
  // Retain easy controls beside the separately authored, useful alternatives.
  const ss=E.states(b),reach=reachable(b),pool=[],known=new Set([b.target,...b.support,...b.alternatives].map(e=>JSON.stringify(e)));
  for(const a of b.variables)for(const value of a.values)for(const op of ["eq","ne","le","ge"])pool.push([op,a.name,value]);
  for(const a of b.variables)for(const c of b.variables)if(a.name!==c.name){pool.push(eq(a.name,c.name),le(a.name,c.name));for(const value of range(-1,5))pool.push(le(add(a.name,c.name),value));}
  const chosen=[];
  for(const e of shuffled(pool,r)){
    const key=JSON.stringify(e);if(known.has(key)||!b.initial.every(s=>E.expr(e,E.env(b,s))))continue;
    const taut=ss.every(s=>E.expr(e,E.env(b,s))),reachableFalse=reach.some(s=>!E.expr(e,E.env(b,s)));
    if(!taut&&!reachableFalse)continue;
    chosen.push(e);known.add(key);if(chosen.length===count)break;
  }
  E.assert(chosen.length===count,"enough distinct distractors");return chosen;
}
function rewrite(e,names){return typeof e==="string"?names[e]:Array.isArray(e)?[e[0],...e.slice(1).map(a=>rewrite(a,names))]:e;}
function task(f,split,k,width,n,witnessCount,negative){
  const id=[f,k,width,n,witnessCount,negative?"missing":"complete"].join("/"),r=rng(hash("VT07-v1/"+id)),b=base(f,k,width);
  // Negative controls omit supporting vocabulary, preserving the requested
  // target and the transition system.
  const support=negative?[]:b.support,alts=negative?[]:shuffled(b.alternatives,r).slice(0,Math.min(b.alternatives.length,n-1-support.length-2));
  const clauses=shuffled([{expr:b.target,target:true},...support.map(expr=>({expr})),...alts.map(expr=>({expr})),...noise(b,n-1-support.length-alts.length,r).map(expr=>({expr}))],r);
  const order=shuffled(b.variables.map((_,i)=>i),r),names=Object.fromEntries(order.map((i,j)=>[b.variables[i].name,"v"+j]));
  const t={id,family:f,split,kind:b.progress?"progress":"invariant",variables:order.map(i=>({name:names[b.variables[i].name],values:b.variables[i].values})),initial:b.initial.map(s=>order.map(i=>s[i])),clauses:clauses.map((c,j)=>({name:"c"+j,expr:rewrite(c.expr,names),text:E.text(rewrite(c.expr,names))})),mandatory:clauses.flatMap((c,j)=>c.target?[j]:[]),actions:shuffled(b.actions,r).map((a,i)=>({name:"a"+i,guard:rewrite(a.guard,names),updates:Object.fromEntries(Object.entries(a.updates).map(([k,e])=>[names[k],rewrite(e,names)])),stutter:a.stutter})),supplied_witnesses:[],metadata:{domain_parameter:k,structure_parameter:width,vocabulary_size:n,requested_witnesses:witnessCount,vocabulary_control:negative?"support-omitted":"complete",diagnostic_only:true}};
  if(b.progress)t.progress={rank:b.progress.rank.map(e=>rewrite(e,names)),terminal:rewrite(b.progress.terminal,names)};
  const g=E.graph(t),weak=[...g.progress,...g.closure].filter(e=>E.fails(g.mandatory,e)),seen=new Set();
  for(const e of shuffled(weak,r)){
    const key=JSON.stringify(e.pre);if(seen.has(key))continue;seen.add(key);
    if(t.supplied_witnesses.length<witnessCount)t.supplied_witnesses.push({kind:e.kind,pre:e.pre,post:e.post,action:e.action});
  }
  E.assert(t.supplied_witnesses.length===witnessCount,"requested witnesses available: "+id);
  return t;
}
const families={train:["modular_transfer","ordered_pipeline","nonlinear_energy","phase_cycle"],dev:["lexicographic_meter","guarded_escrow"],test:["queue_accounting","guarded_mutex"]};
function generateExtended(opts={}){const trainOnly=opts.trainOnly!==false;const ks=opts.ks||[2,3,4,5,6];const widths=opts.widths||[1,2,3,4];const ns=opts.ns||[9,11,13,15,17,19];const wCounts=opts.wCounts||[0,1];const negs=opts.negs||[false,true];const tasks=[];const fams=trainOnly?families.train:["modular_transfer","ordered_pipeline","nonlinear_energy","phase_cycle","lexicographic_meter","guarded_escrow","queue_accounting","guarded_mutex"];for(const f of fams){for(const k of (f==="nonlinear_energy"?[3,4,5,6]:ks)){for(const width of (f==="ordered_pipeline"?[3,4,5,6]:["guarded_escrow","lexicographic_meter"].includes(f)?[1,2,3]:[1])){for(const n of ns){for(const w of wCounts){for(const neg of negs){tasks.push(task(f,"train",k,width,n,w,neg));}}}}}}return {schema:"VT07-finite-dsl-extended-v1",evaluation_scope:"post-hoc extended training set (not preregistered); frozen dev/test untouched",families,tasks,task_count:tasks.length};}function writeExtended(){const data=generateExtended();const raw=JSON.stringify(data,null,2)+"\n";fs.writeFileSync(path.join(__dirname,"tasks-extended.json"),raw);const manifest={study:"VEIL-TRACE-07-extended",schema:data.schema,sha256:crypto.createHash("sha256").update(raw).digest("hex"),bytes:Buffer.byteLength(raw),task_count:data.tasks.length,split_counts:{train:data.tasks.length},families,note:"Post-hoc extended training set; not preregistered. Frozen tasks.json untouched."};fs.writeFileSync(path.join(__dirname,"manifest-extended.json"),JSON.stringify(manifest,null,2)+"\n");console.log(JSON.stringify({tasks:data.tasks.length,sha256:manifest.sha256}));}function write(){
  const data=generate(),raw=JSON.stringify(data,null,2)+"\n";
  fs.writeFileSync(path.join(__dirname,"tasks.json"),raw);
  const manifest={study:"VEIL-TRACE-07",schema:data.schema,sha256:crypto.createHash("sha256").update(raw).digest("hex"),bytes:Buffer.byteLength(raw),task_count:data.tasks.length,split_counts:Object.fromEntries(Object.keys(families).map(s=>[s,data.tasks.filter(t=>t.split===s).length])),families,task_sha256:Object.fromEntries(data.tasks.map(t=>[t.id,crypto.createHash("sha256").update(JSON.stringify(t)).digest("hex")]))};
  fs.writeFileSync(path.join(__dirname,"manifest.json"),JSON.stringify(manifest,null,2)+"\n");console.log(JSON.stringify({tasks:manifest.task_count,split_counts:manifest.split_counts,sha256:manifest.sha256}));
}
module.exports={generate:generateExtended,generateExtended,base,reachable};if(require.main===module)writeExtended();
