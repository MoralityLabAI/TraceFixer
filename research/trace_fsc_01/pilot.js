function run() {
  "use strict";
  let checks=0;
  function check(ok,label){if(!ok)throw Error(label);checks++;}
  function words(alphabet,max) {
    const all=[[]]; let level=[[]];
    for(let k=1;k<=max;k++){level=level.flatMap(w=>alphabet.map(x=>[...w,x]));all.push(...level);}
    return all;
  }
  const lists=words([0,1,2],3);
  const ordered=(x,y)=>y.every((v,i)=>i===0||y[i-1]<=v);
  const bag=(x,y)=>[0,1,2].every(v=>x.filter(z=>z===v).length===y.filter(z=>z===v).length);
  const length=(x,y)=>x.length===y.length;
  const support=(x,y)=>[0,1,2].every(v=>x.includes(v)===y.includes(v));
  const sortRef={ordered,bag};
  const sortSpecs={
    ordered:[ordered], ordered_length:[ordered,length],
    ordered_length_support:[ordered,length,support], full:[ordered,bag],
    redundant:[ordered,bag,length,support], bag_only:[bag], impossible:[()=>false]
  };
  const sort={};
  for(const [name,preds] of Object.entries(sortSpecs)){
    const admissible=lists.map(x=>({x,ys:lists.filter(y=>preds.every(p=>p(x,y)))}));
    const missing=admissible.find(a=>a.ys.length===0);
    const obligations={};
    for(const [key,p] of Object.entries(sortRef)){
      let witness=null;
      for(const {x,ys} of admissible){
        const y=ys.find(y=>!p(x,y));
        if(y!==undefined){witness={x,y};break;}
      }
      obligations[key]=missing?{status:"INCONSISTENT"}:witness?{status:"REFUTED_BOUNDED",witness}:{status:"CERTIFIED_BOUNDED"};
      if(witness&&!missing)check(preds.every(q=>q(witness.x,witness.y))&&!p(witness.x,witness.y),name+":"+key+" witness");
    }
    sort[name]={status:missing?"INCONSISTENT":Object.values(obligations).every(o=>o.status==="CERTIFIED_BOUNDED")?"CERTIFIED_BOUNDED":"REFUTED_BOUNDED",total_function_exists:!missing,admissible_pairs:admissible.reduce((n,a)=>n+a.ys.length,0),obligations};
  }
  const traces=words(["begin","review","finish","cancel"],4);
  const reviewed=t=>t.every((e,i)=>e!=="finish"||t.slice(0,i).some((r,j)=>r==="review"&&t.slice(0,j).includes("begin")));
  const notCanceled=t=>t.every((e,i)=>e!=="finish"||!t.slice(0,i).includes("cancel"));
  const once=t=>t.filter(e=>e==="finish").length<=1;
  const traceRef={reviewed,not_canceled:notCanceled,once};
  const traceSpecs={full:[reviewed,notCanceled,once],omit_review:[notCanceled,once],omit_cancel:[reviewed,once],omit_once:[reviewed,notCanceled],stronger:[reviewed,notCanceled,once,t=>!t.includes("cancel")],block_completion:[t=>!t.includes("finish")],impossible:[()=>false]};
  const trace={};
  const positive=["begin","review","finish"];
  for(const [name,preds] of Object.entries(traceSpecs)){
    const allowed=traces.filter(t=>preds.every(p=>p(t)));
    const obligations={};
    for(const [key,p] of Object.entries(traceRef)){
      const witness=allowed.find(t=>!p(t));
      obligations[key]=!allowed.length?{status:"INCONSISTENT"}:witness?{status:"REFUTED_BOUNDED",witness}:{status:"CERTIFIED_BOUNDED"};
      if(witness)check(preds.every(q=>q(witness))&&!p(witness),name+":"+key+" witness");
    }
    trace[name]={status:!allowed.length?"INCONSISTENT":Object.values(obligations).every(o=>o.status==="CERTIFIED_BOUNDED")?"CERTIFIED_BOUNDED":"REFUTED_BOUNDED",admissible_traces:allowed.length,positive_control:preds.every(p=>p(positive)),obligations};
  }
  check(lists.length===40&&new Set(lists.map(JSON.stringify)).size===40,"list domain");
  check(traces.length===341&&new Set(traces.map(JSON.stringify)).size===341,"trace domain");
  for(const x of lists){
    const oracle=[...x].sort((a,b)=>a-b);
    const ys=lists.filter(y=>ordered(x,y)&&bag(x,y));
    check(ys.length===1&&JSON.stringify(ys[0])===JSON.stringify(oracle),"sorting oracle "+JSON.stringify(x));
  }
  const expectedSort={ordered:"REFUTED_BOUNDED",ordered_length:"REFUTED_BOUNDED",ordered_length_support:"REFUTED_BOUNDED",full:"CERTIFIED_BOUNDED",redundant:"CERTIFIED_BOUNDED",bag_only:"REFUTED_BOUNDED",impossible:"INCONSISTENT"};
  const expectedTrace={full:"CERTIFIED_BOUNDED",omit_review:"REFUTED_BOUNDED",omit_cancel:"REFUTED_BOUNDED",omit_once:"REFUTED_BOUNDED",stronger:"CERTIFIED_BOUNDED",block_completion:"CERTIFIED_BOUNDED",impossible:"INCONSISTENT"};
  for(const [n,s] of Object.entries(expectedSort))check(sort[n].status===s,"sort status "+n);
  for(const [n,s] of Object.entries(expectedTrace))check(trace[n].status===s,"trace status "+n);
  check(trace.full.positive_control&&trace.stronger.positive_control&&!trace.block_completion.positive_control,"utility gate");
  check(trace.omit_review.obligations.reviewed.status==="REFUTED_BOUNDED","review omission");
  check(trace.omit_cancel.obligations.not_canceled.status==="REFUTED_BOUNDED","cancel omission");
  check(trace.omit_once.obligations.once.status==="REFUTED_BOUNDED","once omission");
  check(!reviewed(["finish"])&&reviewed(positive),"review semantics");
  check(!notCanceled(["begin","review","cancel","finish"])&&notCanceled(["begin","review","finish","cancel"]),"cancel semantics");
  check(!once(["finish","finish"])&&once([]),"once semantics");
  return {scope:{list_alphabet:[0,1,2],list_max_length:3,list_inputs:lists.length,list_outputs:lists.length,pairs:lists.length**2,trace_alphabet:["begin","review","finish","cancel"],trace_max_length:4,traces:traces.length},sort,trace,checks,verdict:"PASS_BOUNDED_PILOT"};
}

console.log(JSON.stringify(run(), null, 2));
