"use strict";
// Pin and adapt the old local MLP only at the witness input and exported API.
// Labels still use the independent exact specification, not receipt assertions.
return function load(source,g,previous){
 const edits=[
  ['function prepare(events,assisted){return previous.encode(events,{ordered:false,relative:false,mask:true,assisted})}',
   'function prepare(events,assisted,checked){const seq=previous.encode(events,{ordered:false,relative:false,mask:true,assisted:false});if(!assisted)return seq;if(!Number.isSafeInteger(checked))throw Error("checked witness required");const c=events[0],w=checked;for(const {x,j} of seq){const e=events[j];const put=(k,v)=>{if(v!==0)x.push([k,v])};put(68,w/c.p);put(69,Number(c.value===w));put(70,Math.sign(c.value-w));if(e.value!==undefined){put(71,Number(e.value===w));put(72,Math.sign(e.value-w));}}return seq;}'],
  ['prepare(row.events,model.assisted),target=bits(row.events)','prepare(row.events,model.assisted,row.checkedValue),target=bits(row.events)'],
  ['function predict(model,events){','function predict(model,events,checked){'],
  ['prepare(events,model.assisted)){','prepare(events,model.assisted,checked)){'],
  ['return {run,qualify,bits,collapse};','return {train,predict,prepare,forward,qualify,bits,collapse,digest,gradientCheck};']
 ];
 for(const [a,b] of edits){if(source.split(a).length!==2)throw Error("adapter anchor "+a);source=source.replace(a,b);}
 return new Function(source)()(g,previous);
};