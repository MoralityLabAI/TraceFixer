"use strict";
// Post-hoc fit accuracy diagnostic; training and frozen audit unchanged.
return function make(g,source,prefix,context){
 const a="const cal=g.evaluate(rows.filter(r=>r.split===\"cal\"),predict),audit=g.evaluate(rows.filter(r=>r.split===\"audit\"),predict);";
 const b="const gates={accuracy:audit.all.correct/audit.all.rows>=.95,collision:audit.all.bothCorrect/audit.all.collisionPairs>=.90,layout:audit.all.layoutAgreement===audit.all.layoutPairs};";
 if(source.split(a).length!==2||source.split(b).length!==2||source.split("return {schema:\"tf-math-08/arity-model-v1\",").length!==2)throw Error("diagnostic anchors");
 source=source.replace(a,a+"\n  const fitMetrics=g.evaluate(fit,predict);").replace('return {schema:"tf-math-08/arity-model-v1",','return {fitMetrics,schema:"tf-math-08/arity-model-v1",');
 const m=new Function(source)()(g,prefix,context);
 function run(mode,seed,expected){
  const a=m.run(mode,seed),fit=a.fitMetrics;delete a.fitMetrics;
  if(JSON.stringify(a,null,2)+"\n"!==expected)throw Error("original model receipt changed");
  return {schema:"tf-math-08/arity-fit-diagnostic-v1",mode,seed,replay:"PASS byte-identical original receipt",fit,cal:a.cal.all,audit:a.audit.all};
 }
 return {run};
};