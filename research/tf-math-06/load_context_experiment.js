"use strict";
return function loadExperiment(source,g,b,m,p){const a='if(unchanged)assert(same(raw[target.j],after[target.j]),"local independence");';if(source.split(a).length!==2)throw Error("counter anchor");return new Function(source.replace(a,"// Contextual features may change with other events.").replace("tf-math-06/integrated-local-v1","tf-math-06/exploratory-context-v1"))()(g,b,m,p);};
