import {readFileSync,writeFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const api=new Function(read("../tf-math-02/core.js"))();
const g=new Function(read("./gym.js"))()(api);
const p=new Function(read("./load_prior.js"))()(read("../tf-math-03/model.js"),g);
const m=new Function(read("./experiment.js"))()(g,p);
const [name,seed,...flags]=process.argv.slice(2);
if(name==="--check-gym"){if(JSON.stringify(g.qualify(g.dataset()))!==JSON.stringify(JSON.parse(read("./freeze.json")).qualification))throw Error("freeze mismatch");console.log("PASS frozen gym");}else if(name==="--export"){if(!seed)throw Error("path required");writeFileSync(seed,g.dataset().map(r=>JSON.stringify(r)).join("\n")+"\n",{flag:"wx"});}else{const result=name==="baselines"?m.baselines():m.run(name,Number(seed));const key=name==="baselines"?name:name+"-"+seed;const actual=JSON.stringify(result,null,2)+"\n";if([seed,...flags].includes("--check")){if(actual!==read("./receipts/"+key+".json"))throw Error("receipt mismatch");console.log("PASS "+key);}else process.stdout.write(actual);}
