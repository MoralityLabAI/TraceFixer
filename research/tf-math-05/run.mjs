import {readFileSync,writeFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const {original,cached}=new Function(read("./load_oracle.js"))()(read("../tf-math-02/core.js"));
const old=new Function(read("../tf-math-04/gym.js"))()(cached),g=new Function(read("./gym.js"))()(cached,old);
const p=new Function(read("../tf-math-04/load_prior.js"))()(read("../tf-math-03/model.js"),g);
const model=new Function(read("../tf-math-04/multilabel.js"))()(g,p);
const [mode,seed,...flags]=process.argv.slice(2);
if(mode==="--check-gym"){if(JSON.stringify(g.qualify(g.dataset(),original))!==JSON.stringify(JSON.parse(read("./freeze.json")).qualification))throw Error("freeze mismatch");console.log("PASS frozen gym");}
else if(mode==="--export"){if(!seed)throw Error("path required");writeFileSync(seed,g.dataset().map(r=>JSON.stringify(r)).join("\n")+"\n",{flag:"wx"});}
else{if(!["raw","witness"].includes(mode)||![17,29,43].includes(Number(seed)))throw Error("mode/seed");const actual=JSON.stringify(model.run(mode==="witness",Number(seed)),null,2)+"\n";if(flags.includes("--check")){if(actual!==read("./receipts/"+mode+"-"+seed+".json"))throw Error("receipt mismatch");console.log("PASS "+mode+" "+seed);}else process.stdout.write(actual);}
