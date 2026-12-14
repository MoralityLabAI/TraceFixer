import {readFileSync,writeFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const api=new Function(read("../tf-math-02/core.js"))();
const gym=new Function(read("./gym.js"))()(api);
const models=new Function(read("./model.js"))()(gym);
if(process.argv[2]==="--export"){if(!process.argv[3])throw Error("path required");writeFileSync(process.argv[3],gym.dataset().map(r=>JSON.stringify(r)).join("\n")+"\n",{flag:"wx"});}else if(process.argv[2]==="--check-gym"){const checks=gym.qualify(gym.dataset());if(JSON.stringify(checks)!==JSON.stringify(JSON.parse(read("./freeze.json")).checks))throw Error("gym mismatch");console.log("PASS frozen gym");}else{const name=process.argv[2];if(!name)throw Error("arm name or --check-gym required");const result=name==="baselines"?models.baselines():models.runArm(name);const actual=JSON.stringify(result,null,2)+"\n";if(process.argv.includes("--check")){if(actual!==read("./receipts/"+name+".json"))throw Error("receipt mismatch (check JS engine)");console.log("PASS "+name);}else process.stdout.write(actual);}
