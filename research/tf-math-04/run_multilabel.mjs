import {readFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const api=new Function(read("../tf-math-02/core.js"))();const g=new Function(read("./gym.js"))()(api);const p=new Function(read("./load_prior.js"))()(read("../tf-math-03/model.js"),g);const m=new Function(read("./multilabel.js"))()(g,p);
const [mode,seed,...flags]=process.argv.slice(2);if(!["raw","witness"].includes(mode)||![17,29,43].includes(Number(seed)))throw Error("mode/seed");
const actual=JSON.stringify(m.run(mode==="witness",Number(seed)),null,2)+"\n";if(flags.includes("--check")){if(actual!==read("./receipts/multilabel-"+mode+"-"+seed+".json"))throw Error("receipt mismatch");console.log("PASS multilabel "+mode+" "+seed);}else process.stdout.write(actual);
