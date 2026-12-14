import {readFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const {cached}=new Function(read("../tf-math-05/load_oracle.js"))()(read("../tf-math-02/core.js"));const old=new Function(read("../tf-math-04/gym.js"))()(cached),g=new Function(read("./gym.js"))()(cached,old),b=new Function(read("./boundary.js"))()(g),x=new Function(read("./exact_control.js"))()(g,b);
const actual=JSON.stringify(x.run(),null,2)+"\n";if(process.argv.includes("--check")){if(actual!==read("./receipts/exact_control.json"))throw Error("receipt mismatch");console.log("PASS exact control");}else process.stdout.write(actual);
