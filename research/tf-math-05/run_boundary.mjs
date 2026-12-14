import {readFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const {cached}=new Function(read("./load_oracle.js"))()(read("../tf-math-02/core.js"));const old=new Function(read("../tf-math-04/gym.js"))()(cached),g=new Function(read("./gym.js"))()(cached,old);const b=new Function(read("./witness_boundary.js"))()(g);
const actual=JSON.stringify(b.run(),null,2)+"\n";if(process.argv.includes("--check")){if(actual!==read("./receipts/witness_boundary.json"))throw Error("receipt mismatch");console.log("PASS witness boundary");}else process.stdout.write(actual);
