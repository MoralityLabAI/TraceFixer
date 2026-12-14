import {readFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const {cached}=new Function(read("./load_oracle.js"))()(read("../tf-math-02/core.js"));const old=new Function(read("../tf-math-04/gym.js"))()(cached),g=new Function(read("./gym.js"))()(cached,old);const a=new Function(read("../tf-math-04/evidence_algebra.js"))()(g);
const actual=JSON.stringify(a.run(),null,2)+"\n";if(process.argv.includes("--check")){if(actual!==read("./receipts/fresh_algebra.json"))throw Error("receipt mismatch");console.log("PASS fresh evidence algebra");}else process.stdout.write(actual);
