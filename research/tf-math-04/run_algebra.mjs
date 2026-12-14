import {readFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const api=new Function(read("../tf-math-02/core.js"))();const g=new Function(read("./gym.js"))()(api);const a=new Function(read("./evidence_algebra.js"))()(g);
const actual=JSON.stringify(a.run(),null,2)+"\n";if(process.argv.includes("--check")){if(actual!==read("./receipts/evidence_algebra.json"))throw Error("receipt mismatch");console.log("PASS evidence algebra");}else process.stdout.write(actual);
