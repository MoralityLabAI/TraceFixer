import {readFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const api=new Function(read("../tf-math-02/core.js"))();const g=new Function(read("./gym.js"))()(api);const m=new Function(read("./model.js"))()(g);
const actual=JSON.stringify(new Function(read("./ordinal_recovery.js"))()(api,g,m),null,2)+"\n";
if(process.argv.includes("--check")){if(actual!==read("./receipts/ordinal_recovery.json"))throw Error("recovery receipt mismatch");console.log("PASS ordinal recovery");}else process.stdout.write(actual);
