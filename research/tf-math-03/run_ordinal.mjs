import {readFileSync} from "node:fs";
const read=p=>readFileSync(new URL(p,import.meta.url),"utf8");
const api=new Function(read("../tf-math-02/core.js"))();
const g=new Function(read("./gym.js"))()(api);
const m=new Function(read("./model.js"))()(g);
const recorded=Object.fromEntries(["bag","relative_masked","relative_masked_witness"].map(n=>[n,JSON.parse(read("./receipts/"+n+".json"))]));
const actual=JSON.stringify(new Function(read("./ordinal_diagnostic.js"))()(api,g,m,recorded),null,2)+"\n";
if(process.argv.includes("--check")){if(actual!==read("./receipts/ordinal_diagnostic.json"))throw Error("ordinal receipt mismatch");console.log("PASS ordinal diagnostic");}else process.stdout.write(actual);
