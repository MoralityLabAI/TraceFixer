import {readFileSync,writeFileSync} from "node:fs";
const source=readFileSync(new URL("./core.js",import.meta.url),"utf8");
const api=new Function(source)();
const actual=JSON.stringify(api.run(),null,2)+"\n";
if(process.argv.includes("--check")){
  const recorded=readFileSync(new URL("./receipt.json",import.meta.url),"utf8");
  if(actual!==recorded)throw Error("receipt mismatch");
  process.stdout.write("PASS: exact receipt replay\n");
}else if(process.argv[2]==="--export"){
  const path=process.argv[3]; if(!path)throw Error("provide output path");
  writeFileSync(path,api.dataset().map(x=>JSON.stringify(x)).join("\n")+"\n",{flag:"wx"});
}else process.stdout.write(actual);
