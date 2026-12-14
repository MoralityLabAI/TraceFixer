import {readFileSync} from "node:fs";
const api=new Function(readFileSync(new URL("./core.js",import.meta.url),"utf8"))();
const diagnose=new Function(readFileSync(new URL("./layout_diagnostic.js",import.meta.url),"utf8"))();
const actual=JSON.stringify(diagnose(api),null,2)+"\n";
if(process.argv.includes("--check")){if(actual!==readFileSync(new URL("./layout_receipt.json",import.meta.url),"utf8"))throw Error("layout receipt mismatch");console.log("PASS: layout diagnostic");}else process.stdout.write(actual);
