"use strict";
// Memoize only the pure finite arithmetic witness, preserving the prior oracle body.
return function load(source){
 const a="function witness(f,p,a,b){",b="function independentWitness(f,p,a,b)";
 if(source.split(a).length!==2||source.split(b).length!==2)throw Error("source anchor");
 const wrapper='const witnessCache=new Map();\nfunction witness(f,p,a,b){const key=JSON.stringify([f,p,a,b]);if(!witnessCache.has(key))witnessCache.set(key,rawWitness(f,p,a,b));return witnessCache.get(key);}\n';
 const original=new Function(source)(),cached=new Function(source.replace(a,"function rawWitness(f,p,a,b){").replace(b,wrapper+b))();
 return {original,cached};
};