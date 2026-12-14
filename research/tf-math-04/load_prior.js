"use strict";
// Only evaluation note-pair grouping changes for the richer case identity.
return function loadPrior(source,g){
 const needle="const key=r.meta.root+\"/\"+r.meta.v+\"/\"+r.meta.layout,n=notes.get(key)||[];";
 const replacement='const key=(r.meta.key??(r.meta.root+"/"+r.meta.v))+"/"+r.meta.layout,n=notes.get(key)||[];';
 if(source.split(needle).length!==2)throw Error("pair-key anchor");
 return new Function(source.replace(needle,replacement))()(g);
};
