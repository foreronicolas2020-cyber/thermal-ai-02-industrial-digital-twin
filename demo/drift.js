/* RC7.2 distribution monitoring. Descriptive PSI, not an accuracy estimate. */
(function(root){
'use strict';
function monitor(reference,current){
 if(!reference||!Array.isArray(reference.features)||!Array.isArray(current)||current.length<30||current.length>2160)throw Error('Se requieren 30–2160 vectores históricos completos.');
 const eps=.5,results=[];
 for(const f of reference.features){
  const values=current.map(r=>r[f.name]);
  if(values.some(v=>typeof v!=='number'||!Number.isFinite(v)))throw Error('Variable ausente o inválida: '+f.name);
  const counts=Array(f.edges.length+1).fill(0);
  for(const v of values){let i=0;while(i<f.edges.length&&v>=f.edges[i])i++;counts[i]++}
  const n=counts.length,p=f.counts.map(v=>(v+eps)/(f.n+eps*n)),q=counts.map(v=>(v+eps)/(values.length+eps*n));
  const psi=p.reduce((s,v,i)=>s+(q[i]-v)*Math.log(q[i]/v),0);
  const out=values.filter(v=>v<f.min||v>f.max).length/values.length;
  results.push({feature:f.name,psi,reference_outside_fraction:out,current_n:values.length,status:psi>=.25?'review':psi>=.1?'watch':'low'});
 }
 return {results:results.sort((a,b)=>b.psi-a.psi),n:current.length,reference_n:reference.n,notice:'Descriptive distribution shift only; correlated hourly windows and operating regime changes can trigger alerts. No inference about prediction accuracy without observed labels. PSI thresholds are heuristic.'};
}
root.ThermalDrift={monitor};
})(typeof window==='undefined'?globalThis:window);
