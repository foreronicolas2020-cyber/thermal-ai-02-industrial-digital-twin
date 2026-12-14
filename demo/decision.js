/* RC6 engineering decision tools: deterministic, independent of trained ML. */
(function(root){
'use strict';
function finite(x,name,min,max){if(typeof x!=='number'||!Number.isFinite(x)||x<min||x>max)throw Error(name+' fuera de rango');return x}
function inverse(p){
 const {mh,mc,cpH,cpC,hi,ci,u,target}=p;
 for(const [k,v] of Object.entries({mh,mc,cpH,cpC,u}))finite(v,k,1e-6,1e7);
 for(const [k,v] of Object.entries({hi,ci,target}))finite(v,k,-273.15,2000);
 if(hi<=ci||target<=ci)throw Error('La salida fría objetivo debe superar su entrada; la entrada caliente debe ser mayor.');
 const ch=mh*cpH,cc=mc*cpC,cm=Math.min(ch,cc),cr=cm/Math.max(ch,cc),q=cc*(target-ci),e=q/(cm*(hi-ci));
 if(!(e>0&&e<1))throw Error('Objetivo imposible: excede o alcanza el límite termodinámico.');
 const ntu=Math.abs(1-cr)<1e-8?e/(1-e):Math.log1p(e*(1-cr)/(1-e))/(1-cr);
 return {area_m2:ntu*cm/u,UA_W_K:ntu*cm,Q_kW:q/1000,hot_out_C:hi-q/ch,cold_out_C:target,effectiveness:e,ntu};
}
function optimize(p){
 const {price,cleanCost,downtimeCost,stopHours,k,limit,minDays,maxDays,recovery}=p;
 finite(price,'Precio',0,10);finite(cleanCost,'Limpieza',0,1e8);finite(downtimeCost,'Parada',0,1e7);finite(stopHours,'Horas parada',0,168);finite(k,'Cinética',1e-6,.1);finite(limit,'U mínimo',1,650);finite(minDays,'Días mínimos',1,365);finite(maxDays,'Días máximos',minDays,365);finite(recovery,'Recuperación',0,1);
 if(!Number.isInteger(minDays)||!Number.isInteger(maxDays))throw Error('Intervalos en días enteros.');
 const uc=650,ri=.0012,cm=8*4180,cr=.8,q=r=>{const n=80/(1/uc+r)/cm;return -Math.expm1(-n*(1-cr))/(1-cr*Math.exp(-n*(1-cr)))*cm*65/1000},q0=q(0),rows=[];
 for(let days=minDays;days<=maxDays;days++){
  const h=days*24,a=Math.exp(-k*h),res=1-recovery,r0=res*ri*(-Math.expm1(-k*h))/(1-res*a),end=ri-(ri-r0)*a;
  let loss=0;for(let j=1;j<=h;j++)loss+=q0-q(ri-(ri-r0)*Math.exp(-k*j));
  const cycles=8760/(h+stopHours),energy=loss*cycles,stop=stopHours*cycles,annualCost=energy*price+cycles*cleanCost+stop*downtimeCost;
  rows.push({days,annual_cost_usd:annualCost,lost_MWh:energy/1000,availability_pct:100*h/(h+stopHours),end_U:1/(1/uc+end),annual_cleanings:cycles,feasible:1/(1/uc+end)>=limit});
 }
 const feasible=rows.filter(r=>r.feasible),dominates=(a,b)=>a.annual_cost_usd<=b.annual_cost_usd&&a.lost_MWh<=b.lost_MWh&&a.availability_pct>=b.availability_pct&&(a.annual_cost_usd<b.annual_cost_usd||a.lost_MWh<b.lost_MWh||a.availability_pct>b.availability_pct);
 return {rows,pareto:feasible.filter(b=>!feasible.some(a=>dominates(a,b))),best:feasible.reduce((a,b)=>!a||b.annual_cost_usd<a.annual_cost_usd?b:a,null),assumptions:'Stationary nominal HX-001; lost heat during operation only; downtime valued separately; fractional annual cycles'};
}
function simulate(p){
 const {hours,k,cleanEvery,recovery,flowChange,changeHour,drift,initialRf}=p;
 finite(hours,'Horas',1,2160);finite(k,'Cinética',1e-6,.1);finite(cleanEvery,'Intervalo limpieza',0,2160);finite(recovery,'Recuperación',0,1);finite(flowChange,'Factor caudal',.2,2);finite(changeHour,'Hora perturbación',0,hours);finite(drift,'Deriva °C/h',-.02,.02);finite(initialRf,'Rf inicial',0,.0012);
 if(![hours,cleanEvery,changeHour].every(Number.isInteger))throw Error('Horas enteras requeridas.');
 let r=initialRf;const rows=[];
 for(let t=0;t<=hours;t++){
 const cleaning=t>0&&cleanEvery>0&&t%cleanEvery===0;
 if(t>0)r=.0012-(.0012-r)*Math.exp(-k);if(cleaning)r*=1-recovery;
 const mh=8*(t>=changeHour?flowChange:1),mc=10,ch=mh*4180,cc=mc*4180,cm=Math.min(ch,cc),cr=cm/Math.max(ch,cc),U=1/(1/650+r),n=80*U/cm,e=Math.abs(1-cr)<1e-8?n/(1+n):-Math.expm1(-n*(1-cr))/(1-cr*Math.exp(-n*(1-cr))),q=e*cm*65,ho=90-q/ch,co=25+q/cc,offset=drift*Math.max(0,t-changeHour);
 const measured=co+offset;let sensor=null;try{sensor=root.ThermalParity.estimate({mh,mc,hi:90,ci:25,ho,co:measured})}catch(_){}
 rows.push({hour:t,cleaning,true_U:U,Rf:r,mh,mc,hot_out_C:ho,cold_out_C:co,measured_cold_out_C:measured,Q_kW:q/1000,sensor_U:sensor?sensor.U:null,balance_z:sensor?sensor.balance_z:null,quality_warning:!sensor||sensor.quality_warning});
 }
 return {rows,warning_count:rows.filter(r=>r.quality_warning).length,assumptions:'Deterministic simulated truth; constant properties; instantaneous cleaning; sensor drift only on cold outlet; not real plant data'};
}
root.ThermalDecision={inverse,optimize,simulate};
})(typeof window==='undefined'?globalThis:window);
