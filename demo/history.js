/* RC5 causal historian. All files remain in browser memory. */
(function(root){
'use strict';
const cols=['m_hot_kg_s','m_cold_kg_s','T_hot_in_C','T_cold_in_C','T_hot_out_C','T_cold_out_C'];
const header=['timestamp',...cols,'cleaning_event'];
const MAX=2160, HOUR=3600000;
function parse(text){
 if(typeof text!=='string'||text.length>2e6)throw Error('CSV superior a 2 MB.');
 const lines=text.replace(/^\uFEFF/,'').trim().split(/\r?\n/);
 if(lines.length<2||lines.length>MAX+1)throw Error('Se requieren entre 1 y 2160 registros.');
 const keys=lines[0].split(',').map(x=>x.trim());
 if(keys.length!==header.length||new Set(keys).size!==header.length||header.some(k=>!keys.includes(k)))throw Error('Encabezado incorrecto. Usa la plantilla CSV.');
 return lines.slice(1).map((line,i)=>{
  const v=line.split(',').map(x=>x.trim());if(v.length!==keys.length)throw Error('Columnas incorrectas en fila '+(i+2));
  const r=Object.fromEntries(keys.map((k,j)=>[k,v[j]]));
  if(!/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?$/.test(r.timestamp))throw Error('Fecha inválida en fila '+(i+2));
  const ts=r.timestamp.replace(' ','T');r.timestamp=/(Z|[+-]\d{2}:\d{2})$/.test(ts)?ts:ts+'Z';
  for(const k of cols){if(!r[k]||!Number.isFinite(Number(r[k])))throw Error('Número inválido en fila '+(i+2));r[k]=Number(r[k])}
  if(!/^(true|false|0|1)$/i.test(r.cleaning_event))throw Error('Evento de limpieza inválido en fila '+(i+2));
  r.cleaning_event=/^(true|1)$/i.test(r.cleaning_event);return r;
 });
}
function calculate(rows,model,scheduled=false){
 if(!Array.isArray(rows)||rows.length<1||rows.length>MAX||rows[0].cleaning_event!==true)throw Error('El historial debe comenzar con una limpieza conocida.');
 const series=[],cycle=[],monitorRows=[];let prevTime=null,ewm=null;
 const estimate=a=>root.ThermalParity.estimate(Object.fromEntries(['mh','mc','hi','ci','ho','co'].map((k,i)=>[k,a[i]])));
 for(let i=0;i<rows.length;i++){
  const row=rows[i],t=Date.parse(row.timestamp),a=cols.map(k=>row[k]);
  if(!Number.isFinite(t)||(prevTime!==null&&t-prevTime!==HOUR))throw Error('Historial no horario, duplicado o desordenado en fila '+(i+1));
  if(typeof row.cleaning_event!=='boolean'||a.some(v=>!Number.isFinite(v))||a.slice(0,2).some(v=>v<.001||v>100)||a.slice(2).some(v=>v<0||v>150))throw Error('Mediciones fuera de rango en fila '+(i+1));
  prevTime=t;if(row.cleaning_event){cycle.length=0;ewm=null}
  let s;try{s=estimate(a)}catch(e){throw Error('Fila '+(i+1)+': '+e.message)}
  let jac=[];try{for(let j=2;j<6;j++){const ap=a.slice(),am=a.slice();ap[j]+=.001;am[j]-=.001;jac.push((estimate(ap).U-estimate(am).U)/.002)}}catch(e){
   const [mh,mc,hi,ci]=a,ch=mh*4180,cc=mc*4180,cm=Math.min(ch,cc),cr=cm/Math.max(ch,cc),wh=cc**2/(ch**2+cc**2),wc=1-wh,delta=hi-ci,eff=s.Q_kW*1000/(cm*delta);
   jac=[wh*ch,-wc*cc,-wh*ch,wc*cc].map((v,j)=>cm/80*(v/(cm*delta)-eff*[1,-1,0,0][j]/delta)/((1-eff)*(1-cr*eff)));
  }
  const std=.15*Math.hypot(...jac);ewm=ewm===null?s.U:2/13*s.U+11/13*ewm;
  const f={...Object.fromEntries(cols.map((k,j)=>[k,a[j]])),U_ewm:ewm,Rf_ewm:1/ewm-1/650,U_est_W_m2K_std:std,Q_loss_est_kW:s.Q_loss_kW,balance_z:s.balance_z,age_h:cycle.length,health_ewm_pct:100*ewm/650};
  cycle.push(f);if(!s.quality_warning)monitorRows.push({...f});series.push({timestamp:new Date(t).toISOString(),U:ewm,balance_z:s.balance_z,quality_warning:s.quality_warning,cleaning_event:row.cleaning_event});
 }
 const last=cycle.at(-1),age=last.age_h,s=estimate(cols.map(k=>last[k])),warnings=[],recent=series.slice(-73),bad=recent.filter(r=>Math.abs(r.balance_z)>3).length;
 if(s.quality_warning)warnings.push('Medición actual o referencia limpia requiere revisión.');
 if(bad)warnings.push('Historial reciente con advertencias de balance energético.');
 if(age<72)warnings.push('Se necesitan 73 observaciones horarias desde la última limpieza.');
 if(scheduled&&age>=1800)warnings.push('Edad fuera del calendario nominal de limpieza.');
 let features=null,forecast=null;
 if(age>=72){features={...last};for(const k of ['U_ewm','Rf_ewm','Q_loss_est_kW']){
 for(const lag of [1,6,24,72])features[k+'_lag'+lag]=cycle[age-lag][k];
 for(const n of [6,24,72]){const v=cycle.slice(-n).map(r=>r[k]),mean=v.reduce((a,b)=>a+b,0)/n;features[k+'_mean'+n]=mean;features[k+'_std'+n]=Math.sqrt(v.reduce((a,b)=>a+(b-mean)**2,0)/(n-1))}
 features[k+'_slope24']=(last[k]-cycle[age-24][k])/24;
 }
 if(!s.quality_warning&&bad/recent.length<=.05&&(!scheduled||age<1800))try{forecast=root.ThermalInference.predict(features,scheduled,model)}catch(e){warnings.push(e.message)}
 }
 return {age_h:age,sensor:s,U_ewm:last.U_ewm,U_nominal_95_interval:[s.U-1.96*last.U_est_W_m2K_std,s.U+1.96*last.U_est_W_m2K_std],features,forecast,warnings,history:series.slice(-720),n_rows:rows.length,monitorRows,scheduled};
}
root.ThermalHistory={parse,calculate,header};
})(typeof window==='undefined'?globalThis:window);
