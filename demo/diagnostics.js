/* RC7 interpretable statistical diagnostic screening, not causal identification. */
(function(root){
'use strict';
function assess(rows,options={}){
 const {baseline=48,threshold=5,allowance=.5,flowThreshold=.1}=options;
 if(!Number.isInteger(baseline)||baseline<12||baseline>720||!Number.isFinite(threshold)||threshold<=0||!Number.isFinite(allowance)||allowance<0||!Number.isFinite(flowThreshold)||flowThreshold<=0||!Array.isArray(rows)||rows.length<=baseline||rows.length>2161)throw Error('Configuración o historial insuficiente.');
 const valid=r=>r&&Number.isFinite(r.balance_z)&&Number.isFinite(r.sensor_U)&&r.sensor_U>0&&Number.isFinite(r.mh)&&r.mh>0&&Number.isFinite(r.mc)&&r.mc>0;
 const base=rows.slice(0,baseline);
 if(base.some(r=>!valid(r)||r.quality_warning))throw Error('La referencia debe contener mediciones válidas sin alertas.');
 const mean=(a)=>a.reduce((s,v)=>s+v,0)/a.length;
 const center=mean(base.map(r=>r.balance_z)),mh0=mean(base.map(r=>r.mh)),mc0=mean(base.map(r=>r.mc));
 let pos=0,neg=0,prev=null,window=[],events=[];
 const results=rows.map((r,i)=>{
  if(i<baseline)return {index:i,status:'baseline',flags:[],cusum_positive:0,cusum_negative:0};
  const flags=[];
  if(r.cleaning){pos=0;neg=0;window=[];prev=null}
  if(!valid(r)){pos=0;neg=0;window=[];prev=null;return {index:i,status:'invalid',flags:['measurement_invalid'],cusum_positive:0,cusum_negative:0}}
  const z=r.balance_z-center;
  pos=Math.max(0,pos+z-allowance);neg=Math.max(0,neg-z-allowance);
  if(Math.abs(r.balance_z)>3||pos>=threshold||neg>=threshold)flags.push('instrument_or_balance');
  if(Math.max(Math.abs(r.mh/mh0-1),Math.abs(r.mc/mc0-1))>flowThreshold)flags.push('operating_change');
  if(r.quality_warning||flags.includes('instrument_or_balance')){window=[];prev=null}
  else{
   const rf=1/r.sensor_U-1/650;
   if(prev!==null&&Math.abs(rf-prev)>.0002)window=[];
   window.push(rf);if(window.length>25)window.shift();prev=rf;
   if(window.length===25&&window[0]>=0&&window.at(-1)>window[0]&&.0012-window[0]>1e-5){
    const ratio=(.0012-window.at(-1))/(.0012-window[0]);
    if(ratio>0&&-Math.log(ratio)/24>.00112)flags.push('accelerated_fouling_candidate');
   }
  }
  const status=flags.length?'review':'no_alert';
  return {index:i,status,flags,cusum_positive:pos,cusum_negative:neg};
 });
 for(const r of results)for(const f of r.flags){if(!events.some(e=>e.flag===f))events.push({flag:f,first_index:r.index})}
 return {baseline,results,events,counts:Object.fromEntries(['instrument_or_balance','operating_change','accelerated_fouling_candidate','measurement_invalid'].map(f=>[f,results.filter(r=>r.flags.includes(f)).length])),notice:'Screening only. Balance residual cannot identify a particular faulty instrument; flow shifts are not necessarily faults; fouling candidate requires independent confirmation.'};
}
function benchmark(){
 const base={hours:336,k:.0008,cleanEvery:0,recovery:.9,flowChange:1,changeHour:96,drift:0,initialRf:0};
 const specs=[['nominal',{},null],['cold_outlet_drift',{drift:.01},'instrument_or_balance'],['flow_step',{flowChange:.8},'operating_change'],['accelerated_kinetics',{k:.002},'accelerated_fouling_candidate']];
 return specs.map(([name,changes,expected])=>{
 const sim=root.ThermalDecision.simulate({...base,...changes}),result=assess(sim.rows);
 const onset=name==='accelerated_kinetics'?48:96;
 const e=result.events.find(v=>v.flag===expected);
 return {name,expected,detected:expected?!!e:null,first_index:e?e.first_index:null,delay_h:e?e.first_index-onset:null,alerts:result.counts,pre_event_alerts:result.results.filter(r=>r.index>=48&&r.index<onset&&r.flags.length).length};
 });
}
root.ThermalDiagnostics={assess,benchmark};
})(typeof window==='undefined'?globalThis:window);
