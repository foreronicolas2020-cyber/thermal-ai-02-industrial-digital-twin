/* Portable inference for the six exported StandardScaler/Ridge pipelines.
 * Only the nominal RC3 asset is supported; no arbitrary geometry inference. */
(function(root){
'use strict';
const UC=650,RINF=.0012,H=[24,168,336],clip=(x,l,u)=>Math.max(l,Math.min(u,x));
function predict(x,scheduled,model){
 const keys=model.features, cal=model.assurance, values=keys.map(k=>x[k]);
 if(Object.keys(x).length!==keys.length||values.some(v=>typeof v!=='number'||!Number.isFinite(v)||Math.abs(v)>1e8))throw Error('Se requieren exactamente 46 variables numéricas finitas.');
 const age=x.age_h,u=x.U_ewm,r=x.Rf_ewm;
 if(!Number.isInteger(age)||age<72||!(u>0&&u<=700)||Math.abs(r-(1/u-1/UC))>1e-8||Math.abs(x.health_ewm_pct-100*u/UC)>1e-5||keys.some(k=>k.includes('_std')&&x[k]<0)||scheduled&&age>=1800)throw Error('Estado térmico, edad o incertidumbre incompatibles.');
 const [mh,mc,hi,ci,ho,co]=values;
 if(!(mh>=.001&&mh<=100&&mc>=.001&&mc<=100&&[hi,ci,ho,co].every(v=>v>=0&&v<=150)&&hi>ci&&hi>ho&&ho>ci&&hi>co&&co>ci))throw Error('Mediciones incompatibles.');
 const ch=mh*4180,cc=mc*4180,cm=Math.min(ch,cc),cr=cm/Math.max(ch,cc),qh=ch*(hi-ho),qc=cc*(co-ci),vh=2*(ch*.15)**2,vc=2*(cc*.15)**2,e=(qh/vh+qc/vc)/(1/vh+1/vc)/(cm*(hi-ci));
 if(!(e>0&&e<1))throw Error('Efectividad inválida.');
 const ntu=Math.abs(1-cr)<1e-8?e/(1-e):Math.log1p(e*(1-cr)/(1-e))/(1-cr);
 if(Math.abs((qh-qc)/Math.sqrt(vh+vc))>3||ntu*cm/80>UC+1e-8)throw Error('Mediciones con advertencia de calidad.');
 const c=cal.ood,z=c.keys.map((k,i)=>Math.abs((x[k]-c.median[i])/c.scale[i])),flags=c.keys.filter((k,i)=>z[i]>c.threshold);
 const ratio=RINF-x.Rf_ewm_lag72>1e-5?(RINF-r)/(RINF-x.Rf_ewm_lag72):-1,k=ratio>0?-Math.log(ratio)/72:null;
 if(k===null||k<.00048||k>.00112)flags.push('observed_fouling_kinetics');
 const ood={flag:flags.length>0,score:Math.max(...z),threshold:c.threshold,features:flags,kinetic_estimate_h_inv:k},mode=scheduled?'hybrid_nominal_schedule':'hybrid_no_cleaning';
 return H.map(h=>{
 let rr=clip(r,0,RINF);
 if(scheduled){for(let j=1;j<=h;j++){rr=RINF-(RINF-rr)*(1-.0008);if((age+j)%1800===0)rr*=.1}}else rr=RINF-(RINF-rr)*Math.pow(1-.0008,h);
 const physics_U=1/(1/UC+rr),m=model.pipelines[mode][h],raw=physics_U+m.intercept+values.reduce((s,v,i)=>s+(v-m.mean[i])/m.scale[i]*m.coef[i],0);
 if(!Number.isFinite(raw))throw Error('Predicción no finita.');
 const predicted_U=clip(raw,1e-6,UC),clipped=!(raw>0&&raw<=UC),usable_for_decision=!ood.flag&&!clipped,q=cal.intervals[mode][h];
 const interval_95=ood.flag?null:[Math.max(0,predicted_U-q),Math.min(UC,predicted_U+q)];
 let scenario_envelope=null,shift_empirical_interval=null,screening_envelope=null;
 if(!scheduled&&!ood.flag){const delta=Math.max(4,1.96*x.U_est_W_m2K_std),project=(v,k)=>1/(1/UC+RINF-(RINF-clip(1/v-1/UC,0,RINF))*Math.exp(-k*h));scenario_envelope=[Math.min(interval_95[0],project(Math.max(1,u-delta),.0025)),Math.max(interval_95[1],project(Math.min(UC,u+delta),.0002))];const qs=cal.shift_calibration?.[h]?.half_width;if(qs!==undefined)shift_empirical_interval=[Math.max(0,predicted_U-qs),Math.min(UC,predicted_U+qs)];const si=shift_empirical_interval||scenario_envelope;screening_envelope=[Math.min(si[0],scenario_envelope[0]),Math.max(si[1],scenario_envelope[1])]}
 return {horizon_h:h,physics_U,predicted_U,clipped,mode,ood,usable_for_decision,interval_95,scenario_envelope,shift_empirical_interval,screening_envelope};
 });
}
root.ThermalInference={predict};
})(typeof window==='undefined'?globalThis:window);
