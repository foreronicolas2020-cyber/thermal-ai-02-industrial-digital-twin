'use strict';
const $=id=>document.getElementById(id), fmt=(v,n=2)=>Number(v).toLocaleString('es-CO',{minimumFractionDigits:n,maximumFractionDigits:n}), cash=v=>'US$ '+fmt(v,0);
const UC=650,A=80,CP=4180,RINF=.0012;
const fields=[['mh','Caudal caliente (kg/s)',8,.001,100],['mc','Caudal frío (kg/s)',10,.001,100],['hi','Entrada caliente (°C)',90,0,150],['ci','Entrada fría (°C)',25,0,150],['ho','Salida caliente (°C)',52.64332268495666,0,150],['co','Salida fría (°C)',54.88534185203467,0,150]];
const state={}; const values=id=>Object.fromEntries([...new FormData($(id))].map(([k,v])=>[k,Number(v)]));
const esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function cards(rows){return '<div class="result">'+rows.map(([label,v,unit])=>'<div><small>'+esc(label)+'</small><strong>'+esc(v)+'</strong><span>'+esc(unit)+'</span></div>').join('')+'</div>'}
function table(head,rows){return '<div class="scroll"><table><thead><tr>'+head.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function duty(r,mh=8,mc=10,hi=90,ci=25){const cm=Math.min(mh,mc)*CP,cr=Math.min(mh,mc)/Math.max(mh,mc),n=A/(1/UC+r)/cm;const e=Math.abs(1-cr)<1e-8?n/(1+n):-Math.expm1(-n*(1-cr))/(1-cr*Math.exp(-n*(1-cr)));return e*cm*(hi-ci)/1000}
function estimate({mh,mc,hi,ci,ho,co}){if(!(mh>0&&mc>0&&hi>ci&&hi>ho&&ho>ci&&hi>co&&co>ci))throw Error('Temperaturas terminales o caudales incompatibles.');const ch=mh*CP,cc=mc*CP,cm=Math.min(ch,cc),cr=cm/Math.max(ch,cc),qh=ch*(hi-ho),qc=cc*(co-ci),vh=2*(ch*.15)**2,vc=2*(cc*.15)**2,q=(qh/vh+qc/vc)/(1/vh+1/vc),e=q/(cm*(hi-ci));if(!(e>0&&e<1))throw Error('Efectividad fuera de (0,1).');const n=Math.abs(1-cr)<1e-8?e/(1-e):Math.log1p(e*(1-cr)/(1-e))/(1-cr),u=n*cm/A,z=(qh-qc)/Math.sqrt(vh+vc);return {U:u,Rf:1/u-1/UC,Q_kW:q/1000,Q_loss_kW:duty(0,mh,mc,hi,ci)-q/1000,health_pct:100*u/UC,balance_z:z,quality_warning:Math.abs(z)>3||u>UC+1e-8}}
function sensor(){delete state.sensor;$('sensorError').textContent='';$('sensorOut').innerHTML='';try{const input=values('sensor'),r=estimate(input);state.sensor={input,output:r};$('sensorOut').innerHTML=cards([['U estimado',fmt(r.U),'W/m²K'],['Potencia',fmt(r.Q_kW),'kW'],['Salud térmica',fmt(r.health_pct),'%'],['Rf',r.Rf.toExponential(3),'m²K/W']])+table(['Indicador','Resultado'],[['Potencia perdida',fmt(r.Q_loss_kW)+' kW'],['Residual de balance',fmt(r.balance_z)+' σ'],['Calidad',r.quality_warning?'Revisar instrumentos / referencia':'Sin advertencia instrumental']]);if(r.quality_warning)$('sensorError').textContent='Advertencia de calidad: no interpretes el resultado como diagnóstico definitivo.'}catch(e){$('sensorError').textContent=e.message}}
function optimize({price,cost,k,limit}){const rows=[],q0=duty(0);for(let days=7;days<=120;days++){const h=days*24,a=Math.exp(-k*h),r0=.1*RINF*(-Math.expm1(-k*h))/(1-.1*a),rEnd=RINF-(RINF-r0)*Math.exp(-k*h),u=1/(1/UC+rEnd);let loss=0;for(let j=1;j<=h;j++)loss+=q0-duty(RINF-(RINF-r0)*Math.exp(-k*j));rows.push({days,annual_cost:(cost+price*loss)*8760/(h+8),end_U:u,loss_kWh:loss,feasible:u>=limit})}const feasible=rows.filter(r=>r.feasible);return {best:feasible.reduce((a,b)=>!a||b.annual_cost<a.annual_cost?b:a,null),baseline_75:rows[68]}}
function economic(){const input=values('economics'),r=optimize(input);state.economic={input,output:r};$('economicOut').innerHTML=r.best?cards([['Intervalo óptimo',r.best.days,'días'],['Costo anual',cash(r.best.annual_cost),'USD'],['U al final',fmt(r.best.end_U),'W/m²K'],['Diferencia vs. 75 días',cash(r.baseline_75.annual_cost-r.best.annual_cost),'USD/año']]):'<p class="warn">No existe intervalo factible en el rango evaluado.</p>';if(!r.baseline_75.feasible)$('economicOut').innerHTML+='<p class="warn">La referencia de 75 días incumple el U mínimo.</p>'}
function plot(rows){const svg=$('plot');svg.innerHTML='';if(!rows.length||rows.some(x=>!x.usable_for_decision))return;const bounds=rows.flatMap(r=>r.screening_envelope||r.interval_95||[]),lo=Math.floor(Math.min(450,...bounds,...rows.map(x=>x.predicted_U),...rows.map(x=>x.physics_U))/50)*50-10,hi=Math.ceil(Math.max(450,...bounds,...rows.map(x=>x.predicted_U),...rows.map(x=>x.physics_U))/50)*50+10;const y=v=>190-(v-lo)/(hi-lo)*160,x=h=>65+(h-24)/312*600;let html='';for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4;html+='<line x1="65" x2="665" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#34445a"/><text x="55" y="'+(y(v)+4)+'" text-anchor="end" fill="#a6bacf" font-size="12">'+v.toFixed(0)+'</text>'}for(const r of rows){const b=r.screening_envelope||r.interval_95;if(b)html+='<line x1="'+x(r.horizon_h)+'" x2="'+x(r.horizon_h)+'" y1="'+y(b[0])+'" y2="'+y(b[1])+'" stroke="#fbbf24" stroke-width="5" opacity=".7"/>'}for(const [key,color] of [['physics_U','#60a5fa'],['predicted_U','#5eead4']])html+='<polyline points="'+rows.map(r=>x(r.horizon_h)+','+y(r[key])).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="3"/>';for(const r of rows)html+='<text x="'+x(r.horizon_h)+'" y="214" text-anchor="middle" fill="#a6bacf" font-size="12">'+r.horizon_h+' h</text>';svg.innerHTML=html+'<text x="75" y="15" fill="#60a5fa" font-size="12">Física</text><text x="180" y="15" fill="#5eead4" font-size="12">ML híbrido</text>'}
function forecast(){const cases=window.THERMAL_SCENARIOS||[];const c=cases[Number($('scenario').value)];if(!c)return;state.forecast=c;const rows=c.forecast||[];$('scenarioNote').textContent=c.note;$('forecastOut').innerHTML=rows.length?table(['Horizonte','Física','ML híbrido','Intervalo nominal','Envolvente','Estado'],rows.map(r=>[r.horizon_h+' h',fmt(r.physics_U),r.usable_for_decision?fmt(r.predicted_U):'No apto',r.interval_95?r.interval_95.map(v=>fmt(v)).join(' – '):'No disponible',r.screening_envelope?r.screening_envelope.map(v=>fmt(v)).join(' – '):'—',r.usable_for_decision?'En dominio':'Revisar OOD / recorte'])):'<p class="warn">Pronóstico no disponible para este caso.</p>';plot(rows);$('decision').textContent=c.decision?'Mantenimiento integrado: '+c.decision.action+' · '+(c.decision.recommended_days===null?'Sin recomendación':c.decision.recommended_days+' días')+' · '+c.decision.reason:''}
function reset(){$('fields').innerHTML=fields.map(([k,label,v,min,max])=>'<label>'+label+'<input name="'+k+'" type="number" step="any" min="'+min+'" max="'+max+'" value="'+v+'" required></label>').join('');sensor()}
$('sensor').onsubmit=e=>{e.preventDefault();sensor()};$('economics').onsubmit=e=>{e.preventDefault();economic()};$('reset').onclick=reset;$('scenario').onchange=forecast;$('print').onclick=()=>window.print();$('export').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify({generated_at:new Date().toISOString(),provenance:window.THERMAL_PROVENANCE||null,notice:'Research prototype; nominal synthetic model, local history processing, and precomputed integrated examples',...state},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='thermal-ai-02-demo-report.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
reset();economic();const cases=window.THERMAL_SCENARIOS||[];$('scenario').innerHTML=cases.map((c,i)=>'<option value="'+i+'">'+esc(c.name)+'</option>').join('');if(cases.length)forecast();else{$('scenarioNote').textContent='Casos ML no disponibles: ejecuta el generador del sitio.';$('scenario').disabled=true}

function invalidate(key,out){delete state[key];$(out).textContent='Entradas modificadas. Recalcula antes de usar el resultado.';$('exportStatus').textContent='Las secciones modificadas se excluyen del informe hasta que se recalculen.'}
$('sensor').addEventListener('input',()=>invalidate('sensor','sensorOut'));
$('economics').addEventListener('input',()=>invalidate('economic','economicOut'));
const model=window.THERMAL_MODEL;
if(model)$('features').value=JSON.stringify(model.example,null,2);
else $('liveForecast').querySelector('button').disabled=true;
$('liveForecast').addEventListener('input',()=>invalidate('liveForecast','liveOut'));
$('liveForecast').onsubmit=e=>{e.preventDefault();delete state.liveForecast;$('liveError').textContent='';$('liveOut').innerHTML='';try{const features=JSON.parse($('features').value),scheduled=$('liveScheduled').checked,rows=ThermalInference.predict(features,scheduled,model);state.liveForecast={features,scheduled,output:rows};$('liveOut').innerHTML=table(['Horizonte','Física W/m²K','ML W/m²K','Intervalo nominal','Envolvente de cribado','OOD'],rows.map(r=>[r.horizon_h+' h',fmt(r.physics_U),r.usable_for_decision?fmt(r.predicted_U):'No apto',r.interval_95?r.interval_95.map(v=>fmt(v)).join(' – '):'No disponible',r.screening_envelope?r.screening_envelope.map(v=>fmt(v)).join(' – '):'—',r.ood.flag?r.ood.features.join(', '):'Sin alerta de dominio']));$('liveOut').insertAdjacentHTML('beforeend','<p>Intervalos sintéticos; la envolvente no es una probabilidad. Sin autorización automática de mantenimiento.</p>')}catch(err){$('liveError').textContent=err.message}};
window.ThermalParity={estimate,optimize};

function design(){delete state.design;$('designError').textContent='';$('designOut').innerHTML='';try{const input=values('design'),r=ThermalDesign.calculate(input);state.design={input,output:r};$('designOut').innerHTML=cards([['Potencia térmica',fmt(r.Q_kW),'kW'],['Efectividad',fmt(100*r.effectiveness),'%'],['Potencia de bombeo',fmt(r.pump_kW,3),'kW'],['Costo anual eléctrico',cash(r.annual_pump_cost_usd),'USD/año']])+table(['Indicador','Caliente','Frío'],[['Salida (°C)',fmt(r.hot_out_C),fmt(r.cold_out_C)],['Velocidad (m/s)',fmt(r.hot.velocity_m_s),fmt(r.cold.velocity_m_s)],['Reynolds',fmt(r.hot.Re,0),fmt(r.cold.Re,0)],['Factor Darcy',fmt(r.hot.Darcy_f,5),fmt(r.cold.Darcy_f,5)],['ΔP (kPa)',fmt(r.hot.dp_Pa/1000),fmt(r.cold.dp_Pa/1000)],['Bombeo (kW)',fmt(r.hot.pump_kW,3),fmt(r.cold.pump_kW,3)]]);if(r.hot.transition||r.cold.transition)$('designError').textContent='Régimen de transición: estimación hidráulica de incertidumbre elevada.'}catch(e){$('designError').textContent=e.message}}
$('design').onsubmit=e=>{e.preventDefault();design()};$('design').addEventListener('input',()=>invalidate('design','designOut'));design();

let historyGeneration=0;
function clearHistory(){historyGeneration++;delete state.history;$('historyError').textContent='';$('historyPlot').innerHTML='';invalidate('history','historyOut')}
$('historyFile').addEventListener('change',clearHistory);
$('historyScheduled').addEventListener('change',clearHistory);
function renderHistory(text){
 const rows=ThermalHistory.parse(text),r=ThermalHistory.calculate(rows,model,$('historyScheduled').checked);
 state.history={...r,source:'local CSV',note:'Nominal reference model; no automated maintenance recommendation'};
 $('historyOut').innerHTML=cards([['Registros',r.n_rows,'horas observadas'],['Edad del ciclo',r.age_h,'h'],['U suavizado',fmt(r.U_ewm),'W/m²K'],['Residual actual',fmt(r.sensor.balance_z),'σ']]);
 if(r.warnings.length)$('historyOut').insertAdjacentHTML('beforeend','<p class="warn">'+esc(r.warnings.join(' · '))+'</p>');
 if(r.forecast)$('historyOut').insertAdjacentHTML('beforeend',table(['Horizonte','U físico','U híbrido','Envolvente de cribado','Estado'],r.forecast.map(v=>[v.horizon_h+' h',fmt(v.physics_U),v.usable_for_decision?fmt(v.predicted_U):'No apto',v.usable_for_decision&&v.screening_envelope?v.screening_envelope.map(x=>fmt(x)).join(' – '):'—',v.usable_for_decision?'Sin alerta OOD':v.ood.features.join(', ')||'Predicción recortada'])));
 else $('historyOut').insertAdjacentHTML('beforeend','<p class="warn">Pronóstico no disponible: revisa calidad, historial y dominio.</p>');
 const series=r.history,lo=Math.min(450,...series.map(v=>v.U))-10,hi=Math.max(650,...series.map(v=>v.U))+10,x=i=>60+i/Math.max(1,series.length-1)*600,y=v=>190-(v-lo)/(hi-lo)*160;
 const svg=$('historyPlot');let markup='<text x="60" y="15" fill="#a6bacf" font-size="12">U suavizado (W/m²K) · últimas '+series.length+' horas</text>';
 for(let j=0;j<=4;j++){const v=lo+(hi-lo)*j/4;markup+='<line x1="60" x2="660" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#34445a"/><text x="50" y="'+(y(v)+4)+'" text-anchor="end" fill="#a6bacf" font-size="12">'+v.toFixed(0)+'</text>'}
 markup+='<polyline points="'+series.map((v,i)=>x(i)+','+y(v.U)).join(' ')+'" fill="none" stroke="#5eead4" stroke-width="2.5"/>';
 series.forEach((v,i)=>{if(v.cleaning_event)markup+='<line x1="'+x(i)+'" x2="'+x(i)+'" y1="25" y2="190" stroke="#60a5fa" stroke-dasharray="4 4"/>';if(v.quality_warning)markup+='<circle cx="'+x(i)+'" cy="'+y(v.U)+'" r="3" fill="#fbbf24"/>'});
 svg.innerHTML=markup;
 $('historyError').textContent='';
}
async function runHistory(load){clearHistory();const token=historyGeneration;try{const text=await load();if(token===historyGeneration)renderHistory(text)}catch(e){if(token===historyGeneration){delete state.history;$('historyOut').textContent='';$('historyError').textContent=e.message}}}
$('historyForm').onsubmit=e=>{e.preventDefault();runHistory(()=>{const file=$('historyFile').files[0];if(!file)throw Error('Selecciona un CSV.');if(file.size>2000000)throw Error('Archivo superior a 2 MB.');return file.text()})};
$('historyExample').onclick=()=>runHistory(async()=>{const res=await fetch('history_maintenance.csv');if(!res.ok)throw Error('No se pudo cargar el ejemplo. Descárgalo y selecciónalo manualmente.');return res.text()});
if(window.THERMAL_PROVENANCE)$('provenance').textContent='Versión '+THERMAL_PROVENANCE.version+' · commit '+THERMAL_PROVENANCE.revision.slice(0,12)+' · SHA256 modelo '+THERMAL_PROVENANCE.model_sha256.slice(0,16)+'…';

function rc6plot(id,series,xKey,yKeys){
 const svg=$(id),all=series.flatMap(r=>yKeys.map(k=>r[k])).filter(Number.isFinite);
 if(!all.length){svg.innerHTML='';return}
 const xmin=Math.min(...series.map(r=>r[xKey])),xmax=Math.max(...series.map(r=>r[xKey])),ymin=Math.min(...all),ymax=Math.max(...all);
 const x=v=>65+(v-xmin)/(xmax-xmin||1)*600,y=v=>215-(v-ymin)/(ymax-ymin||1)*170;
 let html='';
 for(let i=0;i<=4;i++){const v=ymin+(ymax-ymin)*i/4;html+='<line x1="65" x2="665" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#34445a"/><text x="58" y="'+(y(v)+4)+'" text-anchor="end" fill="#a6bacf" font-size="11">'+v.toFixed(1)+'</text>'}
 for(let i=0;i<=4;i++){const v=xmin+(xmax-xmin)*i/4;html+='<text x="'+x(v)+'" y="235" text-anchor="middle" fill="#a6bacf" font-size="11">'+v.toFixed(1)+'</text>'}
 yKeys.forEach((k,i)=>{const color=['#5eead4','#60a5fa'][i];let segment=[];const flush=()=>{if(segment.length)html+='<polyline points="'+segment.join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2"/>';segment=[]};for(const r of series){if(Number.isFinite(r[k]))segment.push(x(r[xKey])+','+y(r[k]));else flush()}flush();html+='<text x="'+(65+i*260)+'" y="20" fill="'+color+'" font-size="12">'+esc(k)+'</text>'});
 svg.innerHTML=html+'<text x="365" y="252" text-anchor="middle" fill="#a6bacf" font-size="11">'+esc(xKey)+'</text>';
}
function rc6run(id,compute,render){
 const clear=()=>{delete state[id];$(id+'Error').textContent='';if($(id+'Plot'))$(id+'Plot').innerHTML='';invalidate(id,id+'Out')};
 $(id).addEventListener('input',clear);
 $(id).onsubmit=e=>{e.preventDefault();clear();try{const input=values(id),output=compute(input);render(output);state[id]={input,output};$(id+'Error').textContent=''}catch(err){$(id+'Out').textContent='';$(id+'Error').textContent=err.message}};
}
rc6run('inverse',ThermalDecision.inverse,r=>{$('inverseOut').innerHTML=cards([['Área requerida',fmt(r.area_m2),'m²'],['Potencia',fmt(r.Q_kW),'kW'],['Salida caliente',fmt(r.hot_out_C),'°C'],['Efectividad',fmt(100*r.effectiveness),'%']])+table(['NTU','UA (W/K)'],[[fmt(r.ntu),fmt(r.UA_W_K)]])});
rc6run('pareto',ThermalDecision.optimize,r=>{$('paretoOut').innerHTML=r.best?cards([['Costo mínimo',cash(r.best.annual_cost_usd),'USD/año'],['Intervalo',r.best.days,'días'],['Disponibilidad',fmt(r.best.availability_pct),'%'],['Alternativas Pareto',r.pareto.length,'']])+table(['Días','USD/año','MWh/año perdidos','Disponibilidad %','U final'],r.pareto.map(v=>[v.days,fmt(v.annual_cost_usd),fmt(v.lost_MWh),fmt(v.availability_pct),fmt(v.end_U)])):'<p class="warn">No hay alternativas factibles.</p>';if(r.pareto.length)rc6plot('paretoPlot',r.pareto.slice().sort((a,b)=>a.lost_MWh-b.lost_MWh),'lost_MWh',['annual_cost_usd'])});
rc6run('simulator',ThermalDecision.simulate,r=>{const last=r.rows.at(-1);$('simulatorOut').innerHTML=cards([['U verdadero final',fmt(last.true_U),'W/m²K'],['U medido final',last.sensor_U===null?'No válido':fmt(last.sensor_U),'W/m²K'],['Alertas',r.warning_count,'registros'],['Limpiezas',r.rows.filter(v=>v.cleaning).length,'']]);rc6plot('simulatorPlot',r.rows,'hour',['true_U','sensor_U'])});

const diagnosticNames={instrument_or_balance:'Inconsistencia instrumental o energética',operating_change:'Cambio de régimen de caudal',accelerated_fouling_candidate:'Posible ensuciamiento acelerado',measurement_invalid:'Medición inválida'};
function clearDiagnostics(){delete state.diagnostics;$('diagnosticsError').textContent='';$('diagnosticsPlot').innerHTML='';invalidate('diagnostics','diagnosticsOut')}
$('simulator').addEventListener('input',clearDiagnostics);
$('simulator').addEventListener('submit',clearDiagnostics);
$('diagnostics').addEventListener('input',clearDiagnostics);
$('diagnostics').onsubmit=e=>{e.preventDefault();clearDiagnostics();try{
 if(!state.simulator)throw Error('Calcula primero un escenario en el simulador.');
 const options=values('diagnostics'),output=ThermalDiagnostics.assess(state.simulator.output.rows,options);
 state.diagnostics={options,simulation_input:state.simulator.input,output};
 $('diagnosticsOut').innerHTML=cards([['Alertas de balance',output.counts.instrument_or_balance,'registros'],['Cambios operativos',output.counts.operating_change,'registros'],['Ensuciamiento acelerado',output.counts.accelerated_fouling_candidate,'registros'],['Mediciones inválidas',output.counts.measurement_invalid,'registros']])+table(['Hipótesis de diagnóstico','Primera alerta (h)'],output.events.map(e=>[diagnosticNames[e.flag],e.first_index]))+'<p>Las alertas pueden coexistir; se requiere confirmación instrumental y operacional independiente.</p>';
 rc6plot('diagnosticsPlot',output.results,'index',['cusum_positive','cusum_negative']);
 }catch(e){$('diagnosticsError').textContent=e.message;$('diagnosticsOut').textContent=''}};
$('diagnosticBenchmark').onclick=()=>{clearDiagnostics();try{
 const output=ThermalDiagnostics.benchmark();state.diagnostics={source:'four deterministic synthetic smoke scenarios',output};
 $('diagnosticsOut').innerHTML=table(['Escenario','Alerta esperada','Primera alerta (h)','Retardo desde inicio evaluable (h)','Alertas previas'],output.map(r=>[r.name,diagnosticNames[r.expected]||'Ninguna',r.first_index??'—',r.delay_h??'—',r.pre_event_alerts]))+'<p>Cuatro casos sintéticos deterministas; no constituyen estimaciones de sensibilidad o especificidad industrial.</p>';
 }catch(e){$('diagnosticsError').textContent=e.message}};

function clearDrift(){delete state.drift;$('driftError').textContent='';invalidate('drift','driftOut')}
$('historyFile').addEventListener('change',clearDrift);
$('historyScheduled').addEventListener('change',clearDrift);
$('historyForm').addEventListener('submit',clearDrift);
$('historyExample').addEventListener('click',clearDrift);
$('driftForm').addEventListener('input',clearDrift);
$('driftForm').onsubmit=e=>{e.preventDefault();clearDrift();try{
 if(!state.history)throw Error('Analiza primero un historial CSV.');
 const n=values('driftForm').window;
 if(!Number.isInteger(n)||n<30||n>2160)throw Error('Ventana inválida.');
 const records=state.history.monitorRows.slice(-n),output=ThermalDrift.monitor(window.THERMAL_DRIFT_REFERENCE,records);
 state.drift={requested_window:n,output};
 $('driftOut').innerHTML=cards([['Registros válidos',output.n,''],['Variables revisadas',output.results.length,''],['PSI elevado',output.results.filter(r=>r.status==='review').length,''],['Excluidos por calidad',state.history.n_rows-state.history.monitorRows.length,'']])+table(['Variable','PSI','Fuera de rango (%)','Estado'],output.results.map(r=>[r.feature,fmt(r.psi,4),fmt(100*r.reference_outside_fraction),r.status==='review'?'Revisar':r.status==='watch'?'Seguimiento':'Reducido']))+'<p>Comparación descriptiva; ciclos, autocorrelación y calidad pueden afectar la interpretación.</p>';
 }catch(e){$('driftError').textContent=e.message;$('driftOut').textContent=''}};
