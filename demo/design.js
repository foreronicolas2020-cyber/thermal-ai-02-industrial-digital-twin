/* Independent configurable water-like heat exchanger calculator. No ML extrapolation. */
(function(root){
'use strict';
function calculate(p){
 const {area,u,cpH,cpC,mh,mc,hi,ci,rhoH,rhoC,muH,muC,dH,dC,lH,lC,rough,minorH,minorC,eta,price,hours}=p;
 if(Object.values(p).some(v=>!Number.isFinite(v))||[area,u,cpH,cpC,mh,mc,rhoH,rhoC,muH,muC,dH,dC,lH,lC,eta].some(v=>v<=0)||hi<=ci||eta>1||rough<0||rough>=Math.min(dH,dC)||minorH<0||minorC<0||price<0||hours<0||hours>8760)throw Error('Parámetros físicos fuera de rango.');
 const ch=mh*cpH,cc=mc*cpC,cm=Math.min(ch,cc),cr=cm/Math.max(ch,cc),ntu=u*area/cm;
 const effectiveness=Math.abs(1-cr)<1e-8?ntu/(1+ntu):-Math.expm1(-ntu*(1-cr))/(1-cr*Math.exp(-ntu*(1-cr)));
 const q=effectiveness*cm*(hi-ci);
 function side(m,rho,mu,d,l,minor){
   const v=4*m/(rho*Math.PI*d*d),re=rho*v*d/mu;
   const f=re<2300?64/re:0.25/Math.pow(Math.log10(rough/(3.7*d)+5.74/Math.pow(re,.9)),2);
   const dp=(f*l/d+minor)*rho*v*v/2,power=dp*m/rho/eta/1000;
   return {velocity_m_s:v,Re:re,Darcy_f:f,dp_Pa:dp,pump_kW:power,transition:re>=2300&&re<4000};
 }
 const hot=side(mh,rhoH,muH,dH,lH,minorH),cold=side(mc,rhoC,muC,dC,lC,minorC);
 const pump_kW=hot.pump_kW+cold.pump_kW;
 return {effectiveness,ntu,Q_kW:q/1000,hot_out_C:hi-q/ch,cold_out_C:ci+q/cc,hot,cold,pump_kW,annual_pump_kWh:pump_kW*hours,annual_pump_cost_usd:pump_kW*hours*price};
}
root.ThermalDesign={calculate};
})(typeof window==='undefined'?globalThis:window);
