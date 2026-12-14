"""Independent synthetic campaigns; no fitting or threshold adjustment on these data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.engine import *
from app.history import history_features
from app.assurance import ood
import argparse
parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int,default=15300); parser.add_argument('--output',default='audit'); args=parser.parse_args(); OUT=ROOT/args.output; OUT.mkdir(exist_ok=True,parents=True)
scenarios=[('nominal_new_seed',.0008,False,False),('slow_fouling',.0003,False,False),('fast_fouling',.002,False,False),('unplanned_cleaning',.0008,True,False),('sensor_fault',.0008,False,True),('combined_shift',.0017,True,True)]
allraw=[]; records=[]
for i,(name,k,clean,fault) in enumerate(scenarios):
 rng=np.random.default_rng(args.seed+i); n=1200; t=np.arange(n); mh=8+.4*np.sin(t/24*2*np.pi)+rng.normal(0,.12,n); mc=10+.5*np.sin(t/48*2*np.pi)+rng.normal(0,.12,n); hi=90+1.4*np.sin(t/24*2*np.pi)+rng.normal(0,.25,n); ci=25+.8*np.sin(t/72*2*np.pi)+rng.normal(0,.2,n)
 if name=='combined_shift': mh+=2; hi+=7
 r=0.00002; rr=[]; events=np.zeros(n,dtype=bool); events[0]=True
 if clean: events[[391,907]]=True
 for j in t:
  if j and events[j]: r*=.15
  elif j: r=RINF-(RINF-r)*np.exp(-k*(1+.12*np.sin(j/85)))
  rr.append(r)
 r=np.array(rr); q=np.array([duty(r[j],mh[j],mc[j],hi[j],ci[j]) for j in t])*1000; ho=hi-q/(mh*CP); co=ci+q/(mc*CP); temps=np.array([hi,ci,ho,co])+rng.normal(0,.15,(4,n)); labels=np.full(n,'normal',dtype=object)
 if fault:
  temps[2,220:340]+=1.8; labels[220:340]='temperature_bias'; mh[520:640]*=1.13; labels[520:640]='flow_bias'; temps[3,750:890]+=np.linspace(0,2.5,140); labels[750:890]='temperature_drift'
 raw=pd.DataFrame(dict(timestamp=pd.date_range('2026-02-01',periods=n,freq='h'),m_hot_kg_s=mh,m_cold_kg_s=mc,T_hot_in_C=temps[0],T_cold_in_C=temps[1],T_hot_out_C=temps[2],T_cold_out_C=temps[3],cleaning_event=events)); d=history_features(raw.to_dict('records')); truth=1/(1/UC+r)
 raw['U_truth']=truth;raw['fault']=labels;raw['scenario']=name;raw['kinetic_h_inv']=k;allraw.append(raw)
 for j in range(72,n-336,6):
  a=d.iloc[j]; x=a[FEATURES].to_dict(); actual_fault=labels[j]!='normal'; quality=abs(a.balance_z)>3 or a.U_raw>UC+1e-8; domain=ood(x) if np.isfinite(list(x.values())).all() else None
  rejected=quality or domain is None or domain['flag'] or (d.balance_z.iloc[j-72:j+1].abs()>3).mean()>.05
  predictions={}
  if not rejected:
   try: predictions={v["horizon_h"]:v for v in forecast(x,False)}
   except ValueError: rejected=True
  for h in HORIZONS:
   # No-cleaning scenario cannot be scored against a future that contains maintenance.
   future_clean=bool(events[j+1:j+h+1].any()); row=dict(scenario=name,horizon=h,hour=j,fault=labels[j],quality=quality,ood=None if domain is None else domain['flag'],rejected=rejected,future_cleaning=future_clean,truth=truth[j+h],pred=np.nan,covered=np.nan)
   if not rejected and not future_clean:
    try:
     f=predictions[h]; row['pred']=f['predicted_U']; row['covered']=float(f['interval_95'][0]<=truth[j+h]<=f['interval_95'][1]); row['envelope_covered']=float(f['scenario_envelope'][0]<=truth[j+h]<=f['scenario_envelope'][1]); row['shift_covered']=float(f['shift_empirical_interval'][0]<=truth[j+h]<=f['shift_empirical_interval'][1]) if f['shift_empirical_interval'] else np.nan
    except ValueError: row['rejected']=True
   records.append(row)
pd.concat(allraw).to_csv(OUT/'stress_datasets.csv',index=False); a=pd.DataFrame(records);a.to_csv(OUT/'stress_predictions.csv',index=False)
if 'shift_covered' not in a: a['shift_covered']=np.nan
a['sqerr']=(a.pred-a.truth)**2
m=a.groupby(['scenario','horizon']).agg(origins=('hour','size'),rejected=('rejected','mean'),ood=('ood','mean'),future_cleaning=('future_cleaning','mean'),scored=('pred','count'),mse=('sqerr','mean'),coverage=('covered','mean'),envelope_coverage=('envelope_covered','mean'),shift_coverage=('shift_covered','mean')).reset_index();m['rmse']=np.sqrt(m.pop('mse'));m.to_csv(OUT/'stress_metrics.csv',index=False);print(m.to_string(index=False))
