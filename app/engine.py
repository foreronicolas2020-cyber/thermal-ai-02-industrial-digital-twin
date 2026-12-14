import numpy as np
import pandas as pd
from pathlib import Path
import json, joblib
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
FEATURES=json.loads((ROOT/'models/schema.json').read_text())['features']
HORIZONS=(24,168,336)
UC=650.; A=80.; RINF=.0012; CP=4180.
def duty(r,mh=8,mc=10,hi=90,ci=25):
    cm=min(mh,mc)*CP; cr=min(mh,mc)/max(mh,mc); n=A/(1/UC+r)/cm
    e=n/(1+n) if abs(1-cr)<1e-8 else -np.expm1(-n*(1-cr))/(1-cr*np.exp(-n*(1-cr)))
    return e*cm*(hi-ci)/1000

def sensor(mh,mc,hi,ci,ho,co):
    if not (mh>0 and mc>0 and hi>ci and hi>ho>ci and hi>co>ci): raise ValueError('Invalid terminal temperatures or flow')
    ch,cc=mh*CP,mc*CP; cm=min(ch,cc); cr=cm/max(ch,cc)
    qh=ch*(hi-ho); qc=cc*(co-ci); vh=2*(ch*.15)**2; vc=2*(cc*.15)**2
    q=(qh/vh+qc/vc)/(1/vh+1/vc); e=q/(cm*(hi-ci))
    if not 0<e<1: raise ValueError('Effectiveness outside (0,1)')
    n=e/(1-e) if abs(1-cr)<1e-8 else np.log1p(e*(1-cr)/(1-e))/(1-cr)
    u=float(n*cm/A); z=float((qh-qc)/np.sqrt(vh+vc))
    return dict(U=u,Rf=1/u-1/UC,Q_kW=q/1000,Q_loss_kW=float(duty(0,mh,mc,hi,ci)-q/1000),health_pct=100*u/UC,balance_z=z,quality_warning=abs(z)>3 or u>UC+1e-8)

def physics(a,h,scheduled=True):
    r=np.clip(a.Rf_ewm.to_numpy(),0,RINF); age=a.age_h.to_numpy()
    if not scheduled: return 1/(1/UC+RINF-(RINF-r)*(1-.0008)**h)
    for j in range(1,h+1):
        r=RINF-(RINF-r)*(1-.0008)
        if scheduled: r=np.where((age+j)%1800==0,r*.1,r)
    return 1/(1/UC+r)

@lru_cache(maxsize=1)
def bundle(): return joblib.load(ROOT/'models/bundle.joblib')

def forecast(features,scheduled):
    if set(features)!=set(FEATURES): raise ValueError('Exactly 46 named features required')
    a=pd.DataFrame([features],columns=FEATURES)
    if not np.isfinite(a.to_numpy()).all(): raise ValueError('Nonfinite features')
    age=features['age_h']; u=features['U_ewm']; r=features['Rf_ewm']
    if age<72 or age!=int(age) or not 0<u<=700 or abs(r-(1/u-1/UC))>1e-8: raise ValueError('Invalid age or inconsistent thermal state')
    if any(abs(v)>1e8 for v in features.values()): raise ValueError('Feature outside numerical safety bounds')
    measurements=[features[k] for k in FEATURES[:6]]
    if not all(.001<=v<=100 for v in measurements[:2]) or not all(0<=v<=150 for v in measurements[2:]): raise ValueError('Measurements outside supported range')
    current=sensor(*measurements)
    if current['quality_warning']: raise ValueError('Current measurement quality warning')
    if abs(features['health_ewm_pct']-100*u/UC)>1e-5: raise ValueError('Inconsistent health index')
    if features['U_est_W_m2K_std']<0 or any(v<0 for k,v in features.items() if '_std' in k): raise ValueError('Negative uncertainty or standard deviation')
    if scheduled and age>=1800: raise ValueError('Age exceeds training cleaning schedule')
    out=[]; b=bundle()
    for h in HORIZONS:
        p=float(physics(a,h,scheduled)[0]); raw=p+float(b['forecast' if scheduled else 'no_clean'][h].predict(a)[0])
        if not np.isfinite(raw): raise ValueError('Nonfinite prediction')
        out.append(dict(horizon_h=h,physics_U=p,predicted_U=float(np.clip(raw,1e-6,UC)),clipped=not 0<raw<=UC,mode='hybrid_nominal_schedule' if scheduled else 'hybrid_no_cleaning'))
    from .assurance import add_bounds
    return add_bounds(out,features)

def anomaly(s,age):
    b=bundle(); profile=b['profile']; age=int(age)
    if age not in profile: raise ValueError('Age outside reference profile')
    residual=s['U']-profile[age]; thresholds=b['thresholds']; scores={'Balance':abs(s['balance_z']),'Thermal residual':abs(residual)}
    return dict(expected_U=profile[age],thermal_residual=residual,scores=scores,alarms={k:v>thresholds[k] for k,v in scores.items()},thresholds={k:thresholds[k] for k in scores},note='Screening only; not root cause diagnosis')

def optimize(price,cost,k,limit):
    rows=[]; q0=duty(0)
    for days in range(7,121):
        h=days*24; a=np.exp(-k*h); r0=.1*RINF*(-np.expm1(-k*h))/(1-.1*a); r=RINF-(RINF-r0)*np.exp(-k*np.arange(1,h+1)); u=1/(1/UC+r[-1]); loss=np.sum(q0-duty(r))
        rows.append(dict(days=days,annual_cost=float((cost+price*loss)*8760/(h+8)),end_U=float(u),loss_kWh=float(loss),feasible=bool(u>=limit)))
    feasible=[x for x in rows if x['feasible']]; return dict(best=min(feasible,key=lambda x:x['annual_cost']) if feasible else None,baseline_75=rows[68],evaluated=len(rows),assumption='Nominal steady cycle, 90% cleaning recovery, 8h outage')
