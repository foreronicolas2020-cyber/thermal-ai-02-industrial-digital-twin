"""Calibrated screening and forecast bounds; synthetic reference domain only."""
import json
from functools import lru_cache
import numpy as np
from .engine import ROOT, UC, RINF, duty, optimize

@lru_cache(maxsize=1)
def calibration():
    return json.loads((ROOT/'models/assurance.json').read_text())

def ood(features):
    c=calibration()['ood']; keys=c['keys']; x=np.array([features[k] for k in keys]); z=np.abs((x-c['median'])/c['scale']); score=float(z.max()); flags=[k for k,v in zip(keys,z) if v>c['threshold']]
    # Estimate recent kinetics over 72 h, allowing for sensor noise and model lag.
    r=features['Rf_ewm']; old=features['Rf_ewm_lag72']; ratio=(RINF-r)/(RINF-old) if RINF-old>1e-5 else -1
    k=float(-np.log(ratio)/72) if ratio>0 else None
    kinetic_flag=k is None or not .00048<=k<=.00112
    if kinetic_flag: flags.append('observed_fouling_kinetics')
    return {'kinetic_estimate_h_inv':k,'flag':bool(flags),'score':score,'threshold':c['threshold'],'features':flags,'method':'robust marginal maximum; not a guarantee of in-domain operation'}

def add_bounds(out,features):
    domain=ood(features)
    for r in out:
        mode=r['mode']; q=calibration()['intervals'][mode][str(r['horizon_h'])]; u=r['predicted_U']; r['ood']=domain; r['usable_for_decision']=not domain['flag'] and not r['clipped']
        r['interval_95']=None if domain['flag'] else [max(0.,u-q),min(UC,u+q)]
        r['interval_status']='unavailable_out_of_domain' if domain['flag'] else 'nominal_synthetic_validation_95_not_validated_under_shift'
        # Additional scenario envelope, not a probability interval: plausible kinetic shifts and initial-state uncertainty.
        if mode=='hybrid_no_cleaning' and not domain['flag']:
            h=r['horizon_h']; current=features['U_ewm']; delta=max(4.,1.96*features['U_est_W_m2K_std']); low_u=max(1.,current-delta); high_u=min(UC,current+delta);
            def project(u,k):
                rr=np.clip(1/u-1/UC,0,RINF); return float(1/(1/UC+RINF-(RINF-rr)*np.exp(-k*h)))
            r['scenario_envelope']=[min(r['interval_95'][0],project(low_u,.0025)),max(r['interval_95'][1],project(high_u,.0002))]
            q_shift=calibration().get('shift_calibration',{}).get(str(h),{}).get('half_width')
            r['shift_empirical_interval']=None if q_shift is None else [max(0.,u-q_shift),min(UC,u+q_shift)]
            e=r['scenario_envelope']; si=r['shift_empirical_interval'] or e; r['screening_envelope']=[min(e[0],si[0]),max(e[1],si[1])]
        else: r['scenario_envelope']=None; r['shift_empirical_interval']=None; r['screening_envelope']=None
    return out

def integrated(state,price=.06,cost=3000.,limit=450.):
    nominal=optimize(price,cost,.0008,limit)
    alarms=state.get('anomaly') or {}; alarms=alarms.get('alarms',{})
    f=state.get('forecast')
    if state['sensor']['quality_warning'] or any(alarms.values()) or not f or any(r['ood']['flag'] or not r.get('usable_for_decision',True) or r['scenario_envelope'] is None for r in f):
        return {'action':'inspect_before_optimization','recommended_days':None,'nominal':nominal,'reason':'Alarm, missing forecast, or out-of-domain inputs; verify instrumentation and process before scheduling'}
    if any(r['mode']!='hybrid_no_cleaning' for r in f):
        return {'action':'inspect_before_optimization','recommended_days':None,'nominal':nominal,'reason':'A no-cleaning counterfactual is required'}
    # Daily linear interpolation of lower forecast bounds, not a continuous guarantee.
    t=np.arange(0,15); lo=np.interp(t,[0,1,7,14],[min(state['U_ewm'],state['U_nominal_95_interval'][0])]+[min(r['scenario_envelope'][0],(r.get('shift_empirical_interval') or r['scenario_envelope'])[0]) for r in f]); lo=np.minimum.accumulate(lo)
    if lo[0]<limit: return {'action':'review_immediate_cleaning','recommended_days':0,'nominal':nominal,'reason':'Current conservative thermal estimate below limit'}
    bad=np.flatnonzero(lo<limit); safe=int(bad[0]-1) if len(bad) else 14
    # Compare costs on the same 14-day horizon: clean once at candidate day or defer.
    mh,mc,hi,ci=state['measurements'][:4]; q0=duty(0,mh,mc,hi,ci)
    hours=np.arange(336); baseline=np.interp(hours/24,t,lo)
    candidates=[]
    for day in range(safe+1):
        j=day*24; u=baseline.copy(); downtime=min(8,336-j)
        if day<14:
            rr=max(0,1/lo[day]-1/UC)*.1
            idx=np.arange(max(0,336-j-downtime)); u[j+downtime:]=1/(1/UC+RINF-(RINF-rr)*np.exp(-.0025*idx))
        operating=np.ones(336,dtype=bool); operating[j:j+downtime]=False
        if np.any(u[operating]<limit): continue
        e=float(np.sum(np.maximum(0,q0-duty(1/np.maximum(u[operating],1e-6)-1/UC,mh,mc,hi,ci))))
        candidates.append({'days':day,'energy_loss_kWh':e,'total_cost_usd':float(price*e+(cost if day<14 else 0)), 'cleaning_in_horizon':day<14})
    if not candidates: return {'action':'inspect_before_optimization','recommended_days':None,'nominal':nominal,'reason':'No feasible 14-day policy under scenario envelope'}
    best=min(candidates,key=lambda x:x['total_cost_usd'])
    return {'action':'review_cleaning_schedule' if best['cleaning_in_horizon'] else 'review_deferral','recommended_days':best['days'],'safe_days_screening':safe,'nominal':nominal,'candidates':candidates,'reason':'14-day cost comparison, ML no-cleaning scenario envelope, physical post-cleaning model, human approval required'}
