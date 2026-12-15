"""Independent synthetic trajectories for frozen deployed-model evaluation."""
import numpy as np
import pandas as pd
from .engine import FEATURES, HORIZONS, forecast, physics
from .history import history_features
from .rc8_physics import resistance, exchanger
from .rc8_instrumentation import observe

def campaign(seed, severity=0., n=600):
    if not 0<=severity<=1 or n<410:
        raise ValueError("Invalid severity or campaign length")
    rng=np.random.default_rng(seed)
    t=np.arange(n)
    k=.0008*(1+4*severity)*rng.uniform(.9,1.1)
    rf=resistance(.00002,.0012,k,t)
    mh=(8+.3*np.sin(t/24))*1/np.sqrt(1+3*severity)
    mc=10+.4*np.cos(t/48)
    hi=90+np.sin(t/24)
    ci=25+.5*np.cos(t/48)
    physical=exchanger(1/(1/650+rf),mh,mc,hi,ci)
    truth=np.column_stack([physical["hot_out_C"],physical["cold_out_C"],mh,mc])
    measured=observe(truth,t,seed+1,bias=(2*severity,-severity,.5*severity,0),
                     fault_mask=(True,True,True,False))["measured"]
    rows=pd.DataFrame(dict(timestamp=pd.date_range("2026-01-01",periods=n,freq="h",tz="UTC"),
        m_hot_kg_s=measured[:,2],m_cold_kg_s=measured[:,3],
        T_hot_in_C=hi,T_cold_in_C=ci,T_hot_out_C=measured[:,0],
        T_cold_out_C=measured[:,1],cleaning_event=t==0))
    return rows,physical["U"]

def score(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=1 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected paired finite vectors")
    if not len(y):
        return dict(n=0,rmse=None,mae=None,bias=None,r2=None)
    e=p-y
    den=np.sum((y-y.mean())**2)
    return dict(n=len(y),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
                bias=float(e.mean()),r2=float(1-np.sum(e**2)/den) if den>0 else None)

def evaluate(seed,severity,n=600):
    rows,truth=campaign(seed,severity,n)
    origins=list(range(72,n-max(HORIZONS),24))
    records=[]
    try:
        d=history_features(rows.iloc[:origins[-1]+1].to_dict("records"))
    except ValueError as exc:
        return [dict(seed=seed,severity=severity,horizon=h,hour=j,truth=float(truth[j+h]),reason="invalid_history",detail=str(exc)) for j in origins for h in HORIZONS]
    for j in origins:
        a=d.iloc[j]
        x=a[FEATURES].astype(float).to_dict()
        reason=None
        predictions={}
        if (d.balance_z.iloc[j-72:j+1].abs()>3).mean()>.05:
            reason="recent_balance_warning"
        else:
            try:
                predictions={v["horizon_h"]:v for v in forecast(x,False)}
            except ValueError:
                reason="forecast_rejected"
        for h in HORIZONS:
            row=dict(seed=seed,severity=severity,horizon=h,hour=j,truth=float(truth[j+h]),
                     persistence=float(a.U_ewm),physics=float(physics(d.iloc[[j]],h,False)[0]))
            f=predictions.get(h)
            if reason or not f or not f["usable_for_decision"]:
                row["reason"]=reason or "ood_or_clipped"
            else:
                row["hybrid"]=f["predicted_U"]
                interval=f["interval_95"]
                row["covered"]=bool(interval[0]<=row["truth"]<=interval[1])
            records.append(row)
    return records

def aggregate(records):
    out=[]
    for s,h in sorted({(r["severity"],r["horizon"]) for r in records}):
        a=[r for r in records if (r["severity"],r["horizon"])==(s,h)]
        accepted=[r for r in a if "hybrid" in r]
        y=[r["truth"] for r in accepted]
        out.append(dict(severity=s,horizon=h,origins=len(a),accepted=len(accepted),
            rejection_rate=1-len(accepted)/len(a),
            coverage=float(np.mean([r["covered"] for r in accepted])) if accepted else None,
            models={m:score(y,[r[m] for r in accepted]) for m in ("physics","persistence","hybrid")}))
    return out
