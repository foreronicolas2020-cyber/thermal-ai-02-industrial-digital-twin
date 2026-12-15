"""Experimental campaign-separated reliability benchmark; no deployed changes."""
from collections import Counter
import math
import numpy as np
import pandas as pd
from .engine import FEATURES,HORIZONS,forecast,physics,sensor
from .history import history_features
from .rc8_physics import resistance,exchanger
from .rc8_instrumentation import observe
from .rc8_robustness import score

MODES=("nominal","restriction","kinetics","sensor","combined")
MODELS=("physics","persistence","hybrid")
SPLITS={"validation":tuple(range(82000,82012)),
        "calibration":tuple(range(83000,83040)),
        "test":tuple(range(84000,84024))}
LEVELS=(.025,.05,.1,.25,.5,1.)
WIDTH_FACTORS=(1.,1.25,1.5,2.,3.)
SCREEN_THRESHOLDS=(.25,.5,.75,1.,float("inf"))

def campaign(seed,mode,severity,n=480):
    if mode not in MODES or not 0<=severity<=1 or n<410:
        raise ValueError("Invalid campaign")
    rng=np.random.default_rng(seed)
    t=np.arange(n)
    a=severity if mode in ("restriction","combined") else 0.
    b=severity if mode in ("kinetics","combined") else 0.
    c=severity if mode in ("sensor","combined") else 0.
    k=.0008*(1+4*b)*rng.uniform(.9,1.1)
    rf=resistance(.00002,.0012,k,t)
    mh=(8+.3*np.sin(t/24))/np.sqrt(1+3*a)
    mc=10+.4*np.cos(t/48)
    hi=90+np.sin(t/24); ci=25+.5*np.cos(t/48)
    f=exchanger(1/(1/650+rf),mh,mc,hi,ci)
    x=np.column_stack([f["hot_out_C"],f["cold_out_C"],mh,mc])
    y=observe(x,t,seed+100000,bias=(2*c,-c,.5*c,0),fault_mask=(True,True,True,False))["measured"]
    rows=pd.DataFrame(dict(timestamp=pd.date_range("2026-01-01",periods=n,freq="h",tz="UTC"),
        m_hot_kg_s=y[:,2],m_cold_kg_s=y[:,3],T_hot_in_C=hi,T_cold_in_C=ci,
        T_hot_out_C=y[:,0],T_cold_out_C=y[:,1],cleaning_event=t==0))
    return rows,f["U"]

def evaluate(seed,mode,severity,n=480):
    rows,truth=campaign(seed,mode,severity,n)
    origins=range(72,n-max(HORIZONS),24)
    last=max(origins)
    # Stop at first invalid measurement; never reject earlier origins because of future data.
    valid=last+1
    for i,x in enumerate(rows.iloc[:valid][FEATURES[:6]].to_numpy()):
        try: sensor(*x)
        except ValueError:
            valid=i;break
    d=history_features(rows.iloc[:valid].to_dict("records")) if valid>=73 else None
    out=[]
    for j in origins:
        reason=None; preds={}; detail=None
        if d is None or j>=valid:
            reason="invalid_history"
        else:
            a=d.iloc[j]; x=a[FEATURES].astype(float).to_dict()
            if not np.isfinite(list(x.values())).all(): reason="nonfinite_features"
            elif sensor(*[x[k] for k in FEATURES[:6]])["quality_warning"]: reason="current_quality"
            elif (d.balance_z.iloc[j-72:j+1].abs()>3).mean()>.05: reason="recent_balance"
            else:
                try: preds={v["horizon_h"]:v for v in forecast(x,False)}
                except ValueError as e: reason="forecast_validation";detail=str(e)
        for h in HORIZONS:
            row=dict(seed=seed,mode=mode,severity=severity,horizon=h,hour=j,truth=float(truth[j+h]))
            f=preds.get(h)
            if reason: row.update(reason=reason,detail=detail)
            elif f["ood"]["flag"]: row.update(reason="ood",flags=f["ood"]["features"])
            elif f["clipped"]: row.update(reason="clipped")
            elif not f["usable_for_decision"]: row.update(reason="other_guard")
            else:
                row.update(hybrid=f["predicted_U"],physics=float(physics(d.iloc[[j]],h,False)[0]),
                    persistence=float(a.U_ewm),screen=float(f["ood"]["score"]/f["ood"]["threshold"]))
            out.append(row)
    return out

def accepted(rows):
    return [r for r in rows if "hybrid" in r]

def select_models(rows):
    result={}
    for h in HORIZONS:
        a=accepted([r for r in rows if r["horizon"]==h and r["mode"]=="nominal"])
        if not a: raise ValueError("No accepted validation origins")
        y=[r["truth"] for r in a]
        result[h]=min(MODELS,key=lambda m:score(y,[r[m] for r in a])["rmse"])
    return result

def conformal_width(errors,alpha=.05):
    """Finite-sample order statistic of independent campaign maxima; None if unsupported."""
    x=np.asarray(errors,float)
    if x.ndim!=1 or not np.isfinite(x).all() or np.any(x<0) or not 0<alpha<1:
        raise ValueError("Invalid calibration errors")
    rank=math.ceil((len(x)+1)*(1-alpha))
    return float(np.sort(x)[rank-1]) if rank<=len(x) else None

def calibrate(rows,models):
    result={}
    for h,m in models.items():
        a=accepted([r for r in rows if r["horizon"]==h and r["mode"]=="nominal"])
        groups={}
        for r in a:
            groups[r["seed"]]=max(groups.get(r["seed"],0.),abs(r[m]-r["truth"]))
        result[h]=dict(width=conformal_width(list(groups.values())),campaigns=len(groups),model=m)
    return result

def bootstrap(rows,model,width,reps=400,seed=90210):
    """Cluster bootstrap across seeds, retaining all origins in each sampled campaign."""
    groups={}
    for r in rows: groups.setdefault(r["seed"],[]).append(r)
    if len(groups)<2:return None
    keys=list(groups); rng=np.random.default_rng(seed); vals=[]
    for _ in range(reps):
        a=[r for i in rng.integers(0,len(keys),len(keys)) for r in groups[keys[i]]]
        b=accepted(a)
        vals.append((len(b)/len(a),np.mean([abs(r[model]-r["truth"])<=width for r in b]) if b and width is not None else np.nan))
    x=np.asarray(vals)
    return {k:[float(v) for v in np.quantile(x[np.isfinite(x[:,i]),i],[.025,.975])] if np.isfinite(x[:,i]).any() else None for i,k in enumerate(("acceptance","coverage"))}

def summarize(rows,models,calibration):
    result=[]
    for mode,s,h in sorted({(r["mode"],r["severity"],r["horizon"]) for r in rows}):
        a=[r for r in rows if (r["mode"],r["severity"],r["horizon"])==(mode,s,h)]
        b=accepted(a); m=models[h]; w=calibration[h]["width"]
        curve=[]
        for threshold in SCREEN_THRESHOLDS:
            c=[r for r in b if r["screen"]<=threshold]
            curve.append(dict(max_normalized_ood_score=threshold if np.isfinite(threshold) else None,
                acceptance=len(c)/len(a),coverage=float(np.mean([abs(r[m]-r["truth"])<=w for r in c])) if c and w is not None else None))
        result.append(dict(mode=mode,severity=s,horizon=h,origins=len(a),accepted=len(b),
            reasons=dict(Counter(r["reason"] for r in a if "reason" in r)),model=m,width=w,
            metrics=score([r["truth"] for r in b],[r[m] for r in b]),
            coverage=curve[-1]["coverage"],campaign_coverage=float(np.mean([all(abs(r[m]-r["truth"])<=w for r in b if r["seed"]==seed) for seed in {r["seed"] for r in b}])) if b and w is not None else None,
            bootstrap=bootstrap(a,m,w),curve=curve))
    return result
