"""Independent confirmation and paired audit of RC8.5B. Experimental only."""
from collections import Counter
import math
import numpy as np
from scipy.stats import beta
from .rc8_reliability import accepted, calibrate, LEVELS, MODES, SPLITS

CONFIRM_SEEDS=tuple(range(85000,85120))
FROZEN_MODELS={24:"hybrid",168:"hybrid",336:"physics"}
# RC8.5B push-run logged widths. Fixed before confirmatory evaluation.
FROZEN_WIDTHS={24:2.769079784371911,168:5.170283559038921,336:6.826272739747651}

def exact_interval(k,n,alpha=.05):
    """Two-sided Clopper-Pearson for independent campaign indicators."""
    if not 0<=k<=n or not 0<alpha<1: raise ValueError("Invalid binomial counts")
    if not n:return None
    return [0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),
            1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]

def campaign_stats(rows,model,width):
    groups={}
    for r in rows: groups.setdefault(r["seed"],[]).append(r)
    eligible=[accepted(a) for a in groups.values()]
    eligible=[a for a in eligible if a]
    covered=sum(all(abs(r[model]-r["truth"])<=width for r in a) for a in eligible) if width is not None else None
    n=len(eligible)
    return dict(campaigns=len(groups),accepted_campaigns=n,
        acceptance_interval=exact_interval(n,len(groups)),
        covered_campaigns=covered,coverage=covered/n if n and covered is not None else None,
        coverage_interval=exact_interval(covered,n) if covered is not None else None)

def paired(rows,model,width,old_width,hybrid_width):
    a=accepted(rows)
    if not a:return dict(n=0,old_covered=0,new_covered=0,hybrid_recalibrated_covered=0)
    if width is None or hybrid_width is None: raise ValueError("Missing calibration width")
    old=[max(0.,r["hybrid"]-old_width)<=r["truth"]<=min(650.,r["hybrid"]+old_width) for r in a]
    new=[abs(r[model]-r["truth"])<=width for r in a]
    fixed=[abs(r["hybrid"]-r["truth"])<=hybrid_width for r in a]
    return dict(n=len(a),old_covered=sum(old),new_covered=sum(new),hybrid_recalibrated_covered=sum(fixed),
        old_only=sum(x and not y for x,y in zip(old,new)),
        new_only=sum(y and not x for x,y in zip(old,new)),
        both=sum(x and y for x,y in zip(old,new)),neither=sum(not x and not y for x,y in zip(old,new)))

def audit(data,old_widths):
    models={int(h):m for h,m in data["models"].items()}
    widths={int(h):v["width"] for h,v in data["calibration"].items()}
    if models!=FROZEN_MODELS: raise ValueError("Model selection changed from frozen reference")
    if any(not math.isclose(widths[h],w,rel_tol=1e-8,abs_tol=1e-8) for h,w in FROZEN_WIDTHS.items()):
        raise ValueError("Calibration drift from frozen reference")
    hybrid=calibrate(data["calibration_records"],{h:"hybrid" for h in models})
    rows=data["test"]
    expected={(m,s,h,seed,j) for m,s in [("nominal",0.)]+[(m,s) for m in MODES[1:] for s in LEVELS]
              for h in models for seed in SPLITS["test"] for j in (72,96,120)}
    actual=[(r["mode"],r["severity"],r["horizon"],r["seed"],r["hour"]) for r in rows]
    if len(actual)!=len(expected) or set(actual)!=expected: raise ValueError("Missing or duplicate origins")
    result=[]
    for mode,s,h in sorted({k[:3] for k in expected}):
        a=[r for r in rows if (r["mode"],r["severity"],r["horizon"])==(mode,s,h)]
        b=accepted(a); reasons=Counter(r["reason"] for r in a if "reason" in r)
        if len(b)+sum(reasons.values())!=len(a): raise ValueError("Invalid disposition accounting")
        result.append(dict(mode=mode,severity=s,horizon=h,origins=len(a),accepted=len(b),
            reasons=dict(reasons),ood_flags=dict(Counter(flag for r in a if r.get("reason")=="ood" for flag in r.get("flags",[]))),
            campaign=campaign_stats(a,models[h],widths[h]),
            paired=paired(a,models[h],widths[h],old_widths[h],hybrid[h]["width"])))
    return result

def equivalent(a,b,rtol=1e-8,atol=1e-8,path="$"):
    """Compare every field; counts, booleans, strings and structure exact."""
    if type(a)!=type(b): raise ValueError(f"Type mismatch {path}")
    if isinstance(a,dict):
        if a.keys()!=b.keys(): raise ValueError(f"Key mismatch {path}")
        for k in a: equivalent(a[k],b[k],rtol,atol,f"{path}.{k}")
    elif isinstance(a,list):
        if len(a)!=len(b): raise ValueError(f"Length mismatch {path}")
        for i,(x,y) in enumerate(zip(a,b)): equivalent(x,y,rtol,atol,f"{path}[{i}]")
    elif isinstance(a,float):
        if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=rtol,abs_tol=atol):
            raise ValueError(f"Numerical mismatch {path}")
    elif a!=b: raise ValueError(f"Mismatch {path}")
