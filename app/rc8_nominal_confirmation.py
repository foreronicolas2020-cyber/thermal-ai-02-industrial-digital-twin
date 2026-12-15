"""RC8.6D locked nominal non-inferiority supplement for the RC8.6C pipeline."""
from statistics import NormalDist
import math
import numpy as np
from .rc8_diagnosis import candidates,probabilities,metrics
from .rc8_temporal import feature_views,fit_calibration,apply_policy
from .rc8_robust_diagnosis import (campaigns,make_dataset,window_view,baseline,paired_ci,
                                  robust_calibration,robust_thresholds,evaluate)
# Pilot from 750 paired nominal records of RC8.6C artifact at e0b110e...
PILOT_N=750
PILOT_VARIANCE=.0712134232077123
MARGIN=.02
ALPHA=.005 # one-sided tail of original two-sided 99% interval
POWER=.90
INFLATION=1.20
BATCH=500
SEEDS=tuple(range(110000,110007))
ROBUST_CHOICES=('raw','isotonic','isotonic','isotonic','sigmoid','isotonic','sigmoid')
ROBUST_THRESHOLDS=(.35,.5,.15,.30,.30,.45,.65)
BASE_CHOICES=('isotonic','isotonic','isotonic','sigmoid','sigmoid','sigmoid','isotonic')
BASE_THRESHOLDS=(.5,.5,.4,.25,.4,.25,.55)


def plan(variance=PILOT_VARIANCE,margin=MARGIN):
    if not math.isfinite(variance) or variance<=0 or not 0<margin<1:raise ValueError('invalid planning assumptions')
    z=NormalDist().inv_cdf(1-ALPHA)+NormalDist().inv_cdf(POWER)
    n=math.ceil(variance*z*z/margin**2)
    return dict(pilot_n=PILOT_N,variance=variance,margin=margin,alpha_one_sided=ALPHA,power=POWER,
                assumed_delta=0.,asymptotic_n=n,inflation=INFLATION,batch=BATCH,planned_n=math.ceil(n*INFLATION/BATCH)*BATCH)


def paired_influence(y,a,b):
    """First-order paired influence values for difference in macro F1."""
    y,a,b=map(lambda x:np.asarray(x,bool),(y,a,b))
    if y.shape!=a.shape or y.shape!=b.shape or y.ndim!=2:raise ValueError('shape mismatch')
    def influence(z):
        t=2*(y&z);q=y.astype(int)+z.astype(int);T=t.mean(0);Q=q.mean(0)
        if np.any(Q==0):raise ValueError('zero F1 denominator in pilot')
        return ((t-T)/Q-T*(q-Q)/Q**2).mean(1)
    return influence(b)-influence(a)


def frozen():
    """Rebuild original RC8.6C winner and policy on original development seeds only.
    Confirm mapping choices and thresholds match the audited recorded policy.
    """
    tr,ca,po=[make_dataset(k,150) for k in ('train','calibration','policy')]
    model=candidates()['gradient_boosting'];model.fit(window_view(tr['x'],'long'),tr['y'])
    cal=fit_calibration(ca['y'],probabilities(model,window_view(ca['x'],'long')))
    pp=probabilities(model,window_view(po['x'],'long'))
    choices,_=robust_calibration(cal,po['y'],pp,po['group'])
    threshold=robust_thresholds(po['y'],apply_policy(cal,pp,choices),po['group'])
    if tuple(choices)!=ROBUST_CHOICES or not np.allclose(threshold,ROBUST_THRESHOLDS,atol=1e-12,rtol=0):raise RuntimeError('RC8.6C policy not reproduced')
    bm,bc,bchoices,bt=baseline()
    if tuple(bchoices)!=BASE_CHOICES or not np.allclose(bt,BASE_THRESHOLDS,atol=1e-12,rtol=0):raise RuntimeError('RC8.6B policy not reproduced')
    return (bm,bc,bchoices,bt),(model,cal,choices,threshold)


def predict(fit,full,baseline=False):
    m,c,choice,t=fit;x=full if baseline else window_view(full,'long')
    raw=probabilities(m,x)
    return raw,apply_policy(c,raw,choice),np.asarray(t)


def confirm(fits):
    assert plan()['planned_n']==len(SEEDS)*BATCH
    xs=[];ys=[];ids=[]
    for seed in SEEDS:
        x,a,y=campaigns(seed,BATCH,1.,1.);_,h=feature_views(x,a)
        xs.append(h);ys.append(y);ids.extend(f'{seed}:{i}' for i in range(BATCH))
    full=np.concatenate(xs);y=np.concatenate(ys)
    _,b,bt=predict(fits[0],full,True);_,c,ct=predict(fits[1],full)
    pair=paired_ci(y,b>=bt,c>=ct,reps=4000,seed=110999)
    base=evaluate(y,b,bt);robust=evaluate(y,c,ct)
    variance=float(np.var(paired_influence(y,b>=bt,c>=ct),ddof=1))
    return dict(scope='Locked supplemental nominal confirmation; no retuning, no pooling with pilot or shifted tests',
                plan=plan(),seeds=SEEDS,n=len(y),paired=pair,observed_influence_variance=variance,
                baseline=base,robust=robust,baseline_thresholds=bt.tolist(),robust_thresholds=ct.tolist(),
                noninferiority=bool(pair['interval99'][0]>=-MARGIN),
                brier_gate=bool(robust['mean_brier']<=base['mean_brier']+.01),
                records=[dict(campaign_id=i,labels=v.astype(int).tolist(),baseline_probability=p.tolist(),robust_probability=q.tolist()) for i,v,p,q in zip(ids,y,b,c)])
