"""RC8.6C: domain-randomized diagnosis, locked independent confirmation."""
import numpy as np
from sklearn.metrics import f1_score
from .monte_carlo import sample_parameters
from .rc8_faults import FAULT_NAMES
from .rc8_physics import resistance, exchanger
from .rc8_diagnosis import candidates, probabilities, thresholds, metrics
from .rc8_temporal import (HOURS,SIGMA,SPLITS as OLD_SPLITS,dataset as old_dataset,
    feature_views,fit_calibration,choose_calibration,apply_policy,mapped,reliability,selective)

# Independent seeds from RC8.6B and earlier RC8 benchmarks.
SPLITS={k:tuple(range(start,start+count)) for k,start,count in
        [('train',101000,12),('validation',102000,4),('calibration',103000,4),
         ('policy',104000,4),('confirmation',105000,5)]}
REGIMES={'nominal':(1.,1.),'weak':(.5,1.),'noisy':(1.,2.),'joint':(.5,2.),'extreme':(.25,3.)}
DESIGN_REGIMES=tuple(REGIMES)[:-1] # extreme is outside development ranges
WINDOWS={'short':(6,24),'medium':(24,72),'long':(72,120),'all':(6,24,72,120)}
NONINFERIORITY=.02
BRIER_TOLERANCE=.01


def campaigns(seed,n,severity=None,noise=None):
    """Independent campaigns; random regime scales per trajectory in training.
    Severity/noise are never input features. No external plant data assumed.
    """
    rng=np.random.default_rng(np.random.SeedSequence([seed,31]))
    if (severity is None)!=(noise is None):raise ValueError('provide both scales or neither')
    if severity is not None and (not np.isfinite([severity,noise]).all() or severity<=0 or noise<=0):raise ValueError('invalid scales')
    s=rng.uniform(.35,1.15,(n,1)) if severity is None else np.full((n,1),severity)
    sigma=rng.uniform(.8,2.5,(n,1,1)) if noise is None else np.full((n,1,1),noise)
    u0,ri,k,_=sample_parameters(n,seed).T
    t=np.arange(HOURS)[None,:];age=rng.uniform(100,700,(n,1));phase=rng.uniform(0,2*np.pi,(n,4))
    mh0=8+.4*np.sin(t/18+phase[:,0:1]);mc0=10+.5*np.cos(t/22+phase[:,1:2])
    hi=90+2*np.sin(t/17+phase[:,2:3]);ci=25+1.2*np.cos(t/21+phase[:,3:4])
    y=rng.random((n,7))<.2;mag=rng.uniform(.2,1,(n,7))*y*s
    onset=rng.integers(24,81,(n,7));a=mag[:,None,:]*(t[:,:,None]>=onset[:,None,:])
    mh=mh0/np.sqrt(1+3*a[:,:,0]);mc=mc0/np.sqrt(1+3*a[:,:,1])
    rf=resistance(0,ri[:,None],k[:,None],age+t+4*mag[:,2:3]*np.maximum(t-onset[:,2:3],0))
    f=exchanger(1/(1/u0[:,None]+rf),mh,mc,hi,ci)
    truth=np.stack([f['hot_out_C'],f['cold_out_C'],mh,mc],axis=-1)
    measured=truth+a[:,:,3:]*rng.choice([-1.,1.],(n,1,4))*np.array([3.,3.,1.,1.])+rng.normal(0,1,truth.shape)*SIGMA*sigma
    x=np.concatenate([measured,np.stack([hi,ci,mh0,mc0],axis=-1)],axis=-1)
    if np.any(measured[:,:,2:]<=0):raise ValueError('invalid observed flows')
    return x,age[:,0],y


def window_view(full,name):
    """Select only predeclared existing causal feature blocks."""
    if name not in WINDOWS:raise ValueError('unknown window option')
    nbase=14;block=52
    a=np.asarray(full)
    if a.ndim!=2 or a.shape[1]!=nbase+4*block:raise ValueError('unexpected feature layout')
    return np.concatenate([a[:,:nbase]]+[a[:,nbase+i*block:nbase+(i+1)*block] for i,w in enumerate(WINDOWS['all']) if w in WINDOWS[name]],axis=1)


def make_dataset(split,n=150):
    parts=[];seeds=SPLITS[split]
    groups=('randomized',) if split=='train' else (tuple(REGIMES) if split=='confirmation' else DESIGN_REGIMES)
    # Each group has its own seed range: no repeated campaigns across groups/splits.
    for j,g in enumerate(groups):
        for seed in seeds:
            key=seed+100*j
            x,a,y=campaigns(key,n,*(REGIMES[g] if g!='randomized' else (None,None)))
            _,h=feature_views(x,a)
            parts.append((h,y,np.full(n,g),np.full(n,key)))
    return dict(x=np.concatenate([p[0] for p in parts]),y=np.concatenate([p[1] for p in parts]),
                group=np.concatenate([p[2] for p in parts]),seeds=np.concatenate([p[3] for p in parts]))


def robust_thresholds(y,p,group):
    """Select one threshold per label using mean and worst-group F1 equally."""
    masks=[group==g for g in sorted(set(group))]
    grid=np.linspace(.1,.9,17)
    def objective(j,t):
        scores=[f1_score(y[m,j],p[m,j]>=t,zero_division=0) for m in masks]
        return (.5*np.mean(scores)+.5*min(scores),-abs(t-.5))
    return np.array([max(grid,key=lambda t:objective(j,t)) for j in range(y.shape[1])])


def by_group_f1(d,p,t):
    return {g:float(f1_score(d['y'][d['group']==g],p[d['group']==g]>=t,average='macro',zero_division=0)) for g in sorted(set(d['group']))}


def robust_calibration(fitted,y,p,group):
    """Choose a single mapping per label using worst/mean policy Brier.
    No regime labels, severity, or noise estimates are needed at inference.
    """
    masks=[group==g for g in sorted(set(group))]
    scores={}
    for kind in ('raw','sigmoid','isotonic'):
        c=mapped(fitted,p,kind)
        b=np.array([np.mean((c[m]-y[m])**2,axis=0) for m in masks])
        scores[kind]=.5*b.mean(axis=0)+.5*b.max(axis=0)
    return [min(scores,key=lambda k:scores[k][j]) for j in range(y.shape[1])],{k:v.tolist() for k,v in scores.items()}


def paired_ci(y,a,b,reps=800,seed=9123):
    """One paired unit per independent campaign, 99% per-regime bootstrap CI.
    Five 99% intervals are a Bonferroni-style simultaneous 95% design
    (approximate bootstrap, not an exact coverage guarantee).
    """
    rng=np.random.default_rng(seed)
    at=(y&a).astype(int);ad=y.astype(int)+a.astype(int)
    bt=(y&b).astype(int);bd=y.astype(int)+b.astype(int)
    def macro(t,d):
        return np.divide(2*t,d,out=np.zeros_like(t,dtype=float),where=d>0).mean()
    def diff(i):return macro(bt[i].sum(0),bd[i].sum(0))-macro(at[i].sum(0),ad[i].sum(0))
    vals=[diff(rng.integers(0,len(y),len(y))) for _ in range(reps)]
    return dict(delta=float(diff(np.arange(len(y)))),interval99=np.quantile(vals,[.005,.995]).tolist(),reps=reps)


def baseline():
    """Reconstruct the RC8.6B selected temporal pipeline with its original data/policy.
    No old test/stress data used to refit, select thresholds or calibrate.
    """
    tr,ca,po=[old_dataset(OLD_SPLITS[k],150) for k in ('train','calibration','policy')]
    m=candidates()['gradient_boosting'];m.fit(tr['temporal'],tr['labels'])
    cal=fit_calibration(ca['labels'],probabilities(m,ca['temporal']))
    p=probabilities(m,po['temporal']);choice,_=choose_calibration(cal,po['labels'],p)
    t=thresholds(po['labels'],apply_policy(cal,p,choice))
    return m,cal,choice,t


def evaluate(y,p,t):
    rel=reliability(y,p)
    return dict(metrics=metrics(y,p,t),reliability=rel,mean_brier=float(np.mean([r['brier'] for r in rel])),
                mean_ece=float(np.mean([r['ece'] for r in rel])),abstention=[selective(y,p,t,v) for v in (0.,.05,.1,.2,.3)])


def confirmation_records(d,baseline_p,raw_p,robust_p):
    """Auditable paired probabilities and labels; stable per-campaign IDs."""
    seen={};rows=[]
    for i,seed in enumerate(d['seeds']):
        seed=int(seed);index=seen.get(seed,0);seen[seed]=index+1
        rows.append(dict(campaign_id=f'{seed}:{index}',regime=str(d['group'][i]),labels=d['y'][i].astype(int).tolist(),
                         baseline_probability=baseline_p[i].tolist(),raw_probability=raw_p[i].tolist(),robust_probability=robust_p[i].tolist()))
    return rows


def run(n=150):
    tr,va,ca,po,te=[make_dataset(k,n) for k in SPLITS]
    all_data=(tr,va,ca,po,te)
    assert len(set().union(*(set(d['seeds']) for d in all_data)))==sum(len(set(d['seeds'])) for d in all_data)
    assert not set().union(*(set(d['seeds']) for d in all_data))&set().union(*map(set,OLD_SPLITS.values()))
    ranking=[];best=None;best_score=(-1.,-1.)
    for w in WINDOWS:
        for name,m in candidates().items():
            m.fit(window_view(tr['x'],w),tr['y'])
            p=probabilities(m,window_view(va['x'],w));t=robust_thresholds(va['y'],p,va['group'])
            gs=by_group_f1(va,p,t);score=(min(gs.values()),float(np.mean(list(gs.values()))))
            ranking.append(dict(window=w,model=name,validation=gs,worst_f1=score[0],mean_f1=score[1]))
            if score>best_score:best=(w,name,m);best_score=score
    w,name,m=best
    cal=fit_calibration(ca['y'],probabilities(m,window_view(ca['x'],w)))
    p=probabilities(m,window_view(po['x'],w));choices,cal_scores=robust_calibration(cal,po['y'],p,po['group'])
    raw_t=robust_thresholds(po['y'],p,po['group']);t=robust_thresholds(po['y'],apply_policy(cal,p,choices),po['group'])
    bm,bcal,bchoices,bt=baseline()
    # Everything above is frozen before processing confirmation predictions.
    raw=probabilities(m,window_view(te['x'],w));c=apply_policy(cal,raw,choices)
    b=apply_policy(bcal,probabilities(bm,te['x']),bchoices)
    results={}
    for g in REGIMES:
        idx=te['group']==g;y=te['y'][idx]
        base=evaluate(y,b[idx],bt);robust=evaluate(y,c[idx],t);raw_eval=evaluate(y,raw[idx],raw_t)
        pair=paired_ci(y,b[idx]>=bt,c[idx]>=t)
        results[g]=dict(baseline=base,robust=robust,raw=raw_eval,paired=pair,
            noninferiority=bool(pair['interval99'][0]>=-NONINFERIORITY),
            brier_gate=bool(robust['mean_brier']<=base['mean_brier']+BRIER_TOLERANCE))
    # Factorial baseline analysis: descriptive controlled distributions, independent samples.
    f={g:results[g]['baseline']['metrics']['macro_f1'] for g in DESIGN_REGIMES}
    attribution=dict(weak_minus_nominal=f['weak']-f['nominal'],noisy_minus_nominal=f['noisy']-f['nominal'],
                     joint_minus_nominal=f['joint']-f['nominal'],interaction=f['joint']-f['weak']-f['noisy']+f['nominal'])
    return dict(scope='Experimental synthetic independent confirmation; no deployment',regimes=REGIMES,
        seed_sets={k:sorted(set(map(int,d['seeds']))) for k,d in zip(SPLITS,all_data)},counts={k:len(d['y']) for k,d in zip(SPLITS,all_data)},
        winner=dict(window=w,model=name),validation_ranking=ranking,policy=dict(choices=choices,calibration_scores=cal_scores,raw_thresholds=raw_t.tolist(),thresholds=t.tolist()),
        baseline_policy=dict(choices=bchoices,thresholds=bt.tolist()),baseline_attribution=attribution,confirmation=results,
        confirmation_records=confirmation_records(te,b,raw,c),
        promotion_gate=dict(noninferiority_margin=NONINFERIORITY,brier_tolerance=BRIER_TOLERANCE,passed=all(v['noninferiority'] and v['brier_gate'] for v in results.values())))
