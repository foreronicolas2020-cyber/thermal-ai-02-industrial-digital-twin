"""Experimental causal campaign diagnosis; synthetic assumptions, no deployed changes."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from .monte_carlo import sample_parameters
from .rc8_faults import FAULT_NAMES
from .rc8_physics import resistance, exchanger
from .rc8_diagnosis import candidates, probabilities, thresholds, metrics

HOURS=120
SPLITS={"train":tuple(range(91000,91008)),"validation":tuple(range(92000,92004)),
        "calibration":tuple(range(93000,93004)),"policy":tuple(range(94000,94004)),
        "test":tuple(range(95000,95008)),"stress":tuple(range(96000,96008))}
SIGMA=np.array([.15,.15,.04,.05])


def campaigns(seed,n=150,stress=False):
    """One independent trajectory per row; all faults active by final observation.
    Known inlets and flow commands, unknown physical parameters, random onsets,
    independent sensor noise; stress halves fault amplitudes and doubles noise.
    """
    rng=np.random.default_rng(np.random.SeedSequence([seed,9]))
    u0,ri,k,_=sample_parameters(n,seed).T
    t=np.arange(HOURS)[None,:]; age=rng.uniform(100,700,(n,1))
    phase=rng.uniform(0,2*np.pi,(n,4))
    mh0=8+.4*np.sin(t/18+phase[:,0:1]); mc0=10+.5*np.cos(t/22+phase[:,1:2])
    hi=90+2*np.sin(t/17+phase[:,2:3]); ci=25+1.2*np.cos(t/21+phase[:,3:4])
    labels=rng.random((n,7))<.2
    amp=rng.uniform(.2,1,(n,7))*labels*(.5 if stress else 1.)
    onset=rng.integers(24,81,(n,7)); active=t[:,:,None]>=onset[:,None,:]
    a=amp[:,None,:]*active
    mh=mh0/np.sqrt(1+3*a[:,:,0]); mc=mc0/np.sqrt(1+3*a[:,:,1])
    effective_age=age+t+4*amp[:,2:3]*np.maximum(t-onset[:,2:3],0)
    rf=resistance(0,ri[:,None],k[:,None],effective_age)
    f=exchanger(1/(1/u0[:,None]+rf),mh,mc,hi,ci)
    truth=np.stack([f['hot_out_C'],f['cold_out_C'],mh,mc],axis=-1)
    signs=rng.choice([-1.,1.],(n,1,4))
    measured=truth+a[:,:,3:]*signs*np.array([3.,3.,1.,1.])+rng.normal(0,SIGMA*(2 if stress else 1),truth.shape)
    observations=np.concatenate([measured,np.stack([hi,ci,mh0,mc0],axis=-1)],axis=-1)
    return observations,age[:,0],labels


def feature_views(observations,initial_age,origin=None):
    """Identical endpoint for snapshot and history, no access after origin."""
    x=np.asarray(observations,float); age=np.asarray(initial_age,float)
    if x.ndim!=3 or x.shape[2]!=8 or age.shape!=(len(x),):raise ValueError('invalid shape')
    j=x.shape[1]-1 if origin is None else origin
    if not isinstance(j,(int,np.integer)) or not 0<=j<x.shape[1]:raise ValueError('invalid origin')
    x=x[:,:j+1]
    if not np.isfinite(x).all() or not np.isfinite(age).all() or np.any(age<0):raise ValueError('invalid prefix')
    ho,co,mh,mc,hi,ci,mh0,mc0=x.transpose(2,0,1)
    qh=4.18*mh*(hi-ho);qc=4.18*mc*(co-ci)
    z=np.concatenate([x,np.stack([qh,qc,qh-qc,mh-mh0,mc-mc0],axis=-1)],axis=-1)
    snapshot=np.column_stack([z[:,-1],age+j]); parts=[snapshot]
    for w in (6,24,72,120):
        if len(x[0])<w:raise ValueError('insufficient history')
        v=z[:,-w:]; t=np.arange(w)-(w-1)/2
        parts.extend([v.mean(axis=1),v.std(axis=1),np.einsum('ntf,t->nf',v,t)/(t@t),v[:,-1]-v[:,0]])
    return snapshot,np.concatenate(parts,axis=1)


def dataset(seeds,n=150,stress=False):
    s=[];h=[];y=[];g=[]
    for seed in seeds:
        x,a,b=campaigns(seed,n,stress); ss,hh=feature_views(x,a)
        s.append(ss);h.append(hh);y.append(b);g.append(np.full(n,seed))
    return dict(snapshot=np.concatenate(s),temporal=np.concatenate(h),labels=np.concatenate(y),groups=np.concatenate(g))


def reliability(y,p,bins=10):
    """Per-label Brier and equal-width ECE; empty bins omitted."""
    result=[]
    for j,name in enumerate(FAULT_NAMES):
        z=np.minimum((p[:,j]*bins).astype(int),bins-1)
        rows=[]
        for b in range(bins):
            mask=z==b
            if mask.any():rows.append(dict(n=int(mask.sum()),confidence=float(p[mask,j].mean()),frequency=float(y[mask,j].mean())))
        result.append(dict(name=name,brier=float(np.mean((p[:,j]-y[:,j])**2)),ece=sum(r['n']*abs(r['confidence']-r['frequency']) for r in rows)/len(y),bins=rows))
    return result


def logit(p):
    p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))


def fit_calibration(y,p):
    return {"sigmoid":[LogisticRegression().fit(logit(p[:,j:j+1]),y[:,j]) for j in range(y.shape[1])],
            "isotonic":[IsotonicRegression(out_of_bounds='clip').fit(p[:,j],y[:,j]) for j in range(y.shape[1])]}


def mapped(fitted,p,kind):
    if kind=='raw':return p.copy()
    if kind=='sigmoid':return np.column_stack([m.predict_proba(logit(p[:,j:j+1]))[:,1] for j,m in enumerate(fitted[kind])])
    return np.column_stack([m.predict(p[:,j]) for j,m in enumerate(fitted[kind])])


def choose_calibration(fitted,y,p):
    scores={k:np.mean((mapped(fitted,p,k)-y)**2,axis=0) for k in ('raw','sigmoid','isotonic')}
    return [min(scores,key=lambda k:scores[k][j]) for j in range(y.shape[1])],{k:v.tolist() for k,v in scores.items()}


def apply_policy(fitted,p,choices):
    all_p={k:mapped(fitted,p,k) for k in set(choices)}
    return np.column_stack([all_p[k][:,j] for j,k in enumerate(choices)])


def selective(y,p,t,margin):
    keep=abs(p-t)>=margin; pred=p>=t; labels=[]
    for j,name in enumerate(FAULT_NAMES):
        k=keep[:,j];tp=int((k&pred[:,j]&y[:,j]).sum()); positives=int((k&y[:,j]).sum()); predicted=int((k&pred[:,j]).sum())
        labels.append(dict(name=name,acceptance=float(k.mean()),positive_support=positives,precision=tp/predicted if predicted else None,recall=tp/positives if positives else None))
    complete=keep.all(axis=1)
    return dict(margin=margin,label_acceptance=float(keep.mean()),conditional_accuracy=float((pred==y)[keep].mean()) if keep.any() else None,
                complete_acceptance=float(complete.mean()),complete_exact_match=float((pred[complete]==y[complete]).all(axis=1).mean()) if complete.any() else None,labels=labels)


def paired_interval(y,a,b,reps=400,seed=9871):
    """Paired campaign bootstrap for macro-F1 difference, one endpoint per campaign."""
    rng=np.random.default_rng(seed)
    def f(z):
        tp=(y&z).astype(int); denom=y.astype(int)+z.astype(int)
        return tp,denom
    at,ad=f(a);bt,bd=f(b)
    def macro(t,d):return np.divide(2*t,d,out=np.zeros_like(t,dtype=float),where=d>0).mean()
    values=[]
    for _ in range(reps):
        i=rng.integers(0,len(y),len(y));values.append(macro(bt[i].sum(0),bd[i].sum(0))-macro(at[i].sum(0),ad[i].sum(0)))
    return dict(delta=float(macro(bt.sum(0),bd.sum(0))-macro(at.sum(0),ad.sum(0))),interval=np.quantile(values,[.025,.975]).tolist(),reps=reps)


def run(n=150):
    assert len(set().union(*map(set,SPLITS.values())))==sum(map(len,SPLITS.values()))
    data={k:dataset(s,n,stress=k=='stress') for k,s in SPLITS.items()}
    tr,va,ca,po=[data[k] for k in ('train','validation','calibration','policy')]
    results={};preds={};controlled={}
    for view in ('snapshot','temporal'):
        fits={};validation={}
        for name,m in candidates().items():
            m.fit(tr[view],tr['labels']);p=probabilities(m,va[view]);t=thresholds(va['labels'],p)
            fits[name]=m;validation[name]=dict(metrics=metrics(va['labels'],p,t),thresholds=t.tolist())
        winner=max(validation,key=lambda k:validation[k]['metrics']['macro_f1']);m=fits[winner];t=np.array(validation[winner]['thresholds'])
        cal=fit_calibration(ca['labels'],probabilities(m,ca[view]));pp=probabilities(m,po[view]);choice,score=choose_calibration(cal,po['labels'],pp)
        # Tune thresholds on separate policy set for both raw and calibrated comparison.
        raw_t=thresholds(po['labels'],pp);cp=apply_policy(cal,pp,choice);ct=thresholds(po['labels'],cp)
        out=dict(winner=winner,validation=validation,calibration_choices=choice,policy_brier=score,raw_thresholds=raw_t.tolist(),calibrated_thresholds=ct.tolist())
        for split in ('test','stress'):
            d=data[split];y=d['labels'];p=probabilities(m,d[view]);c=apply_policy(cal,p,choice)
            # Same-family ablation with thresholds frozen on validation; no test selection.
            family={}
            for family_name,model in fits.items():
                fp=probabilities(model,d[view]);ft=np.array(validation[family_name]['thresholds'])
                family[family_name]=metrics(y,fp,ft)
                controlled[view,split,family_name]=fp>=ft
            out[split]=dict(family_ablation=family,raw=metrics(y,p,raw_t),calibrated=metrics(y,c,ct),raw_reliability=reliability(y,p),calibrated_reliability=reliability(y,c),abstention=[selective(y,c,ct,a) for a in (0.,.05,.1,.2,.3)])
            preds[view,split]=c>=ct
        results[view]=out
    return dict(scope='Synthetic campaign endpoint, not plant validation',hours=HOURS,splits=SPLITS,campaign_counts={k:len(v['labels']) for k,v in data.items()},models=results,
                paired={k:paired_interval(data[k]['labels'],preds['snapshot',k],preds['temporal',k]) for k in ('test','stress')},
                same_family_paired={k:{m:paired_interval(data[k]['labels'],controlled['snapshot',k,m],controlled['temporal',k,m]) for m in ('logistic','random_forest','gradient_boosting')} for k in ('test','stress')})
