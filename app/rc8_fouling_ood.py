"""Separate exploratory RC8.6D features, distribution screening and abstention."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from .rc8_robust_diagnosis import campaigns,REGIMES,DESIGN_REGIMES,window_view,robust_thresholds,robust_calibration,evaluate,paired_ci
from .rc8_temporal import feature_views,fit_calibration,apply_policy
from .rc8_nominal_confirmation import predict

SPLITS={k:tuple(range(s,s+3)) for k,s in [('train',111000),('calibration',112000),('policy',113000),('test',114000)]}
# No test or true severity/noise is used in features or policy at inference.
MARGINS=(0.,.025,.05,.075,.1,.15,.2,.3)
TARGET_ACCURACY=.90;TARGET_COMPLETE=.20


def apparent_resistance(x):
    """R_total = A*LMTD/Q in m² K/W; scale by 1000 for learning.
    Two stream duties averaged; invalid conditions marked, not silently clipped.
    """
    x=np.asarray(x,float)
    if x.ndim!=3 or x.shape[-1]!=8:raise ValueError('expected campaign measurements')
    ho,co,mh,mc,hi,ci,_,_=x.transpose(2,0,1)
    a=hi-co;b=ho-ci;qh=4180*mh*(hi-ho);qc=4180*mc*(co-ci);q=(qh+qc)/2
    ok=(a>0)&(b>0)&(qh>0)&(qc>0)&(mh>0)&(mc>0)&np.isfinite(x).all(axis=-1)
    aa=np.where(ok,a,1.);bb=np.where(ok,b,1.)
    logs=np.log(aa/bb)
    lm=np.divide(aa-bb,logs,out=(aa+bb)/2,where=abs(logs)>1e-8)
    r=np.divide(80000*lm,q,out=np.zeros_like(q),where=ok)
    return r,ok


def features(x,age):
    _,full=feature_views(x,age);r,ok=apparent_resistance(x)
    if not np.isfinite(x).all():raise ValueError('nonfinite observations')
    # Slope of apparent resistance on valid measurements, segmented 24h blocks.
    summaries=[]
    for j in range(0,120,24):
        v=r[:,j:j+24];mask=ok[:,j:j+24];t=np.arange(24)[None,:]
        n=mask.sum(1);safe=np.maximum(n,1);mean=(v*mask).sum(1)/safe;tm=(t*mask).sum(1)/safe
        dt=(t-tm[:,None])*mask;den=(dt*dt).sum(1)
        slope=np.divide((dt*(v-mean[:,None])).sum(1),den,out=np.zeros(len(v)),where=den>0)
        summaries.append(np.column_stack([mean,slope,n/24]))
    z=np.concatenate(summaries,axis=1)
    delta=np.column_stack([z[:,12]-z[:,0],z[:,13]-z[:,1],z[:,9]-z[:,3],z[:,10]-z[:,4]])
    # Robust measurement-difference statistics: use observed noise proxies, not true regime.
    d=np.diff(x[:,:,:4],axis=1);mad=np.median(abs(d-np.median(d,axis=1,keepdims=True)),axis=1)
    ho,co,mh,mc,hi,ci,_,_=x.transpose(2,0,1)
    balance=4.18*(mh*(hi-ho)-mc*(co-ci))
    screening=np.column_stack([mad,np.median(abs(np.diff(balance,axis=1)),axis=1),1-ok.mean(1)])
    return full,np.concatenate([window_view(full,'long'),z,delta],axis=1),screening


def data(split,n=200):
    groups=('randomized',) if split=='train' else (tuple(REGIMES) if split=='test' else DESIGN_REGIMES)
    vals=[]
    for j,g in enumerate(groups):
        for seed in SPLITS[split]:
            key=seed+100*j
            x,a,y=campaigns(key,n,*(REGIMES[g] if g!='randomized' else (None,None)))
            f,h,o=features(x,a);vals.append((f,h,o,y,np.full(n,g),np.full(n,key)))
    return dict(zip(('full','aug','screen','y','group','seeds'),[np.concatenate(v) for v in zip(*vals)]))


def screen_fit(ref,cal):
    """Robust standardized maximum distance, fixed 95th percentile calibration.
    This is a distribution-shift proxy, not a certified OOD detector.
    """
    center=np.median(ref,axis=0);scale=np.quantile(ref,.75,axis=0)-np.quantile(ref,.25,axis=0)
    scale=np.maximum(scale,np.array([.005,.005,.002,.002,.05,.01]))
    result=dict(center=center,scale=scale)
    score=screen_score(result,cal);result['threshold']=float(np.quantile(score,.95,method='higher'))
    return result


def screen_score(fit,x):
    return np.max(abs((x-fit['center'])/fit['scale']),axis=1)


def selective_policy(y,p,t,ood,margin):
    keep=(abs(p-t)>=margin)&~ood[:,None];z=p>=t;complete=keep.all(1)
    positive=y&keep;pred=z&keep;tp=(positive&pred).sum(0)
    pr=[float(a/b) if b else None for a,b in zip(tp,pred.sum(0))]
    # All actual positives in denominator: rejection cannot inflate operational recall.
    rec=[float(a/b) if b else None for a,b in zip(tp,y.sum(0))]
    return dict(label_acceptance=float(keep.mean()),complete_acceptance=float(complete.mean()),
                accepted_accuracy=float((z==y)[keep].mean()) if keep.any() else None,
                complete_exact_match=float((z[complete]==y[complete]).all(1).mean()) if complete.any() else None,
                operational_recall=rec,accepted_precision=pr,ood_fraction=float(ood.mean()))


def select_margin(y,p,t,ood,group):
    rows=[]
    for m in MARGINS:
        groups={g:selective_policy(y[group==g],p[group==g],t,ood[group==g],m) for g in sorted(set(group))}
        worst_accuracy=min(v['accepted_accuracy'] or 0 for v in groups.values());worst_complete=min(v['complete_acceptance'] for v in groups.values())
        rows.append(dict(margin=m,worst_accuracy=worst_accuracy,worst_complete=worst_complete,groups=groups,
                         feasible=worst_accuracy>=TARGET_ACCURACY and worst_complete>=TARGET_COMPLETE))
    feasible=[r for r in rows if r['feasible']]
    # If none qualifies, report best available exploratory option, not approved policy.
    eligible=feasible or [r for r in rows if r['worst_accuracy']>=TARGET_ACCURACY] or rows
    best=max(eligible,key=lambda r:(r['worst_complete'],r['worst_accuracy']))
    return best,rows


def run(frozen_fit,n=200):
    tr,ca,po,te=[data(k,n) for k in SPLITS]
    assert len(set().union(*(set(d['seeds']) for d in (tr,ca,po,te))))==sum(len(set(d['seeds'])) for d in (tr,ca,po,te))
    # Train two same-family fouling heads on identical fresh randomized campaigns.
    heads={}
    for name in ('base','physical'):
        model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,random_state=42)
        x=window_view(tr['full'],'long') if name=='base' else tr['aug']
        model.fit(x,tr['y'][:,2]);heads[name]=model
    def raw(d,name):
        p,_,_=predict(frozen_fit,d['full'])
        x=window_view(d['full'],'long') if name=='base' else d['aug']
        p[:,2]=heads[name].predict_proba(x)[:,1];return p
    policies={}
    for name in heads:
        c=fit_calibration(ca['y'],raw(ca,name));p=raw(po,name)
        choice,_=robust_calibration(c,po['y'],p,po['group']);q=apply_policy(c,p,choice)
        t=robust_thresholds(po['y'],q,po['group']);policies[name]=(c,choice,t)
    def calibrated(d,name):
        c,choice,t=policies[name];p=raw(d,name);return p,apply_policy(c,p,choice),t
    # Predeclared OOD gate fit on training and calibration; never fit on test.
    fit=screen_fit(tr['screen'],ca['screen'])
    pp,pc,pt=calibrated(po,'physical');po_ood=screen_score(fit,po['screen'])>fit['threshold']
    best,sweep=select_margin(po['y'],pc,pt,po_ood,po['group'])
    bp,bc,bt=calibrated(te,'base');p,c,t=calibrated(te,'physical')
    _,frozen_p,frozen_t=predict(frozen_fit,te['full'])
    flags=screen_score(fit,te['screen'])>fit['threshold']
    groups={}
    for g in REGIMES:
        ix=te['group']==g;y=te['y'][ix];a=bc[ix]>=bt;b=c[ix]>=t
        base_eval=evaluate(y,bc[ix],bt);physical=evaluate(y,c[ix],t);old=evaluate(y,frozen_p[ix],frozen_t)
        out=flags[ix];q=c[ix];rr=p[ix]
        # Scores only amongst unflagged, and raw-vs-calibrated Brier on flagged observations.
        brier=lambda v,m:float(np.mean((v[m]-y[m])**2)) if m.any() else None
        groups[g]=dict(n=int(ix.sum()),baseline=base_eval,physical=physical,frozen=old,
            paired_macro=paired_ci(y,a,b,reps=800),paired_fouling=paired_ci(y[:,2:3],a[:,2:3],b[:,2:3],reps=800),fouling_f1_delta=float(f1_score(y[:,2],b[:,2],zero_division=0)-f1_score(y[:,2],a[:,2],zero_division=0)),
            screen=dict(flagged=int(out.sum()),fraction=float(out.mean()),raw_brier_flagged=brier(rr,out),
                        calibrated_brier_flagged=brier(q,out),calibrated_brier_accepted=brier(q,~out)),
            selective=selective_policy(y,q,t,out,best['margin']),
            ungated=selective_policy(y,q,t,np.zeros(len(y),bool),best['margin']))
    seen={};records=[]
    for i,seed in enumerate(te['seeds']):
        seed=int(seed);index=seen.get(seed,0);seen[seed]=index+1
        records.append(dict(campaign_id=f'{seed}:{index}',regime=str(te['group'][i]),labels=te['y'][i].astype(int).tolist(),
                            base=bc[i].tolist(),physical=c[i].tolist(),physical_raw=p[i].tolist(),frozen=frozen_p[i].tolist(),ood=bool(flags[i])))
    return dict(scope='Exploratory same-family fouling ablation; diagnostic calibration screening and rejection; no deployment',
                counts={k:len(d['y']) for k,d in zip(SPLITS,(tr,ca,po,te))},
                seed_sets={k:sorted(set(map(int,d['seeds']))) for k,d in zip(SPLITS,(tr,ca,po,te))},
                screen=dict(center=fit['center'].tolist(),scale=fit['scale'].tolist(),threshold=fit['threshold'],quantile=.95),
                policy=dict(target_accuracy=TARGET_ACCURACY,target_complete=TARGET_COMPLETE,selected=best,sweep=sweep,
                            mappings={k:list(v[1]) for k,v in policies.items()},thresholds={k:v[2].tolist() for k,v in policies.items()},frozen_thresholds=frozen_t.tolist()),test=groups,records=records)
