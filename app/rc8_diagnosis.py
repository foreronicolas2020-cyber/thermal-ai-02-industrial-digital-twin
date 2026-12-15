"""Synthetic snapshot multilabel diagnosis benchmark, not a deployed diagnostic."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_fscore_support,average_precision_score,f1_score,hamming_loss
from .rc8_faults import scenarios,FAULT_NAMES

FEATURE_NAMES=("hot_out_C","cold_out_C","hot_flow_kg_s","cold_flow_kg_s","age_h","hot_duty_kW","cold_duty_kW","balance_kW","hot_flow_residual","cold_flow_residual")
SPLITS={"train":tuple(range(86000,86008)),"validation":tuple(range(87000,87004)),"calibration":tuple(range(88000,88004)),"test":tuple(range(89000,89008))}

def features(measured,hours):
    x=np.asarray(measured,float)
    if x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all():raise ValueError("Expected finite N x 4 measurements")
    t=np.broadcast_to(np.asarray(hours,float),(len(x),))
    if not np.isfinite(t).all() or np.any(t<0):raise ValueError("Invalid age")
    ho,co,mh,mc=x.T
    qh=mh*4.18*(90-ho);qc=mc*4.18*(co-25)
    return np.column_stack([x,t,qh,qc,qh-qc,mh-8,mc-10])

def dataset(seeds,n=500,probability=.2):
    xs=[];ys=[];gs=[]
    for seed in seeds:
        # Independent scenario batches with a randomized known operating age.
        age=float(np.random.default_rng(seed+100000).uniform(100,700))
        d=scenarios(n,seed,hours=age,probability=probability)
        xs.append(features(d["measured"],age));ys.append(d["labels"]);gs.append(np.full(n,seed))
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(gs)

def candidates():
    return {"logistic":make_pipeline(StandardScaler(),MultiOutputClassifier(LogisticRegression(max_iter=500,random_state=42))),
            "random_forest":RandomForestClassifier(n_estimators=80,min_samples_leaf=5,max_depth=12,n_jobs=1,random_state=42),
            "gradient_boosting":MultiOutputClassifier(HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,random_state=42))}

def probabilities(model,x):
    return np.column_stack([p[:,1] for p in model.predict_proba(x)])

def thresholds(y,p):
    # Frozen validation grid; ties prefer threshold closest to 0.5.
    grid=np.linspace(.1,.9,17)
    return np.array([max(grid,key=lambda t:(f1_score(y[:,j],p[:,j]>=t,zero_division=0),-abs(t-.5))) for j in range(y.shape[1])])

def metrics(y,p,t):
    z=p>=t
    pr,re,f,s=precision_recall_fscore_support(y,z,average=None,zero_division=0)
    return dict(n=len(y),macro_f1=float(f1_score(y,z,average="macro",zero_division=0)),
        micro_f1=float(f1_score(y,z,average="micro",zero_division=0)),
        exact_match=float(np.mean(np.all(y==z,axis=1))),hamming_loss=float(hamming_loss(y,z)),
        labels=[dict(name=name,precision=float(pr[j]),recall=float(re[j]),f1=float(f[j]),support=int(s[j]),
                     average_precision=float(average_precision_score(y[:,j],p[:,j])) if s[j]>0 else None,
                     brier=float(np.mean((p[:,j]-y[:,j])**2))) for j,name in enumerate(FAULT_NAMES)])

def calibrators(y,p):
    # Per-label sigmoid mapping on a separate calibration batch.
    return [LogisticRegression(C=1.,max_iter=500).fit(p[:,j:j+1],y[:,j]) for j in range(y.shape[1])]

def calibrated(models,p):
    return np.column_stack([m.predict_proba(p[:,j:j+1])[:,1] for j,m in enumerate(models)])

def abstention(y,p,margin=.1):
    # Labelwise abstention around 0.5; never claim a complete diagnosis if any label abstains.
    keep=abs(p-.5)>=margin
    correct=(p>=.5)==y
    return dict(label_acceptance=float(keep.mean()),conditional_accuracy=float(correct[keep].mean()) if keep.any() else None,
                complete_case_acceptance=float(keep.all(axis=1).mean()))

def run(n=500):
    assert len(set().union(*map(set,SPLITS.values())))==sum(map(len,SPLITS.values()))
    tr,va,ca,te=[dataset(SPLITS[k],n) for k in ("train","validation","calibration","test")]
    results={}; fitted={}
    for name,m in candidates().items():
        m.fit(tr[0],tr[1]); p=probabilities(m,va[0]); t=thresholds(va[1],p)
        results[name]=dict(validation=metrics(va[1],p,t),thresholds=t.tolist())
        fitted[name]=m
    winner=max(results,key=lambda k:results[k]["validation"]["macro_f1"])
    for name,m in fitted.items():
        p=probabilities(m,te[0]);results[name]["test"]=metrics(te[1],p,np.array(results[name]["thresholds"]))
    m=fitted[winner]; c=calibrators(ca[1],probabilities(m,ca[0]));p=calibrated(c,probabilities(m,te[0]))
    # Fixed 0.5 and margins for calibrated probabilities; no tuning on test.
    return dict(scope="Synthetic independent snapshot batches; not temporal or plant validation",
        features=list(FEATURE_NAMES),splits=SPLITS,winner=winner,models=results,
        calibrated_test=metrics(te[1],p,.5),abstention=[dict(margin=a,**abstention(te[1],p,a)) for a in (0.,.1,.2,.3)],
        multi_fault_test_count=int((te[1].sum(axis=1)>1).sum()),
        importance=dict(zip(FEATURE_NAMES,fitted["random_forest"].feature_importances_.tolist())),
        note="Fault labels are simulator assumptions; correlated physical and sensor faults may be unidentifiable.")
