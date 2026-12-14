"""RC7.1: frozen chronological benchmark; test never selects a candidate."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.engine import ROOT,FEATURES,HORIZONS,physics
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import sklearn
SEED=42

def metrics(y,raw,reference):
    raw=np.asarray(raw); pred=np.clip(raw,1e-6,650)
    rmse=float(np.sqrt(mean_squared_error(y,pred)))
    baseline=float(np.sqrt(mean_squared_error(y,reference)))
    return dict(rmse=rmse,mae=float(mean_absolute_error(y,pred)),r2=float(r2_score(y,pred)),bias=float(np.mean(pred-y)),invalid_raw_pct=float(100*np.mean((raw<=0)|(raw>650))),skill_vs_physics=float(1-rmse/baseline) if baseline else None)

def run():
    d=pd.read_csv(ROOT/'data/thermal_ai_02_temporal_features.csv')
    d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
    results=[]
    for scheduled in (True,False):
      for h in HORIZONS:
        col=f'eligible_{h}h' if scheduled else f'eligible_no_clean_{h}h'
        a=d[d[col]].copy()
        tr,va,te=[a[a.split==s].copy() for s in ('train','validation','test')]
        # Explicit purge: a forecast label cannot cross the next partition boundary.
        tr=tr[tr.timestamp+pd.Timedelta(hours=h)<va.timestamp.min()]
        va=va[va.timestamp+pd.Timedelta(hours=h)<te.timestamp.min()]
        assert len(tr)>100 and len(va)>30 and len(te)>30
        assert tr.timestamp.max()+pd.Timedelta(hours=h)<va.timestamp.min()
        assert va.timestamp.max()+pd.Timedelta(hours=h)<te.timestamp.min()
        y=f'target_U_{h}h'; p=[physics(x,h,scheduled) for x in (tr,va,te)]
        specs={
          'Ridge':[make_pipeline(StandardScaler(),Ridge(alpha=a)) for a in (1,100,1000)],
          'RandomForest':[RandomForestRegressor(n_estimators=80,max_depth=z,min_samples_leaf=8,n_jobs=1,random_state=SEED) for z in (6,12)],
          'HistGradientBoosting':[HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=z,l2_regularization=1,random_state=SEED,early_stopping=False) for z in (15,31)]
        }
        rows=[]
        for name,v,t in [('Physics',p[1],p[2]),('Persistence',va.U_ewm.to_numpy(),te.U_ewm.to_numpy())]:
            rows.append(dict(model=name,validation=metrics(va[y],v,p[1]),test=metrics(te[y],t,p[2]),fit_seconds=0))
        for name,candidates in specs.items():
            best=None
            for m in candidates:
                start=time.perf_counter()
                m.fit(tr[FEATURES],tr[y]-p[0])
                elapsed=time.perf_counter()-start
                v=metrics(va[y],p[1]+m.predict(va[FEATURES]),p[1])
                if best is None or v['rmse']<best[0]['rmse']:best=(v,m,elapsed)
            v,m,elapsed=best
            rows.append(dict(model=name,validation=v,test=metrics(te[y],p[2]+m.predict(te[FEATURES]),p[2]),fit_seconds=elapsed,parameters={k:v for k,v in m.get_params(deep=False).items() if isinstance(v,(str,int,float,bool,type(None)))}))
        winner=min(rows,key=lambda r:r['validation']['rmse'])['model']
        results.append(dict(mode='scheduled' if scheduled else 'no_clean',horizon_h=h,n_train=len(tr),n_validation=len(va),n_test=len(te),validation_winner=winner,models=rows))
    # Isolation Forest: nominal training and validation only; threshold frozen before test.
    # Perturbations in copies of held-out measurements are synthetic sensitivity probes.
    cols=FEATURES[:6]+['balance_z','U_est_W_m2K_std','U_ewm_slope24']
    a=d.dropna(subset=cols)
    tr,va,te=[a[a.split==s][cols].copy() for s in ('train','validation','test')]
    iso=IsolationForest(n_estimators=100,random_state=SEED,n_jobs=1).fit(tr)
    threshold=float(np.quantile(-iso.score_samples(va),.99))
    scores=-iso.score_samples(te)
    probes=[]
    for name,col,delta in [('balance_offset','balance_z',5),('flow_shift',FEATURES[0],2),('thermal_slope_shift','U_ewm_slope24',-5)]:
        x=te.copy();x[col]+=delta
        probes.append(dict(name=name,feature=col,offset=delta,flag_rate=float(np.mean(-iso.score_samples(x)>threshold))))
    return dict(version='RC7.1',seed=SEED,sklearn=sklearn.__version__,data='synthetic; chronological holdout; not external industrial validation',selection='validation RMSE only; no deployment promotion',results=results,isolation_forest=dict(features=cols,threshold=threshold,nominal_test_flag_rate=float(np.mean(scores>threshold)),probes=probes,notice='Independent feature perturbations are sensitivity probes, not physically consistent labeled faults or industrial recall.'))

if __name__=='__main__':
    out=run()
    target=ROOT/'benchmark-results';target.mkdir(exist_ok=True)
    (target/'benchmark.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    lines=['# RC7.1 synthetic ML benchmark','','Selection: validation RMSE only. Test is a held-out comparison, not a selection set.','','| Mode | Horizon h | Model | Validation RMSE | Test RMSE | Test MAE | Skill vs physics |','|---|---:|---|---:|---:|---:|---:|']
    for r in out['results']:
        for m in r['models']:
            s=m['test']['skill_vs_physics'];lines.append(f"| {r['mode']} | {r['horizon_h']} | {m['model']} | {m['validation']['rmse']:.4f} | {m['test']['rmse']:.4f} | {m['test']['mae']:.4f} | {s:.4f} |" if s is not None else f"| {r['mode']} | {r['horizon_h']} | {m['model']} | {m['validation']['rmse']:.4f} | {m['test']['rmse']:.4f} | {m['test']['mae']:.4f} | n/a |")
    lines+=['','## Isolation Forest screening','',f"Nominal holdout flag rate: {out['isolation_forest']['nominal_test_flag_rate']:.2%}",'','Feature perturbations are sensitivity probes, not physically consistent faults.']
    for p in out['isolation_forest']['probes']:lines.append(f"- {p['name']}: {p['flag_rate']:.2%} flagged")
    (target/'BENCHMARK.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
