import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.engine import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
p=Path(sys.argv[1]); d=pd.read_csv(p/'thermal_ai_02_temporal_features.csv'); models={}; metrics=[]
for h in HORIZONS:
    a=d[d[f'eligible_{h}h']]; tr=a[a.split=='train']; va=a[a.split=='validation']; te=a[a.split=='test']; y=f'target_U_{h}h'
    candidates=[]
    for alpha in [1,100,1000]:
        m=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(tr[FEATURES],tr[y]-physics(tr,h))
        score=mean_squared_error(va[y],np.clip(physics(va,h)+m.predict(va[FEATURES]),1e-6,650))**.5; candidates.append((score,alpha,m))
    score,alpha,m=min(candidates,key=lambda x:x[0]); models[h]=m; pred=np.clip(physics(te,h)+m.predict(te[FEATURES]),1e-6,650); metrics.append(dict(horizon=h,alpha=alpha,validation_rmse=score,test_rmse=mean_squared_error(te[y],pred)**.5))
raw=pd.read_csv(p/'thermal_ai_02_historian.csv'); vals=pd.DataFrame([sensor(*x) for x in raw[FEATURES[:6]].to_numpy()]); age=raw.groupby(raw.cleaning_event.cumsum()).cumcount(); tr=raw.split=='train'; va=raw.split=='validation'; profile=vals.U[tr].groupby(age[tr]).median().rolling(25,center=True,min_periods=1).mean(); thresholds={'Balance':float(vals.balance_z[va].abs().quantile(.995)),'Thermal residual':float((vals.U[va]-age[va].map(profile)).abs().quantile(.995))}; joblib.dump(dict(forecast=models,profile=profile.to_dict(),thresholds=thresholds),ROOT/'models/bundle.joblib'); (ROOT/'models/metrics.json').write_text(json.dumps(metrics,indent=2)); (ROOT/'examples/forecast.json').write_text(json.dumps({'features':te.iloc[0][FEATURES].astype(float).to_dict(),'scheduled_cleaning':True},indent=2)); print(metrics,thresholds)
