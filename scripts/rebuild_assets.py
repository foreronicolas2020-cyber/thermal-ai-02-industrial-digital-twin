"""Rebuild synthetic RC3 datasets and demo from the committed scientific notebooks."""
import json, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; DATA.mkdir(exist_ok=True)
original=Path.cwd()
try:
    os.chdir(DATA)
    for phase,indices in [(1,[1,3,4]),(2,[1,3,5,7,8]),(3,[1,3,5,7])]:
        nb=json.loads((ROOT/'notebooks'/f'Thermal_AI_02_Phase_{phase:02}.ipynb').read_text(encoding='utf-8'))
        namespace={'__name__':'__main__'}
        for i in indices:
            cell=nb['cells'][i]
            assert cell['cell_type']=='code'
            source=''.join(cell['source']).replace('import matplotlib.pyplot as plt','')
            exec(compile(source,f'phase{phase}_cell{i}','exec'),namespace)
finally:
    os.chdir(original)
import pandas as pd
STATIC=ROOT/'app/static'; EXAMPLES=ROOT/'examples'
STATIC.mkdir(parents=True,exist_ok=True); EXAMPLES.mkdir(exist_ok=True)
df=pd.read_csv(DATA/'thermal_ai_02_historian.csv'); a=pd.read_csv(DATA/'thermal_ai_02_temporal_features.csv')
features=json.loads((ROOT/'models/schema.json').read_text())['features']; ops=features[:6]
assert features==json.loads((DATA/'thermal_ai_02_feature_schema.json').read_text())['features']
for start,n,name,static in [(0,200,'history.csv','history-example.csv'),(1800,201,'history_maintenance.csv','history-maintenance.csv')]:
    h=df.iloc[start:start+n][['timestamp']+ops+['cleaning_event']].copy(); h.iloc[0,h.columns.get_loc('cleaning_event')]=True
    h.to_csv(EXAMPLES/name,index=False); h.to_csv(STATIC/static,index=False)
i=8640; r=a.iloc[i]; hist=[]
for j in range(i-719,i+1):
    row=a.iloc[j]; hist.append(dict(timestamp=str(row.timestamp),U=float(row.U_ewm),Rf=float(row.Rf_ewm),Q_loss=float(row.Q_loss_est_kW),health=float(row.health_ewm_pct),cleaning=bool(df.cleaning_event.iloc[j])))
economic=[{'policy':'Preventive','interval_days':75,'cleanings':1,'loss_kWh':353247.0239099851,'energy_cost_usd':21194.821434599104,'maintenance_cost_usd':3000,'total_cost_usd':24194.821434599104,'hours_below_limit':749},{'policy':'Threshold','interval_days':75,'cleanings':2,'loss_kWh':259753.38727851788,'energy_cost_usd':15585.203236711071,'maintenance_cost_usd':6000,'total_cost_usd':21585.203236711077,'hours_below_limit':0},{'policy':'Predictive','interval_days':27,'cleanings':3,'loss_kWh':202646.9868690065,'energy_cost_usd':12158.81921214039,'maintenance_cost_usd':9000,'total_cost_usd':21158.81921214039,'hours_below_limit':0}]
forecast={'features':r[features].astype(float).to_dict(),'scheduled_cleaning':True}
demo=dict(timestamp=str(r.timestamp),measurements=r[ops].astype(float).to_dict(),age_h=int(r.age_h),forecast=forecast,history=hist,economic=economic)
(STATIC/'demo.json').write_text(json.dumps(demo,indent=2)); (EXAMPLES/'forecast.json').write_text(json.dumps(forecast,indent=2))
print(f'Recreated {len(df)} hourly records, {len(features)} features and {len(hist)} demo points')
