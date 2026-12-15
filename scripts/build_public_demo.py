"""Build the static demo using actual predictions from the trained RC3 backend."""
import json
import shutil
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
from fastapi.encoders import jsonable_encoder
from app.engine import forecast
from app.history import assess_history
from app.assurance import integrated
OUT=ROOT/'public-demo'
OUT.mkdir(exist_ok=True)
for p in (ROOT/'demo').iterdir():
    if p.is_file(): shutil.copy2(p,OUT/p.name)
example=json.loads((ROOT/'examples/forecast.json').read_text())
cases=[]
for scheduled,name in [(True,'Calendario nominal de limpieza'),(False,'Sin limpieza futura')]:
    result=forecast(example['features'],scheduled)
    cases.append({'name':name,'note':'Ejemplo sintético de 46 variables; predicción del backend RC3 durante la compilación.','forecast':result})
for file,name in [('history.csv','Historial con alerta'),('history_maintenance.csv','Historial de mantenimiento')]:
    rows=pd.read_csv(ROOT/'examples'/file).to_dict('records')
    state=assess_history(rows,False)
    decision=integrated(state)
    cases.append({'name':name,'note':'Historial sintético evaluado por la API original. Revisión humana obligatoria.','forecast':state.get('forecast'),'decision':decision})
assert len(cases)==4
assert all(len(c['forecast'])==3 for c in cases[:2])
assert cases[3]['decision']['recommended_days']==5
(OUT/'scenarios.js').write_text('window.THERMAL_SCENARIOS = '+json.dumps(jsonable_encoder(cases),ensure_ascii=True,allow_nan=False)+';\n',encoding='utf-8')
(OUT/'.nojekyll').touch()
print('Static demo built from four actual backend scenarios.')

# Export the fitted pipelines without executable pickle content.
from app.engine import bundle, FEATURES, HORIZONS, sensor, optimize
from app.assurance import calibration
b=bundle()
portable={'features':FEATURES,'assurance':calibration(),'pipelines':{}}
for key,mode in [('forecast','hybrid_nominal_schedule'),('no_clean','hybrid_no_cleaning')]:
    portable['pipelines'][mode]={}
    for h in HORIZONS:
        scaler,ridge=b[key][h].steps[0][1],b[key][h].steps[1][1]
        portable['pipelines'][mode][h]={'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'coef':ridge.coef_.tolist(),'intercept':float(ridge.intercept_)}
portable['example']=example['features']
(OUT/'portable-model.js').write_text('window.THERMAL_MODEL = '+json.dumps(portable,allow_nan=False)+';\n',encoding='utf-8')
# Independent language-port parity fixtures; invalid rows included.
from app.engine import duty
fixtures={'sensor':[],'economics':[],'forecast':[]}
for mh,mc in [(8,10),(10,8),(8,8),(2,25)]:
    for u in [370,500,650]:
        q=duty(1/u-1/650,mh,mc)*1000
        args=[mh,mc,90,25,90-q/(mh*4180),25+q/(mc*4180)]
        fixtures['sensor'].append({'input':dict(zip(['mh','mc','hi','ci','ho','co'],args)),'expected':sensor(*args)})
for args in [(.06,3000,.0008,450),(.1,5000,.001,420),(.06,3000,.0008,650)]:
    fixtures['economics'].append({'input':dict(zip(['price','cost','k','limit'],args)),'expected':optimize(*args)})
features=example['features']
for x in [features,{**features,'U_ewm_slope24':1000},{**features,'Rf_ewm_lag72':features['Rf_ewm']}]:
    for scheduled in (True,False):
        fixtures['forecast'].append({'input':x,'scheduled':scheduled,'expected':forecast(x,scheduled)})
(OUT/'parity.json').write_text(json.dumps(jsonable_encoder(fixtures),allow_nan=False))

# RC5 historian and provenance fixtures
import hashlib, subprocess
from app.history import history_features
from app.engine import anomaly
fixtures['history']=[]
for file in ['history.csv','history_maintenance.csv']:
    path=ROOT/'examples'/file
    shutil.copy2(path,OUT/file)
    rows=pd.read_csv(path).to_dict('records')
    for count in [50,73,len(rows)]:
        part=rows[:count]; d=history_features(part); last=d.iloc[-1]
        result=assess_history(part,False)
        fixtures['history'].append({'rows':part,'expected':{k:result[k] for k in ['age_h','sensor','U_ewm','U_nominal_95_interval','forecast']},'features':last[FEATURES].astype(float).to_dict() if count>=73 else None})
# Test cleaning reset with a complete second cycle.
rows=pd.read_csv(ROOT/'examples/history_maintenance.csv').to_dict('records')
rows[80]['cleaning_event']=True
d=history_features(rows)
result=assess_history(rows,False)
fixtures['history'].append({'rows':rows,'expected':{k:result[k] for k in ['age_h','sensor','U_ewm','U_nominal_95_interval','forecast']},'features':d.iloc[-1][FEATURES].astype(float).to_dict()})
(OUT/'parity.json').write_text(json.dumps(jsonable_encoder(fixtures),allow_nan=False))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
try:
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
except (OSError,subprocess.CalledProcessError):
    revision='unavailable'
manifest={'version':'1.0.0-rc7.2-development','revision':revision,'asset':'HX-001 nominal synthetic water-water exchanger','model_sha256':sha(OUT/'portable-model.js'),'schema_sha256':sha(ROOT/'models/schema.json'),'assurance_sha256':sha(ROOT/'models/assurance.json'),'historian_sha256':sha(ROOT/'data/thermal_ai_02_historian.csv')}
(OUT/'provenance.js').write_text('window.THERMAL_PROVENANCE = '+json.dumps(manifest)+';\n',encoding='utf-8')
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')

# Training-only drift reference on causal operational and thermal state variables.
import numpy as np
training=pd.read_csv(ROOT/'data/thermal_ai_02_temporal_features.csv')
training=training[training.split=='train']
drift_cols=FEATURES[:6]+['U_ewm','Rf_ewm','balance_z','Q_loss_est_kW']
ref={'n':len(training),'features':[],'source':'synthetic training partition only'}
for name in drift_cols:
    v=training[name].dropna().to_numpy()
    assert len(v)>0 and np.isfinite(v).all()
    edges=np.unique(np.quantile(v,np.arange(.1,1,.1)))
    counts=np.bincount(np.searchsorted(edges,v,side='right'),minlength=len(edges)+1)
    ref['features'].append(dict(name=name,edges=edges.tolist(),counts=counts.tolist(),n=len(v),min=float(v.min()),max=float(v.max())))
(OUT/'drift-reference.js').write_text('window.THERMAL_DRIFT_REFERENCE = '+json.dumps(ref,allow_nan=False)+';\n')
manifest['drift_reference_sha256']=sha(OUT/'drift-reference.js')
(OUT/'provenance.js').write_text('window.THERMAL_PROVENANCE = '+json.dumps(manifest)+';\n')
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
