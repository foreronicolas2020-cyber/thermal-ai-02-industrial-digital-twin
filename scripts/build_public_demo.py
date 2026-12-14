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
