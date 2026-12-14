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
