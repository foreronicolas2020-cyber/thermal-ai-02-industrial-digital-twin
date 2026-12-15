from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictBool, StrictInt, BeforeValidator
from .engine import sensor, forecast, anomaly, optimize, bundle, FEATURES
from .history import assess_history
from datetime import datetime
from typing import Annotated
def numeric(v):
    if isinstance(v,bool) or not isinstance(v,(int,float)): raise ValueError("Expected JSON number")
    return v
Number=Annotated[FiniteFloat, BeforeValidator(numeric)]
app=FastAPI(title='Thermal AI 02',version='1.0.0rc7.2')
@app.exception_handler(RequestValidationError)
async def validation_error(request:Request, exc:RequestValidationError):
    # Do not echo arbitrary input or non-finite values into JSON error responses.
    return JSONResponse(status_code=422,content={'detail':[{'loc':list(e['loc']),'msg':str(e['msg']),'type':str(e['type'])} for e in exc.errors()]})
class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
class Measurements(Strict):
    m_hot_kg_s: Number=Field(ge=0.001,le=100)
    m_cold_kg_s: Number=Field(ge=0.001,le=100)
    T_hot_in_C: Number=Field(ge=0,le=150)
    T_cold_in_C: Number=Field(ge=0,le=150)
    T_hot_out_C: Number=Field(ge=0,le=150)
    T_cold_out_C: Number=Field(ge=0,le=150)
class HistoryRow(Measurements):
    timestamp: datetime
    cleaning_event: StrictBool
class HistoryRequest(Strict):
    rows: list[HistoryRow]=Field(min_length=1,max_length=2160)
    scheduled_cleaning: StrictBool=False
class Anomaly(Measurements):
    age_h:StrictInt=Field(ge=0,le=1799)
class Forecast(Strict):
    features:dict[str,Number]
    scheduled_cleaning:StrictBool=False
class Maintenance(Strict):
    energy_usd_kWh:Number=Field(default=.06,ge=0,le=10)
    maintenance_usd:Number=Field(default=3000,gt=0,le=1e7)
    kinetic_h_inv:Number=Field(default=.0008,gt=0,le=.1)
    minimum_U:Number=Field(default=450,gt=0,le=650)
def checked(fn,*args):
    try: return fn(*args)
    except ValueError as e: raise HTTPException(422,str(e)) from e
def measurements(x): return [getattr(x,k) for k in FEATURES[:6]]
@app.get('/health')
def health(): return {'status':'ok','version':app.version}
@app.get('/ready')
def ready():
    try:
        b=bundle()
        if not all(h in b['forecast'] and h in b['no_clean'] for h in (24,168,336)): raise ValueError('Missing models')
        c=calibration()
        if len(c.get('shift_calibration',{}))!=3: raise ValueError('Missing shift calibration')
    except Exception as e: raise HTTPException(503,'Model unavailable') from e
    return {'ready':True}
@app.get('/v1/schema')
def schema(): return {'features':FEATURES,'horizons_h':[24,168,336],'warmup_h':72}
@app.post('/v1/soft-sensor')
def estimate(x:Measurements): return checked(sensor,*measurements(x))
@app.post('/v1/forecast')
def predict(x:Forecast): return checked(forecast,x.features,x.scheduled_cleaning)
@app.post('/v1/anomaly')
def detect(x:Anomaly): return checked(anomaly,checked(sensor,*measurements(x)),x.age_h)
@app.post('/v1/history')
def history(x:HistoryRequest): return checked(assess_history,[r.model_dump() for r in x.rows],x.scheduled_cleaning)
@app.post('/v1/maintenance')
def maintain(x:Maintenance): return optimize(x.energy_usd_kWh,x.maintenance_usd,x.kinetic_h_inv,x.minimum_U)

# Same-origin dashboard; API remains independently usable.
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
STATIC=Path(__file__).resolve().parent/'static'
@app.get('/',include_in_schema=False)
def dashboard(): return FileResponse(STATIC/'index.html')
app.mount('/static',StaticFiles(directory=STATIC),name='static')

from .assurance import integrated, calibration
class IntegratedRequest(Strict):
    rows:list[HistoryRow]=Field(min_length=1,max_length=2160)
    energy_usd_kWh:Number=Field(default=.06,ge=0,le=10)
    maintenance_usd:Number=Field(default=3000,gt=0,le=1e7)
    minimum_U:Number=Field(default=450,gt=0,le=650)
@app.post('/v1/integrated-maintenance')
def integrated_maintenance(x:IntegratedRequest):
    state=checked(assess_history,[r.model_dump() for r in x.rows],False)
    # ML scheduled forecast is diagnostic only: never use a post-cleaning recovery to justify deferral.
    return {'state':state,'decision':integrated(state,x.energy_usd_kWh,x.maintenance_usd,x.minimum_U)}
@app.get('/v1/assurance')
def assurance(): return {'reference':calibration()['evaluation'],'shift_calibration':calibration().get('shift_calibration',{}),'notice':'Synthetic empirical results; not a plant guarantee.'}

from .security import SecurityMiddleware
app.add_middleware(SecurityMiddleware)
