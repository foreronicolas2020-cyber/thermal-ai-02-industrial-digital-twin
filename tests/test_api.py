import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.engine import duty, sensor, ROOT
client=TestClient(app)
example=json.loads((ROOT/'examples/forecast.json').read_text())
def measurement(mh=8,mc=10,u=500):
    q=duty(1/u-1/650,mh,mc)*1000
    return dict(m_hot_kg_s=mh,m_cold_kg_s=mc,T_hot_in_C=90,T_cold_in_C=25,T_hot_out_C=90-q/(mh*4180),T_cold_out_C=25+q/(mc*4180))
@pytest.mark.parametrize('mh,mc',[(8,10),(10,8),(8,8)])
@pytest.mark.parametrize('u',[370,500,650])
def test_roundtrip(mh,mc,u):
    r=client.post('/v1/soft-sensor',json=measurement(mh,mc,u)); assert r.status_code==200; assert r.json()['U']==pytest.approx(u)
@pytest.mark.parametrize('field,value',[('m_hot_kg_s',0),('T_hot_out_C',95),('T_cold_out_C',20),('T_hot_in_C',10)])
def test_invalid(field,value):
    d=measurement(); d[field]=value; assert client.post('/v1/soft-sensor',json=d).status_code==422
def test_health(): assert client.get('/health').json()['status']=='ok'
def test_ready(): assert client.get('/ready').json()['ready']
def test_schema(): assert len(client.get('/v1/schema').json()['features'])==46
@pytest.mark.parametrize('scheduled',[True,False])
def test_forecast(scheduled):
    r=client.post('/v1/forecast',json={**example,'scheduled_cleaning':scheduled}); assert r.status_code==200,r.text; assert [x['horizon_h'] for x in r.json()]==[24,168,336]; assert all(0<x['predicted_U']<=650 for x in r.json())
def test_missing_feature():
    d={**example,'features':dict(example['features'])}; d['features'].pop('age_h'); assert client.post('/v1/forecast',json=d).status_code==422
def test_bad_age():
    d={**example,'features':{**example['features'],'age_h':1}}; assert client.post('/v1/forecast',json=d).status_code==422
def test_anomaly():
    r=client.post('/v1/anomaly',json={**measurement(),'age_h':100}); assert r.status_code==200; assert r.json()['alarms']['Thermal residual']
def test_maintenance():
    r=client.post('/v1/maintenance',json={}); assert r.status_code==200; a=r.json(); assert a['best']['days']==27; assert a['best']['end_U']>=450; assert not a['baseline_75']['feasible']
def test_infeasible(): assert client.post('/v1/maintenance',json={'minimum_U':650}).json()['best'] is None
def test_openapi(): assert client.get('/openapi.json').status_code==200
