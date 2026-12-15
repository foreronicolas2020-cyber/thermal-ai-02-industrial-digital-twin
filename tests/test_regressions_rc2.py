import copy,json
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.engine import ROOT,sensor
from app.history import history_features
c=TestClient(app,raise_server_exceptions=False)
example=json.loads((ROOT/'examples/forecast.json').read_text())
measurement=json.loads((ROOT/'examples/measurements.json').read_text())
@pytest.mark.parametrize('field,value',[('m_hot_kg_s',True),('m_cold_kg_s','8'),('T_hot_in_C',False)])
def test_reject_coercion(field,value):
    assert c.post('/v1/soft-sensor',json={**measurement,field:value}).status_code==422
@pytest.mark.parametrize('field,value',[('Q_loss_est_kW',1e308),('T_hot_in_C',0),('health_ewm_pct',0),('U_est_W_m2K_std',-1),('m_hot_kg_s',101),('U_ewm_std6',-1)])
def test_forecast_invalid_features(field,value):
    a=copy.deepcopy(example); a['features'][field]=value
    assert c.post('/v1/forecast',json=a).status_code==422

def test_no_implicit_cleaning():
    a=copy.deepcopy(example); del a['scheduled_cleaning']
    r=c.post('/v1/forecast',json=a); assert r.status_code==200,r.text
    assert all(v['mode']=='hybrid_no_cleaning' for v in r.json())

def test_strict_cleaning_boolean():
    assert c.post('/v1/forecast',json={**example,'scheduled_cleaning':'false'}).status_code==422

def test_history_near_terminal_boundary():
    row=dict(timestamp='2026-01-01T00:00:00Z',cleaning_event=True,m_hot_kg_s=8,m_cold_kg_s=8,T_hot_in_C=90,T_cold_in_C=25,T_hot_out_C=89.9995,T_cold_out_C=25.0005)
    r=c.post('/v1/history',json={'rows':[row]}); assert r.status_code==200,r.text
    assert r.json()['U_nominal_95_interval'][1]>r.json()['sensor']['U']

def test_clean_reference_roundoff():
    from app.engine import duty
    q=duty(0)*1000
    r=sensor(8,10,90,25,90-q/(8*4180),25+q/(10*4180))
    assert not r['quality_warning']

def test_version():
    assert c.get('/health').json()['version']=='1.0.0rc7.2'
