import json,copy
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from app.engine import ROOT,FEATURES
from app.assurance import ood,integrated,calibration
c=TestClient(app)
example=json.loads((ROOT/'examples/forecast.json').read_text())
def test_calibration():
    assert len(calibration()['evaluation'])==6
    assert all(r['half_width']>0 and r['n_cal']>100 for r in calibration()['evaluation'])
def test_ood_extreme():
    x=dict(example['features']); x['U_ewm_slope24']=1000
    assert ood(x)['flag']
    r=c.post('/v1/forecast',json={'features':x}); assert r.status_code==200
    assert all(a['interval_95'] is None and a['ood']['flag'] for a in r.json())
def test_kinetic_ood():
    x=dict(example['features']); x['Rf_ewm_lag72']=x['Rf_ewm']; assert 'observed_fouling_kinetics' in ood(x)['features']
def test_no_clean_model():
    r=c.post('/v1/forecast',json={'features':example['features']}); assert r.status_code==200
    assert all(x['mode']=='hybrid_no_cleaning' for x in r.json())
def test_integrated_api():
    rows=pd.read_csv(ROOT/'examples/history.csv').to_dict('records'); r=c.post('/v1/integrated-maintenance',json={'rows':rows}); assert r.status_code==200,r.text
    assert 'decision' in r.json()
def test_maintenance_alarm_blocks():
    s={'sensor':{'quality_warning':False},'anomaly':{'alarms':{'thermal':True}},'forecast':None}; assert integrated(s)['recommended_days'] is None
def test_integrated_feasible():
    f=[{'horizon_h':h,'mode':'hybrid_no_cleaning','ood':{'flag':False},'interval_95':[500,520],'scenario_envelope':[490,530]} for h in (24,168,336)]
    s={'sensor':{'quality_warning':False},'anomaly':{'alarms':{}},'forecast':f,'U_ewm':530,'U_nominal_95_interval':[525,535],'measurements':[8,10,90,25,50,55],'age_h':200}; r=integrated(s); assert r['recommended_days'] is not None; assert min(x['total_cost_usd'] for x in r['candidates'])>=0
    s['U_ewm']=440; assert integrated(s)['recommended_days']==0
    s['forecast'][0]['ood']['flag']=True; assert integrated(s)['recommended_days'] is None
def test_headers():
    r=c.get('/'); assert r.headers['x-frame-options']=='DENY'; assert 'frame-ancestors' in r.headers['content-security-policy']
def test_cross_origin(): assert c.post('/v1/maintenance',json={},headers={'Origin':'https://evil.invalid'}).status_code==403
def test_body_limit(): assert c.post('/v1/maintenance',content=b' '*2000001,headers={'Content-Type':'application/json'}).status_code==413
def test_content_type(): assert c.post('/v1/maintenance',content='{}').status_code==415

def test_nonfinite_json_no_500():
    for value in ('NaN','Infinity','1e999'):
        r=c.post('/v1/maintenance',content='{"energy_usd_kWh":'+value+'}',headers={'Content-Type':'application/json'}); assert r.status_code==422,r.text

def test_invalid_origin():
    assert c.post('/v1/maintenance',json={},headers={'Origin':'http://['}).status_code==403

def test_assurance_endpoint():
    a=c.get('/v1/assurance').json(); assert len(a['reference'])==6; assert len(a['shift_calibration'])==3

def test_real_history_maintenance_example():
    rows=pd.read_csv(ROOT/'examples/history_maintenance.csv').to_dict('records'); r=c.post('/v1/integrated-maintenance',json={'rows':rows}); assert r.status_code==200,r.text
    a=r.json(); assert a['decision']['action']=='review_cleaning_schedule'; assert a['decision']['recommended_days']==5
    assert not any(a['state']['anomaly']['alarms'].values())
    assert all(x['screening_envelope'] and x['usable_for_decision'] for x in a['state']['forecast'])
