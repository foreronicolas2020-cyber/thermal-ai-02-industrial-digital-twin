import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app.engine import ROOT, FEATURES
from app.history import history_features
client=TestClient(app)
def rows(): return pd.read_csv(ROOT/'examples/history.csv').to_dict('records')
def test_feature_parity():
    d=history_features(rows()); ref=pd.read_csv(ROOT/'data/thermal_ai_02_temporal_features.csv').iloc[:len(d)]
    np.testing.assert_allclose(d[FEATURES].iloc[72:],ref[FEATURES].iloc[72:],rtol=1e-7,atol=1e-8)
def test_history_forecast():
    r=client.post('/v1/history',json={'rows':rows(),'scheduled_cleaning':True}); assert r.status_code==200,r.text
    a=r.json(); assert len(a['forecast'])==3; assert a['age_h']==199; assert len(a['history'])==200
    assert a['U_nominal_95_interval'][0]<a['sensor']['U']<a['U_nominal_95_interval'][1]
def test_warmup():
    r=client.post('/v1/history',json={'rows':rows()[:20]}); assert r.status_code==200; assert r.json()['forecast'] is None
def test_gap():
    r=client.post('/v1/history',json={'rows':rows()[:5]+rows()[6:10]}); assert r.status_code==422
def test_unknown_cycle():
    a=rows(); a[0]['cleaning_event']=False; assert client.post('/v1/history',json={'rows':a}).status_code==422
def test_cleaning_reset():
    a=rows(); a[-10]['cleaning_event']=True; r=client.post('/v1/history',json={'rows':a}); assert r.status_code==200; assert r.json()['age_h']==9; assert r.json()['forecast'] is None
def test_prefix_invariance():
    a=rows(); left=history_features(a[:120]); right=history_features(a)
    pd.testing.assert_frame_equal(left[FEATURES],right[FEATURES].iloc[:120])
def test_current_bad_balance_blocks_forecast():
    a=rows(); a[-1]['T_hot_out_C']+=3
    r=client.post('/v1/history',json={'rows':a,'scheduled_cleaning':True}); assert r.status_code==200,r.text; assert r.json()['forecast'] is None; assert r.json()['warnings']
