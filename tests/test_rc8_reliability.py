import numpy as np
import pytest
from app.rc8_reliability import SPLITS,campaign,conformal_width,select_models,calibrate,bootstrap,summarize
def test_disjoint():
    a,b,c=map(set,SPLITS.values())
    assert not (a&b or a&c or b&c)
def test_rank():
    assert conformal_width(range(19))==18
    assert conformal_width(range(18)) is None
def test_modes():
    a,u=campaign(123,"nominal",0)
    b,v=campaign(123,"sensor",.25)
    np.testing.assert_array_equal(u,v)
    assert not a.equals(b)
    c,w=campaign(123,"kinetics",.25)
    assert w[-1]<u[-1]
    d,z=campaign(123,"restriction",.25)
    np.testing.assert_array_equal(u,z)
    assert d.m_hot_kg_s.mean()<a.m_hot_kg_s.mean()
def test_calibration_max():
    rows=[dict(seed=i,mode="nominal",horizon=24,truth=0,hybrid=1,physics=2,persistence=3) for i in range(20)]
    rows.append(dict(rows[0],hybrid=10))
    assert calibrate(rows,{24:"hybrid"})[24]==dict(width=10.,campaigns=20,model="hybrid")
def test_bootstrap_reproducible():
    rows=[dict(seed=i,truth=1,hybrid=1) for i in range(4)]
    assert bootstrap(rows,"hybrid",1)==bootstrap(rows,"hybrid",1)==dict(acceptance=[1.,1.],coverage=[1.,1.])
def test_rejected_summary():
    rows=[dict(seed=1,mode="combined",severity=.1,horizon=24,truth=1,reason="ood")]
    x=summarize(rows,{24:"hybrid"},{24:dict(width=1)})[0]
    assert x["coverage"] is None and x["accepted"]==0 and x["reasons"]=={"ood":1}
def test_selection():
    rows=[dict(seed=1,mode="nominal",horizon=h,truth=2,hybrid=2,physics=3,persistence=4) for h in (24,168,336)]
    assert set(select_models(rows).values())=={"hybrid"}
