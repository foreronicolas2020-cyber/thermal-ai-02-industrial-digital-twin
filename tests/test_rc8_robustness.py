import numpy as np
import pytest
from app.rc8_robustness import campaign,score,evaluate,aggregate

def test_score():
    x=score([1,2,3],[2,2,2])
    assert x["rmse"]==pytest.approx(np.sqrt(2/3))
    assert x["mae"]==pytest.approx(2/3)
    assert x["bias"]==0 and x["r2"]==0

def test_empty():
    assert score([],[])["rmse"] is None

def test_reproducible_campaign():
    a,u=campaign(123,.5)
    b,v=campaign(123,.5)
    assert a.equals(b)
    np.testing.assert_array_equal(u,v)

def test_severity():
    a,u=campaign(123,0)
    b,v=campaign(123,1)
    assert v[-1]<u[-1]
    assert b.m_hot_kg_s.mean()<a.m_hot_kg_s.mean()

def test_paired_denominator():
    a=[dict(severity=0,horizon=24,truth=2,hybrid=2,physics=3,persistence=4,covered=True),
       dict(severity=0,horizon=24,truth=3,reason="rejected")]
    row=aggregate(a)[0]
    assert row["rejection_rate"]==.5
    assert row["models"]["physics"]["n"]==1
    assert row["coverage"]==1

def test_frozen_model_smoke():
    a=evaluate(81001,0,n=430)
    assert len(a)==3
    assert all("truth" in r for r in a)
    assert all(("hybrid" in r) != ("reason" in r) for r in a)
