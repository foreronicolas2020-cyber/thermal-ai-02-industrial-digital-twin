import numpy as np
import pytest
from app.rc8_physics import resistance, exchanger, simulate, summary
from app.engine import duty
from app.monte_carlo import ParameterSpec

@pytest.mark.parametrize("r", [0,.0001,.0012])
def test_nominal_parity(r):
    assert exchanger(1/(1/650+r))["Q_kW"] == pytest.approx(duty(r),rel=1e-12)

def test_balance_and_bounds():
    x=simulate(10000,42)
    qh=8*4180*(90-x["hot_out_C"])/1000
    qc=10*4180*(x["cold_out_C"]-25)/1000
    np.testing.assert_allclose(qh,qc,rtol=1e-12)
    assert np.all((x["effectiveness"]>0)&(x["effectiveness"]<1))
    assert np.all((x["hot_out_C"]>25)&(x["cold_out_C"]<90))

def test_equal_capacity():
    x=exchanger(650,mh=8,mc=8)
    n=650*80/(8*4180)
    assert x["effectiveness"]==pytest.approx(n/(1+n))

def test_kinetic_limits():
    assert resistance(.0002,.0012,.0008,0)==pytest.approx(.0002)
    assert resistance(0,.0012,.0008,1e9)==pytest.approx(.0012)
    assert resistance(.0002,.0012,0,100)==pytest.approx(.0002)

def test_fixed_case():
    specs=tuple(ParameterSpec(v,v) for v in (650,.0012,.0008,.1))
    x=simulate(20,42,0,specs)
    assert np.all(x["U"]==650)
    assert summary(x["U"])["std"]==0

def test_reproducible():
    a,b=simulate(500,3),simulate(500,3)
    for key in a:
        np.testing.assert_array_equal(a[key],b[key])

@pytest.mark.parametrize("hours", [-1,float("nan"),float("inf")])
def test_invalid_time(hours):
    with pytest.raises(ValueError):
        simulate(10,42,hours)

def test_summary():
    s=summary([1,2,3])
    assert s["mean"]==2 and s["p05"]<=s["p50"]<=s["p95"]
    assert s["mean_se"]==pytest.approx(1/np.sqrt(3))

@pytest.mark.parametrize("u,mh,mc", [(650.,8.,10.), (np.array([550.,650.,750.]),8.,10.), (650.,np.array([8.,10.,12.]),10.), (np.array([[550.],[650.]]),np.array([8.,10.,12.]),10.)])
def test_broadcast_parity(u,mh,mc):
    result=exchanger(u,mh,mc)
    ub,hb,cb=np.broadcast_arrays(u,mh,mc)
    expected=np.array([duty(1/float(v)-1/650,float(h),float(c)) for v,h,c in zip(ub.flat,hb.flat,cb.flat)]).reshape(ub.shape)
    np.testing.assert_allclose(result["Q_kW"],expected,rtol=1e-10)
    assert np.shape(result["effectiveness"])==ub.shape
    np.testing.assert_allclose(hb*4180*(90-result["hot_out_C"]),cb*4180*(result["cold_out_C"]-25),rtol=1e-12)

def test_near_equal_capacity():
    result=exchanger(650.,mh=np.array([8.,8.+1e-10,8.001]),mc=8.)
    assert np.all(np.isfinite(result["effectiveness"]))
    assert result["effectiveness"][0]==pytest.approx(result["effectiveness"][1],rel=1e-9)

def test_invalid_mixed_input():
    with pytest.raises(ValueError):
        exchanger(650.,mh=np.array([8.,0.]))
