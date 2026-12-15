import numpy as np
import pytest
from app.rc8_faults import scenarios
from app.rc8_physics import simulate

def test_nominal_truth():
    x=scenarios(100,42,probability=0)
    ref=simulate(100,42)
    assert not x["labels"].any()
    np.testing.assert_allclose(x["Q_kW"],ref["Q_kW"])
    np.testing.assert_allclose(x["U"],ref["U"])

def test_all_faults():
    x=scenarios(100,42,probability=1)
    assert x["labels"].all()
    assert np.all(x["truth"][:,2]<8)
    assert np.all(x["truth"][:,3]<10)
    assert np.all(x["Rf"]>simulate(100,42)["Rf"])

def test_balance():
    x=scenarios(10000,42)
    h,c,mh,mc=x["truth"].T
    np.testing.assert_allclose(mh*4180*(90-h)/1000,x["Q_kW"],rtol=1e-12)
    np.testing.assert_allclose(mc*4180*(c-25)/1000,x["Q_kW"],rtol=1e-12)
    assert np.all((h>25)&(c<90))

def test_reproducible():
    a,b=scenarios(100,42),scenarios(100,42)
    for key in a:
        np.testing.assert_array_equal(a[key],b[key])

def test_multilabel_prevalence():
    x=scenarios(10000,42,probability=.2)
    np.testing.assert_allclose(x["labels"].mean(axis=0),.2,atol=.02)
    assert np.any(x["labels"].sum(axis=1)>1)

@pytest.mark.parametrize("p",[-.1,1.1,float("nan")])
def test_bad_probability(p):
    with pytest.raises(ValueError):
        scenarios(10,42,probability=p)

@pytest.mark.parametrize("hours",[-1,float("inf"),[1,2]])
def test_bad_time(hours):
    with pytest.raises(ValueError):
        scenarios(10,42,hours=hours)
