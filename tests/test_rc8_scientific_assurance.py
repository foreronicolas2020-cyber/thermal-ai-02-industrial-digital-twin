import pytest
from app.rc8_scientific_assurance import exact_interval,campaign_stats,paired,equivalent,CONFIRM_SEEDS,SPLITS

def test_exact_boundaries():
    assert exact_interval(0,24)[0]==0
    assert 0<exact_interval(24,24)[0]<1
    assert exact_interval(24,24)[1]==1
    assert exact_interval(0,0) is None

def test_campaign_unit():
    a=[dict(seed=1,truth=2,hybrid=2),dict(seed=1,truth=2,hybrid=4),dict(seed=2,truth=2,hybrid=2),dict(seed=3,truth=2,reason="ood")]
    x=campaign_stats(a,"hybrid",1)
    assert x["accepted_campaigns"]==2 and x["covered_campaigns"]==1 and x["coverage"]==.5

def test_paired():
    a=[dict(seed=1,truth=500,hybrid=502,physics=500),dict(seed=2,truth=500,hybrid=500,physics=503)]
    x=paired(a,"physics",1,1,3)
    assert x["old_only"]==x["new_only"]==1 and x["hybrid_recalibrated_covered"]==2

def test_no_overlap():
    assert not set(CONFIRM_SEEDS)&set().union(*SPLITS.values())

def test_equivalence():
    equivalent({"x":[1,2.0,True]},{"x":[1,2.000000001,True]})
    for a,b in [(1,2),(True,1),(1.,1.01),([1],[1,2]),({"a":1},{"b":1})]:
        with pytest.raises(ValueError):equivalent(a,b)
