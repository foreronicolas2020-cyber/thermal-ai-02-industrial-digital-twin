import numpy as np
from app.rc8_diagnosis import features,dataset,metrics,thresholds,abstention,SPLITS,FEATURE_NAMES
def test_features():
    x=features([[70,41,8,10]],336)
    assert x.shape==(1,len(FEATURE_NAMES))
    assert abs(x[0,7])<1e-10
def test_reproducible():
    a=dataset([123],100);b=dataset([123],100)
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
def test_disjoint():
    assert len(set().union(*map(set,SPLITS.values())))==sum(map(len,SPLITS.values()))
def test_perfect_metrics():
    y=np.stack([np.arange(7)%2==0,np.arange(7)%2==1])
    x=metrics(y,y.astype(float),.5)
    assert x["macro_f1"]==x["exact_match"]==1
def test_thresholds():
    y=np.array([[0],[1]])
    t=thresholds(y,np.array([[.2],[.8]]))
    assert .2<t[0]<=.8
def test_abstention():
    y=np.array([[True,False]])
    x=abstention(y,np.array([[.9,.5]]),.1)
    assert x["label_acceptance"]==.5 and x["complete_case_acceptance"]==0


def test_absent_positive_labels():
    y=np.zeros((2,7),dtype=bool)
    x=metrics(y,y.astype(float),.5)
    assert x["macro_f1"]==0 and x["exact_match"]==1
    assert all(v["support"]==0 and v["average_precision"] is None for v in x["labels"])
