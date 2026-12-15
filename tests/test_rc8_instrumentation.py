import numpy as np
import pytest
from app.rc8_instrumentation import observe

TRUTH=np.array([[60.,49.,8.,10.],[59.,50.,8.,10.]])
ZERO=(0.,)*4

def test_no_error():
    x=observe(TRUTH,[0,10],42,noise_std=ZERO)
    np.testing.assert_array_equal(x["measured"],TRUTH)
    assert not x["fault_labels"].any()

def test_seed_reproducibility():
    a,b=observe(TRUTH,0,42),observe(TRUTH,0,42)
    np.testing.assert_array_equal(a["measured"],b["measured"])
    assert not np.array_equal(a["measured"],observe(TRUTH,0,43)["measured"])

def test_simultaneous_bias_and_drift():
    x=observe(TRUTH,[0,10],42,noise_std=ZERO,bias=(1,2,0,0),
              drift_per_h=(.1,-.1,0,0),fault_mask=(True,True,False,False))
    np.testing.assert_allclose(x["measured"]-TRUTH,[[1,2,0,0],[2,1,0,0]])
    assert x["fault_labels"].sum()==4
    np.testing.assert_array_equal(x["truth"],TRUTH)

def test_noise_statistics():
    truth=np.tile(TRUTH[0],(20000,1))
    sigma=np.array([.15,.15,.04,.05])
    x=observe(truth,0,123,noise_std=sigma)
    assert np.all(abs(x["noise"].mean(axis=0))<.04*sigma)
    np.testing.assert_allclose(x["noise"].std(axis=0),sigma,rtol=.03)

def test_bad_flow_flag():
    x=observe(TRUTH,0,42,noise_std=ZERO,bias=(0,0,-9,0),fault_mask=(False,False,True,False))
    assert not x["valid_flow"].any()
    assert np.all(x["measured"][:,2]==-1)

@pytest.mark.parametrize("kwargs",[{"hours":-1},{"hours":[0]},{"seed":-1},{"noise_std":(-1,0,0,0)},{"fault_mask":(1,0,0,0)},{"drift_per_h":(0,0,0,float("nan"))}])
def test_bad_arguments(kwargs):
    args=dict(hours=0,seed=42)
    args.update(kwargs)
    with pytest.raises(ValueError):
        observe(TRUTH,**args)
