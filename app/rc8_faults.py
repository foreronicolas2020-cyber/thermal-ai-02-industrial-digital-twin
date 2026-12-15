"""Synthetic coupled process and instrumentation fault scenarios."""
import numpy as np
from .monte_carlo import sample_parameters
from .rc8_physics import resistance, exchanger
from .rc8_instrumentation import observe

FAULT_NAMES=("hot_restriction","cold_restriction","accelerated_fouling","hot_temperature_bias","cold_temperature_bias","hot_flow_bias","cold_flow_bias")

def scenarios(n, seed, hours=336., probability=.2):
    """Independent Bernoulli fault occurrence, illustrative severity priors.
    Restriction assumes a fixed available pressure head and increased hydraulic
    resistance, with turbulent quadratic pressure loss. No pump curve is fitted.
    """
    if not np.isfinite(probability) or not 0<=probability<=1:
        raise ValueError("Invalid fault probability")
    params=sample_parameters(n,seed)
    if not np.isscalar(hours) or not np.isfinite(hours) or hours<0:
        raise ValueError("Expected finite nonnegative scalar hours")
    streams=np.random.SeedSequence(seed).spawn(3)
    rng=np.random.default_rng(streams[0])
    labels=rng.random((n,7))<probability
    severity=rng.uniform(.2,1.,(n,7))*labels
    u0,ri,k,_=params.T
    # R/R_nominal = 1+3s; fixed head implies m/m_nominal = 1/sqrt(1+3s)
    mh=8/np.sqrt(1+3*severity[:,0])
    mc=10/np.sqrt(1+3*severity[:,1])
    rf=resistance(0,ri,k*(1+4*severity[:,2]),hours)
    physical=exchanger(1/(1/u0+rf),mh,mc)
    truth=np.column_stack([physical["hot_out_C"],physical["cold_out_C"],mh,mc])
    baseline=observe(truth,hours,int(streams[1].generate_state(1)[0]))
    signs=np.where(np.random.default_rng(streams[2]).random((n,4))<.5,-1.,1.)
    offsets=severity[:,3:]*signs*np.array([3.,3.,1.,1.])
    measured=baseline["measured"]+offsets
    return {"truth":truth,"measured":measured,"labels":labels,"severity":severity,
            "Rf":rf,"U":physical["U"],"Q_kW":physical["Q_kW"],
            "valid_flow":np.all(measured[:,2:]>0,axis=1)}

