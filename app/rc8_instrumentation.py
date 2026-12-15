"""Synthetic instrumentation faults. Truth is separate from observations."""
from numbers import Integral
import numpy as np

CHANNELS = ("hot_out_C", "cold_out_C", "hot_flow_kg_s", "cold_flow_kg_s")

def observe(truth, hours, seed, noise_std=(.15,.15,.04,.05),
            drift_per_h=(0.,0.,0.,0.), bias=(0.,0.,0.,0.),
            fault_mask=(False,False,False,False)):
    """Independent Gaussian sensor noise; additive drift and bias on selected channels.
    Rows represent observations, hours are elapsed since fault onset.
    Flow observations are not clipped: invalid observations must be flagged.
    """
    x=np.asarray(truth,dtype=float)
    if x.ndim!=2 or x.shape[1]!=4 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty N x 4 truth")
    if np.any(x[:,2:]<=0):
        raise ValueError("True flows must be positive")
    if isinstance(seed,bool) or not isinstance(seed,Integral) or seed<0:
        raise ValueError("Invalid seed")
    t=np.asarray(hours,dtype=float)
    if t.ndim==0:
        t=np.full(len(x),t)
    if t.shape!=(len(x),) or not np.isfinite(t).all() or np.any(t<0):
        raise ValueError("Invalid elapsed hours")
    sigma,drift,bias=map(lambda a:np.asarray(a,dtype=float),(noise_std,drift_per_h,bias))
    if any(a.shape!=(4,) or not np.isfinite(a).all() for a in (sigma,drift,bias)) or np.any(sigma<0):
        raise ValueError("Invalid instrumentation parameters")
    mask=np.asarray(fault_mask)
    if mask.shape!=(4,) or mask.dtype.kind!="b":
        raise ValueError("Expected four boolean fault flags")
    rng=np.random.Generator(np.random.PCG64(seed))
    noise=rng.normal(0.,sigma,size=x.shape)
    systematic=(t[:,None]*drift+bias)*mask
    measured=x+noise+systematic
    if not np.isfinite(measured).all():
        raise ValueError("Nonfinite measurement")
    return {"truth":x.copy(),"measured":measured,"noise":noise,
            "systematic":systematic,"fault_labels":np.broadcast_to(mask,x.shape).copy(),
            "valid_flow":np.all(measured[:,2:]>0,axis=1)}
