"""Vectorized synthetic countercurrent exchanger and fouling trajectories."""
import numpy as np
from .monte_carlo import sample_parameters, DEFAULT_SPECS

def resistance(r0, r_inf, k, hours):
    r0, r_inf, k, hours = np.broadcast_arrays(*map(lambda x: np.asarray(x, dtype=float), (r0,r_inf,k,hours)))
    if not np.all(np.isfinite([r0,r_inf,k,hours])) or np.any((r0<0)|(r_inf<0)|(k<0)|(hours<0)):
        raise ValueError("Invalid kinetic inputs")
    return r0 + (r_inf-r0)*(-np.expm1(-k*hours))

def exchanger(u, mh=8., mc=10., hi=90., ci=25., area=80., cp=4180.):
    u,mh,mc,hi,ci,area,cp = np.broadcast_arrays(*map(lambda x: np.asarray(x,dtype=float),(u,mh,mc,hi,ci,area,cp)))
    if not np.all(np.isfinite([u,mh,mc,hi,ci,area,cp])) or np.any((u<=0)|(mh<=0)|(mc<=0)|(hi<=ci)|(area<=0)|(cp<=0)):
        raise ValueError("Invalid exchanger inputs")
    ch,cc=mh*cp,mc*cp
    cmin,cmax=np.minimum(ch,cc),np.maximum(ch,cc)
    cr=cmin/cmax
    ntu=u*area/cmin
    z=-np.expm1(-ntu*(1-cr))
    eps=np.divide(z,1-cr+cr*z,out=np.array(ntu/(1+ntu), dtype=float, copy=True),where=abs(1-cr)>1e-8)
    q=eps*cmin*(hi-ci)
    return {"U":u,"Q_kW":q/1000,"hot_out_C":hi-q/ch,"cold_out_C":ci+q/cc,"effectiveness":eps}

def simulate(n, seed, hours=336., specs=DEFAULT_SPECS):
    """No cleaning within forecast; initially clean exchanger."""
    u0,ri,k,residual=sample_parameters(n,seed,specs).T
    rf=resistance(0.,ri,k,hours)
    result=exchanger(1/(1/u0+rf))
    return {**result,"Rf":rf,"clean_U":u0,"R_inf":ri,"k_per_h":k,"cleaning_residual":residual}

def summary(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite nonempty vector")
    return dict(mean=float(x.mean()),std=float(x.std()),p05=float(np.quantile(x,.05)),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)),mean_se=float(x.std(ddof=1)/np.sqrt(x.size)) if x.size>1 else None)
