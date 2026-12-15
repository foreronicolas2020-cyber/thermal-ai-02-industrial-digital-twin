"""Local, noise-scaled sensitivity audit; hypothetical sensor layouts, not plant proof."""
import numpy as np
from .rc8_physics import resistance,exchanger
from .rc8_faults import FAULT_NAMES

PARAMETERS=FAULT_NAMES+('clean_U','R_inf','k_per_h')
# Dimensionless coordinates: one unit = stated physical change.
SCALES=np.array([.2,.2,.2,1.,1.,.3,.3,100.,.0004,.0004])
POINT=np.array([.3,.3,.3,0.,0.,0.,0.,650.,.0012,.0008])


def outputs(q,t,onset=36,excite=True,redundant=False):
    """Known onset and flow commands for local audit only; biases signed.
    Independent redundant instruments are assumed fault-free, with equal noise.
    """
    sh,sc,sf,bh,bc,bmh,bmc,u0,ri,k=q
    t=np.asarray(t,float);active=t>=onset
    mh0=8+.4*np.sin(t/18) if excite else np.full_like(t,8.)
    mc0=10+.5*np.cos(t/22) if excite else np.full_like(t,10.)
    hi=90+2*np.sin(t/17) if excite else np.full_like(t,90.)
    ci=25+1.2*np.cos(t/21) if excite else np.full_like(t,25.)
    mh=mh0/np.sqrt(1+3*sh*active);mc=mc0/np.sqrt(1+3*sc*active)
    rf=resistance(0,ri,k,t+4*sf*np.maximum(t-onset,0))
    f=exchanger(1/(1/u0+rf),mh,mc,hi,ci)
    true=np.column_stack([f['hot_out_C'],f['cold_out_C'],mh,mc])
    observed=true+active[:,None]*np.array([bh,bc,bmh,bmc])
    sigma=np.array([.15,.15,.04,.05])
    if redundant:observed=np.column_stack([observed,true]);sigma=np.tile(sigma,2)
    return (observed/sigma).ravel()


def jacobian(t,onset=36,excite=True,redundant=False,step=1e-4):
    if not 0<step<.1:raise ValueError('invalid finite difference step')
    cols=[]
    for j in range(len(POINT)):
        d=np.zeros_like(POINT);d[j]=SCALES[j]*step
        cols.append((outputs(POINT+d,t,onset,excite,redundant)-outputs(POINT-d,t,onset,excite,redundant))/(2*step))
    return np.column_stack(cols)


def audit(t,onset=36,excite=True,redundant=False):
    j=jacobian(t,onset,excite,redundant);j2=jacobian(t,onset,excite,redundant,step=5e-5)
    # Project fault sensitivities away from unknown physical nuisance directions.
    u,s,_=np.linalg.svd(j[:,7:],full_matrices=False);q=u[:,s>s[0]*1e-8]
    f=j[:,:7]-q@(q.T@j[:,:7]);_,sv,v=np.linalg.svd(f,full_matrices=True)
    rank=int(np.sum(sv>max(sv[0]*1e-6,1e-8)));detect=int(np.sum(sv>=1.))
    return dict(observations=len(t),channels=8 if redundant else 4,onset=onset,excitation=excite,
                singular_values=sv.tolist(),relative_rank=rank,noise_scaled_rank=detect,
                condition=float(sv[0]/sv[-1]) if rank==7 else None,
                residual_column_norms=dict(zip(FAULT_NAMES,np.linalg.norm(f,axis=0).tolist())),
                weakest_direction=dict(zip(FAULT_NAMES,v[-1].tolist())),
                finite_difference_relative_error=float(np.linalg.norm(j-j2)/max(np.linalg.norm(j),1e-12)))


def run():
    t=np.arange(120.)
    return dict(scope='Local linearized sensitivity at one assumed operating point; no global identifiability or sensor procurement claim',
                scales=dict(zip(PARAMETERS,SCALES.tolist())),point=dict(zip(PARAMETERS,POINT.tolist())),
                cases={'snapshot':audit(t[-1:]),'history_constant':audit(t,excite=False),'history_excited':audit(t),
                       'history_excited_redundant':audit(t,redundant=True),'fault_from_start':audit(t,onset=0)})
