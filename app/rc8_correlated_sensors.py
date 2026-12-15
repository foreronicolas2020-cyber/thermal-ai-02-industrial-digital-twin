"""Local sensor-layout sensitivity with correlated noise and illustrative costs."""
from itertools import combinations
import numpy as np
from .rc8_identifiability import jacobian
from .rc8_sensor_layouts import CHANNELS,CASES

CORRELATIONS=(0.,.3,.6,.9)
TEMPORAL=(0.,.5)
# Illustrative relative instrument cost units; not vendor quotes or plant costs.
COSTS={'equal':(1.,1.,1.,1.),'flow_expensive':(1.,1.,2.5,2.5),'temperature_expensive':(2.5,2.5,1.,1.)}


def whiten(j,subset,rho,phi):
    """Input J already standardized by marginal sigma.
    Spatial correlation only between original and its duplicate; AR(1) time noise.
    Separable covariance; solve spatial Cholesky then temporal innovations.
    """
    if not 0<=rho<1 or not 0<=phi<1:raise ValueError('invalid correlation')
    idx=[0,1,2,3]+[4+i for i in subset];a=j[:,idx,:]
    corr=np.eye(len(idx))
    for k,i in enumerate(subset):corr[i,4+k]=corr[4+k,i]=rho
    L=np.linalg.cholesky(corr);z=np.linalg.solve(L,a)
    out=z.copy();out[1:]=(z[1:]-phi*z[:-1])/np.sqrt(1-phi**2)
    return out.reshape(-1,j.shape[-1])


def stats(j):
    u,s,_=np.linalg.svd(j[:,7:],full_matrices=False);q=u[:,s>s[0]*1e-8]
    f=j[:,:7]-q@(q.T@j[:,:7]);sv=np.linalg.svd(f,compute_uv=False)
    rank=int((sv>max(1e-8,sv[0]*1e-6)).sum())
    return dict(rank=rank,noise_rank=int((sv>=1).sum()),minimum=float(sv[-1]),condition=float(sv[0]/sv[-1]) if rank==7 else None)


def pareto(rows,cost):
    def dominates(a,b):
        aa=(a['worst_rank'],a['worst_noise_rank'],a['worst_minimum']);bb=(b['worst_rank'],b['worst_noise_rank'],b['worst_minimum'])
        ac=a['costs'][cost];bc=b['costs'][cost]
        return ac<=bc and all(x>=y for x,y in zip(aa,bb)) and (ac<bc or any(x>y for x,y in zip(aa,bb)))
    return [a for a in rows if not any(dominates(b,a) for b in rows if a is not b)]


def run():
    full={case:jacobian(np.arange(120.),onset=case[0],excite=case[1],redundant=True).reshape(120,8,10) for case in CASES}
    rows=[]
    for n in range(5):
        for subset in combinations(range(4),n):
            cases=[]
            for (onset,excite),j in full.items():
                for rho in CORRELATIONS:
                    for phi in TEMPORAL:
                        cases.append(dict(onset=onset,excite=excite,rho=rho,phi=phi,**stats(whiten(j,subset,rho,phi))))
            delay=[a for a in cases if a['onset']>0]
            rows.append(dict(duplicates=[CHANNELS[i] for i in subset],count=n,
                costs={k:sum(v[i] for i in subset) for k,v in COSTS.items()},
                worst_rank=min(a['rank'] for a in delay),worst_noise_rank=min(a['noise_rank'] for a in delay),
                worst_minimum=min(a['minimum'] for a in delay),from_start_rank=min(a['rank'] for a in cases if a['onset']==0),cases=cases))
    fronts={k:[{x:v for x,v in a.items() if x!='cases'} for a in pareto(rows,k)] for k in COSTS}
    return dict(scope='Local illustrative cost units and separable correlation model; no hardware recommendation or empirical pricing',
                spatial_correlations=CORRELATIONS,temporal_ar1=TEMPORAL,cost_scenarios=COSTS,layouts=rows,pareto=fronts)
