"""Enumerate hypothetical redundant sensor subsets, local sensitivity only."""
from itertools import combinations
import numpy as np
from .rc8_identifiability import jacobian

CHANNELS=('hot_temperature','cold_temperature','hot_flow','cold_flow')
CASES=((24,False),(24,True),(60,False),(60,True),(0,True))


def layout_stats(full,subset):
    """Always keep four original channels; add selected independent duplicates."""
    cols=[0,1,2,3]+[4+i for i in subset]
    j=full[:,cols,:].reshape(-1,10)
    u,s,_=np.linalg.svd(j[:,7:],full_matrices=False)
    q=u[:,s>s[0]*1e-8]
    f=j[:,:7]-q@(q.T@j[:,:7])
    sv=np.linalg.svd(f,compute_uv=False)
    rank=int(np.sum(sv>max(1e-8,sv[0]*1e-6)))
    return dict(rank=rank,noise_scaled_rank=int(np.sum(sv>=1)),min_singular=float(sv[-1]),
                condition=float(sv[0]/sv[-1]) if rank==7 else None)


def run():
    full={case:jacobian(np.arange(120.),onset=case[0],excite=case[1],redundant=True).reshape(120,8,10) for case in CASES}
    layouts=[]
    for n in range(5):
        for subset in combinations(range(4),n):
            cases=[dict(onset=o,excited=e,**layout_stats(full[o,e],subset)) for o,e in CASES]
            delayed=[c for c in cases if c['onset']>0]
            layouts.append(dict(duplicates=[CHANNELS[i] for i in subset],count=n,cases=cases,
                worst_delayed_rank=min(c['rank'] for c in delayed),worst_delayed_noise_rank=min(c['noise_scaled_rank'] for c in delayed),
                worst_delayed_min_singular=min(c['min_singular'] for c in delayed),
                from_start_rank=cases[-1]['rank']))
    best=[]
    for n in range(5):
        a=max((v for v in layouts if v['count']==n),key=lambda v:(v['worst_delayed_rank'],v['worst_delayed_noise_rank'],v['worst_delayed_min_singular']))
        best.append(a)
    return dict(scope='Local synthetic audit, ideal independent duplicate instruments at equal noise; no cost, installation or global identifiability claim',
                cases=[dict(onset=o,excited=e) for o,e in CASES],layouts=layouts,best_per_count=best)
