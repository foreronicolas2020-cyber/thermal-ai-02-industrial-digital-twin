import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.engine import *
d=pd.read_csv(ROOT/'data/thermal_ai_02_temporal_features.csv'); tr=d[(d.split=='train')&d.feature_ready]; va=d[(d.split=='validation')&d.feature_ready]
keys=FEATURES; med=tr[keys].median(); scale=(tr[keys]-med).abs().median()*1.4826; scale=scale.clip(lower=1e-12)
score=((va[keys]-med)/scale).abs().max(axis=1); c={'ood':{'keys':keys,'median':med.tolist(),'scale':scale.tolist(),'threshold':float(score.quantile(.99))},'intervals':{},'evaluation':[]}
for scheduled,mode in [(True,'hybrid_nominal_schedule'),(False,'hybrid_no_cleaning')]:
 c['intervals'][mode]={}
 for h in HORIZONS:
  col=f'eligible_{h}h' if scheduled else f'eligible_no_clean_{h}h'; y=f'target_U_{h}h'; a=d[d[col]]; v=a[a.split=='validation']; t=a[a.split=='test'];
  def pred(x): return np.clip(physics(x,h,scheduled)+bundle()['forecast' if scheduled else 'no_clean'][h].predict(x[FEATURES]),1e-6,UC)
  err=np.sort(abs(v[y]-pred(v))); q=float(err[min(len(err)-1,int(np.ceil((len(err)+1)*.95))-1)]); c['intervals'][mode][str(h)]=q
  ratio=(RINF-t.Rf_ewm)/(RINF-t.Rf_ewm_lag72); k=-np.log(ratio.where(ratio>0))/72; mask=(((t[keys]-med)/scale).abs().max(axis=1)<=c['ood']['threshold']) & (RINF-t.Rf_ewm_lag72>1e-5) & k.between(.00048,.00112); e=abs(t[y]-pred(t)); c['evaluation'].append(dict(mode=mode,h=h,n_cal=len(v),n_test=len(t),n_in_domain=int(mask.sum()),half_width=q,coverage=float((e[mask]<=q).mean())))
(ROOT/'models/assurance.json').write_text(json.dumps(c,indent=2)); print(json.dumps(c['evaluation'],indent=2))
