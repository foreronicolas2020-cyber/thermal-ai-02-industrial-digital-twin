"""Calibrate on dedicated synthetic shift campaigns, never on final audit campaigns."""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'models/assurance.json'; c=json.loads(p.read_text())
d=pd.read_csv(ROOT/'audit/shift_calibration/stress_predictions.csv'); d['err']=(d.pred-d.truth).abs(); c['shift_calibration']={}
for h,g in d.dropna(subset=['err']).groupby('horizon'):
    q=max(float(np.quantile(x.err,.95,method='higher')) for _,x in g.groupby('scenario'))
    c['shift_calibration'][str(h)]={'half_width':max(q,c['intervals']['hybrid_no_cleaning'][str(h)]),'n':len(g),'scenarios':g.groupby('scenario').size().to_dict()}
p.write_text(json.dumps(c,indent=2)); print(json.dumps(c['shift_calibration'],indent=2))
