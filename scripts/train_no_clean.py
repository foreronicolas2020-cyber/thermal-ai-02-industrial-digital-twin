import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.engine import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
b=bundle(); d=pd.read_csv(ROOT/'data/thermal_ai_02_temporal_features.csv'); b['no_clean']={}
for h in HORIZONS:
 a=d[d[f'eligible_no_clean_{h}h'] & (d.split=='train')]; y=a[f'target_U_{h}h']; b['no_clean'][h]=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(a[FEATURES],y-physics(a,h,False))
joblib.dump(b,ROOT/'models/bundle.joblib')
