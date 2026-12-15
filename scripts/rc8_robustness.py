import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_robustness import evaluate,aggregate
if __name__=="__main__":
    records=[r for seed in (81001,81011,81021,81031) for s in (0.,.25,.5,1.) for r in evaluate(seed,s)]
    result=dict(scope="Synthetic independent campaigns; frozen deployed model; no retraining",records=records,summary=aggregate(records))
    p=Path("rc8-results");p.mkdir(exist_ok=True)
    (p/"robustness.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result["summary"],allow_nan=False))
