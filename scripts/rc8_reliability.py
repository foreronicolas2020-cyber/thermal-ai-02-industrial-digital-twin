import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_reliability import SPLITS,LEVELS,MODES,evaluate,select_models,calibrate,summarize
if __name__=="__main__":
    assert not any(set(a)&set(b) for i,a in enumerate(SPLITS.values()) for b in list(SPLITS.values())[i+1:])
    validation=[r for seed in SPLITS["validation"] for r in evaluate(seed,"nominal",0.)]
    models=select_models(validation)
    calibration=[r for seed in SPLITS["calibration"] for r in evaluate(seed,"nominal",0.)]
    widths=calibrate(calibration,models)
    test=[r for seed in SPLITS["test"] for mode,s in [("nominal",0.)]+[(m,s) for m in MODES[1:] for s in LEVELS] for r in evaluate(seed,mode,s)]
    summary=summarize(test,models,widths)
    result=dict(scope="Experimental nominal campaign-max calibration; shifted cases exploratory; no deployment",splits=SPLITS,models=models,calibration=widths,validation=validation,calibration_records=calibration,test=test,summary=summary)
    p=Path("rc8-results");p.mkdir(exist_ok=True)
    (p/"reliability.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print(json.dumps(dict(models=models,calibration=widths,nominal=[r for r in summary if r["mode"]=="nominal"]),allow_nan=False))
