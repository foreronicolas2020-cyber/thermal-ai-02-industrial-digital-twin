import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_diagnosis import run
if __name__=="__main__":
    out=run()
    p=Path("rc8-results");p.mkdir(exist_ok=True)
    (p/"diagnosis.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print("DIAGNOSIS",json.dumps(out,allow_nan=False))
