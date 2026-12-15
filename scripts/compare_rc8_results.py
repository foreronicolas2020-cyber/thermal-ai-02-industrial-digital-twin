"""Compare downloaded JSON artifacts across workflow runs."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_scientific_assurance import equivalent
if __name__=="__main__":
    if len(sys.argv)!=3: raise SystemExit("usage: compare_rc8_results.py FIRST.json SECOND.json")
    equivalent(*(json.loads(Path(p).read_text()) for p in sys.argv[1:]))
    print("All fields equivalent: exact structure/discrete fields; float rtol=atol=1e-8")
