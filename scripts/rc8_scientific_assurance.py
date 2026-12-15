import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_scientific_assurance import *
from app.rc8_reliability import evaluate
from app.assurance import calibration
if __name__=="__main__":
    assert not set(CONFIRM_SEEDS).intersection(*( [set().union(*SPLITS.values())] ))
    p=Path("rc8-results")
    data=json.loads((p/"reliability.json").read_text())
    old={h:calibration()["intervals"]["hybrid_no_cleaning"][str(h)] for h in FROZEN_MODELS}
    groups=audit(data,old)
    def confirm():
        return [r for seed in CONFIRM_SEEDS for r in evaluate(seed,"nominal",0.) if r["horizon"]==336]
    first=confirm(); second=confirm()
    equivalent(first,second)
    stats=campaign_stats(first,FROZEN_MODELS[336],FROZEN_WIDTHS[336])
    result=dict(scope="Independent synthetic confirmation; no retuning",groups=groups,
        confirmation=stats,confirmatory_records=first,old_widths=old,
        reproducibility=dict(same_runner_repeat=True,rtol=1e-8,atol=1e-8))
    (p/"scientific-assurance.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("CONFIRMATION",json.dumps(stats))
    print("AUDIT_GROUPS",json.dumps(groups,separators=(",",":")))
