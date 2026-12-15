import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_nominal_confirmation import frozen,confirm
from app.rc8_fouling_ood import run as explore
from app.rc8_correlated_sensors import run as sensors
if __name__=='__main__':
    p=Path('rc8-results');p.mkdir(exist_ok=True)
    fit=frozen();a=confirm(fit)
    (p/'nominal-confirmation.json').write_text(json.dumps(a,indent=2,allow_nan=False))
    print('NOMINAL_CONFIRMATION',json.dumps(dict(plan=a['plan'],n=a['n'],paired=a['paired'],baseline_f1=a['baseline']['metrics']['macro_f1'],robust_f1=a['robust']['metrics']['macro_f1'],noninferiority=a['noninferiority'],brier_gate=a['brier_gate'],baseline_brier=a['baseline']['mean_brier'],robust_brier=a['robust']['mean_brier']),allow_nan=False),flush=True)
    b=explore(fit[1]);c=sensors()
    for name,obj in [('fouling-ood',b),('correlated-sensors',c)]:
        (p/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))
    print('FOULING_OOD',json.dumps(dict(counts=b['counts'],policy={k:v for k,v in b['policy']['selected'].items() if k!='groups'},test={g:dict(fouling_f1_base=v['baseline']['metrics']['labels'][2]['f1'],fouling_f1_physical=v['physical']['metrics']['labels'][2]['f1'],delta=v['fouling_f1_delta'],screen=v['screen'],selective=v['selective'],ungated=v['ungated']) for g,v in b['test'].items()}),allow_nan=False))
    print('CORRELATED_SENSORS',json.dumps(c['pareto'],allow_nan=False))
