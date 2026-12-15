import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_robust_diagnosis import run
from app.rc8_sensor_layouts import run as layouts
from app.rc8_robust_report import render
if __name__=='__main__':
    p=Path('rc8-results');p.mkdir(exist_ok=True)
    result=run(); sensors=layouts()
    for name,obj in [('robust-diagnosis',result),('sensor-layouts',sensors)]:
        (p/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))
    (p/'robust-diagnosis.html').write_text(render(result,sensors),encoding='utf-8')
    summary=dict(winner=result['winner'],counts=result['counts'],gate=result['promotion_gate'],
        confirmation={g:dict(baseline=v['baseline']['metrics']['macro_f1'],robust=v['robust']['metrics']['macro_f1'],paired=v['paired'],
                             baseline_brier=v['baseline']['mean_brier'],robust_brier=v['robust']['mean_brier']) for g,v in result['confirmation'].items()})
    print('ROBUST_DIAGNOSIS',json.dumps(summary,allow_nan=False))
    print('SENSOR_LAYOUTS',json.dumps(sensors['best_per_count'],allow_nan=False))
