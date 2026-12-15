import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_temporal import run
from app.rc8_identifiability import run as identify
if __name__=='__main__':
    p=Path('rc8-results');p.mkdir(exist_ok=True)
    result=run(); ident=identify()
    for name,obj in [('temporal-diagnosis',result),('identifiability',ident)]:
        (p/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))
    print('TEMPORAL_SUMMARY',json.dumps(dict(counts=result['campaign_counts'],paired=result['paired'],same_family_paired=result['same_family_paired'],models={v:{'winner':m['winner'],**{s:{'raw_macro_f1':m[s]['raw']['macro_f1'],'calibrated_macro_f1':m[s]['calibrated']['macro_f1']} for s in ('test','stress')}} for v,m in result['models'].items()}),allow_nan=False))
    print('IDENTIFIABILITY',json.dumps(ident,allow_nan=False))
