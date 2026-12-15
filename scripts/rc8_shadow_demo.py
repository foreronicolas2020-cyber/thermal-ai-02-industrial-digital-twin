"""Synthetic end-to-end replay of original twin + shadow diagnostic safeguards."""
import json,sys,os
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from app.rc8_physics import exchanger,resistance
from app.rc8_shadow import Profile,Supervisor,Diagnostic,manifest
ROOT=Path(__file__).resolve().parents[1]
CASES=('nominal','restriction','fouling','sensor_bias','extreme_noise','missing_commands','gap')
HORIZONS=(24,168,336)


def campaign(case,seed,n=600):
    rng=np.random.default_rng(seed);t=np.arange(n)
    on=t>=240;mh0=8+.3*np.sin(t/24);mc0=10+.4*np.cos(t/48)
    hi=90+1.2*np.sin(t/24);ci=25+.5*np.cos(t/48)
    mh=mh0/np.sqrt(1+1.5*on*(case=='restriction'));mc=mc0.copy()
    rf=resistance(.00002,.0012,.0008,t+2*np.maximum(t-240,0)*(case=='fouling'))
    u=1/(1/650+rf);f=exchanger(u,mh,mc,hi,ci)
    x=np.column_stack([f['hot_out_C'],f['cold_out_C'],mh,mc])
    measured=x+rng.normal(0,np.array([.15,.15,.04,.05]),x.shape)*np.where(on[:,None]&(case=='extreme_noise'),3.,1.)
    measured+=on[:,None]*np.array([2.,-1.,.5,0])*(case=='sensor_bias')
    start=datetime(2026,1,1,tzinfo=timezone.utc)
    rows=[]
    for j in range(n):
        if case=='gap' and j==260:continue
        ho,co,h,c=measured[j]
        rows.append((j,dict(timestamp=(start+timedelta(hours=j)).isoformat(),cleaning_event=j==0,
            m_hot_kg_s=float(h),m_cold_kg_s=float(c),T_hot_in_C=float(hi[j]),T_cold_in_C=float(ci[j]),
            T_hot_out_C=float(ho),T_cold_out_C=float(co),
            m_hot_command_kg_s=None if case=='missing_commands' else float(mh0[j]),m_cold_command_kg_s=float(mc0[j]))))
    return rows,u


def run():
    p=Path('rc8-results');p.mkdir(exist_ok=True)
    diag=Diagnostic();cases={};all_events=[]
    for i,case in enumerate(CASES):
        rows,u=campaign(case,121000+i);s=Supervisor(Profile(case,80,650,4180,'water','water','countercurrent'),diag)
        counts=Counter();reasons=Counter();diagnoses=Counter();accepted={h:[] for h in HORIZONS};eligible=Counter()
        for j,row in rows:
            e=s.ingest(row);e['source_hour']=j;all_events.append(e)
            assert not e['action_allowed'] and e['maintenance_recommendation'] is None
            counts[e['status']]+=1;reasons.update(e['reasons'])
            if 'diagnosis' in e:diagnoses[e['diagnosis']['status']]+=1
            if j>=72 and j%24==0:
                for h in HORIZONS:
                    if j+h<len(u):eligible[h]+=1
                for f in e.get('forecast',[]):
                    h=f['horizon_h']
                    if j+h<len(u):accepted[h].append((f['predicted_U'],float(u[j+h]),f['interval_95']))
        scores={}
        for h,vals in accepted.items():
            errors=[a-b for a,b,_ in vals]
            scores[str(h)]=dict(eligible=eligible[h],accepted=len(vals),rmse=float(np.sqrt(np.mean(np.square(errors)))) if vals else None,
                               coverage=float(np.mean([lo<=b<=hi for _,b,(lo,hi) in vals])) if vals else None)
        cases[case]=dict(events=len(rows),statuses=dict(counts),reasons=dict(reasons),diagnoses=dict(diagnoses),forecast_descriptive=scores)
    # Known RC7.2 synthetic repository example, positive integration smoke only.
    # Its timestamps are explicitly interpreted as UTC for this fixture only.
    fixture=Supervisor(Profile('legacy_maintenance_fixture',80,650,4180,'water','water','countercurrent'),cadence_h=8)
    table=pd.read_csv(ROOT/'examples/history_maintenance.csv')
    for row in table.to_dict('records'):
        row['timestamp']=pd.Timestamp(row['timestamp'],tz='UTC').isoformat()
        row['cleaning_event']=bool(row['cleaning_event'])
        row['m_hot_command_kg_s']=None;row['m_cold_command_kg_s']=None
        e=fixture.ingest(row)
    assert len(e['forecast'])==3 and not e['action_allowed']
    assert e['diagnosis']['status']=='unavailable'
    summary=dict(scope='Seven synthetic engineering smoke scenarios, not independent statistical/industrial validation',
                 case_counts=cases,events=len(all_events),automatic_actions=0,legacy_fixture=dict(scope='Known synthetic positive smoke, excluded from new replay metrics',final_event=e),manifest=manifest(ROOT),revision=os.getenv('GITHUB_SHA','not_recorded'))
    (p/'shadow-events.jsonl').write_text(''.join(json.dumps(e,allow_nan=False)+'\n' for e in all_events))
    (p/'shadow-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('SHADOW_SUMMARY',json.dumps(summary,allow_nan=False))
if __name__=='__main__':run()
