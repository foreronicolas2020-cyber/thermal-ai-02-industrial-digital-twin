"""Local CSV replay; outputs never sent to external systems."""
import argparse,csv,json,sys,os
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.rc8_shadow import Profile,Supervisor,Diagnostic,FIELDS,COMMANDS,MEASUREMENTS,manifest

ROOT=Path(__file__).resolve().parents[1]


def read_csv(path):
    with open(path,newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        if len(r.fieldnames or [])!=len(FIELDS) or set(r.fieldnames or [])!=set(FIELDS):raise ValueError('CSV must use exact documented header')
        for row in r:
            try:
                if set(row)!=set(FIELDS):raise ValueError('unexpected CSV fields')
                if row['cleaning_event'].strip().lower() not in ('true','false','1','0'):raise ValueError('invalid cleaning_event')
                row['cleaning_event']=row['cleaning_event'].strip().lower() in ('true','1')
                for k in MEASUREMENTS+COMMANDS:
                    row[k]=None if k in COMMANDS and not row[k].strip() else float(row[k])
            except (ValueError,AttributeError,TypeError):
                # Reject the row via strict supervisor validation; no silent imputation.
                row={'invalid_csv_row':True}
            yield row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',required=True);p.add_argument('--profile',required=True);p.add_argument('--output',required=True)
    p.add_argument('--cadence',type=int,default=24);p.add_argument('--diagnosis',action='store_true')
    args=p.parse_args()
    profile=Profile(**json.loads(Path(args.profile).read_text()))
    sup=Supervisor(profile,Diagnostic() if args.diagnosis else None,args.cadence)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    counts=Counter();reasons=Counter();n=0
    with (out/'events.jsonl').open('w',encoding='utf-8') as f:
        for row in read_csv(args.csv):
            event=sup.ingest(row);n+=1;counts[event['status']]+=1;reasons.update(event['reasons'])
            f.write(json.dumps(event,allow_nan=False)+'\n')
    summary=dict(scope='Local historical replay, no live connection or production decisions',events=n,status=dict(counts),reasons=dict(reasons),
                 manifest=manifest(ROOT),revision=os.getenv('GITHUB_SHA','not_recorded'),diagnosis_enabled=args.diagnosis)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,allow_nan=False))
if __name__=='__main__':main()
