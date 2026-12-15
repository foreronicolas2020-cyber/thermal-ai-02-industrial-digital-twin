"""RC8.7A read-only shadow supervisor for the nominal research twin."""
from dataclasses import dataclass
from datetime import datetime,timezone,timedelta
import hashlib,math,sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
from .engine import sensor,FEATURES
from .history import assess_history
from .rc8_faults import FAULT_NAMES
from .rc8_nominal_confirmation import frozen,predict
from .rc8_fouling_ood import data as screen_data,screen_fit,screen_score,features

HOURS=120;MAX_HISTORY=2160
MEASUREMENTS=tuple(FEATURES[:6])
COMMANDS=('m_hot_command_kg_s','m_cold_command_kg_s')
FIELDS=('timestamp','cleaning_event')+MEASUREMENTS+COMMANDS
REFERENCE_MODELS={24:'hybrid',168:'hybrid',336:'physics'}
REFERENCE_WIDTHS={24:2.769079784371911,168:5.170283559038921,336:6.826272739747651}
REFERENCE_AGES=(72,96,120)


@dataclass(frozen=True)
class Profile:
    asset_id:str
    area_m2:float
    clean_U_W_m2K:float
    cp_J_kgK:float
    hot_fluid:str
    cold_fluid:str
    flow_arrangement:str
    def __post_init__(self):
        if not isinstance(self.asset_id,str) or not self.asset_id.strip() or len(self.asset_id)>128:raise ValueError('invalid asset identifier')
        if (self.area_m2,self.clean_U_W_m2K,self.cp_J_kgK,self.hot_fluid,self.cold_fluid,self.flow_arrangement)!=(80.,650.,4180.,'water','water','countercurrent'):
            raise ValueError('asset outside nominal model profile; engineering revalidation required')


def timestamp(v,hourly=True):
    if not isinstance(v,(str,datetime)):raise ValueError('timestamp must be timezone-aware ISO 8601')
    try:t=datetime.fromisoformat(v.replace('Z','+00:00')) if isinstance(v,str) else v
    except ValueError as e:raise ValueError('invalid timestamp') from e
    if t.utcoffset() is None:raise ValueError('timestamp must carry timezone')
    t=t.astimezone(timezone.utc)
    if hourly and (t.minute or t.second or t.microsecond):raise ValueError('timestamp must align to UTC hour')
    return t


def normalize(row):
    if set(row)!=set(FIELDS):raise ValueError('unexpected or missing historian columns')
    t=timestamp(row['timestamp']);b=row['cleaning_event']
    if type(b) is not bool:raise ValueError('cleaning_event must be boolean')
    out={'timestamp':t.isoformat(),'cleaning_event':b}
    for k in MEASUREMENTS+COMMANDS:
        v=row[k]
        if k in COMMANDS and v is None:out[k]=None;continue
        if isinstance(v,bool) or not isinstance(v,(int,float,np.number)) or not math.isfinite(v):raise ValueError('nonfinite or nonnumeric '+k)
        upper=100 if k.startswith('m_') else 150;lower=.001 if k.startswith('m_') else 0
        if not lower<=v<=upper:raise ValueError('measurement outside supported range: '+k)
        out[k]=float(v)
    return t,out


def diagnostic_view(rows,age):
    if age<219 or age>819:return None,'outside_diagnostic_age_support'
    if len(rows)<HOURS:return None,'diagnostic_warmup'
    a=rows[-HOURS:]
    if any(r[k] is None for r in a for k in COMMANDS):return None,'missing_flow_commands'
    order=('T_hot_out_C','T_cold_out_C','m_hot_kg_s','m_cold_kg_s','T_hot_in_C','T_cold_in_C')+COMMANDS
    x=np.array([[r[k] for k in order] for r in a],float)[None,:,:]
    # Explicit domain guards beyond the empirical noise screen.
    lo=np.array([88.,23.8,7.6,9.5]);hi=np.array([92.,26.2,8.4,10.5])
    if np.any(x[:,:,4:]<lo-1e-8) or np.any(x[:,:,4:]>hi+1e-8):return None,'outside_command_or_inlet_support'
    return (x,np.array([age-HOURS+1.])),None


class Diagnostic:
    """Reproduce RC8.6C only; RC8.6D exploratory head is not promoted."""
    def __init__(self):
        self.fit=frozen()[1]
        a,b=screen_data('train'),screen_data('calibration')
        self.screen=screen_fit(a['screen'],b['screen'])
    def __call__(self,x,age):
        full,_,screen=features(x,age)
        score=float(screen_score(self.screen,screen)[0]);threshold=self.screen['threshold']
        if score>threshold:return dict(status='ood_abstained',score=score,threshold=threshold,hypotheses=None)
        _,p,t=predict(self.fit,full)
        return dict(status='experimental_hypotheses',score=score,threshold=threshold,
                    hypotheses=[dict(label=k,probability=float(v),threshold=float(c),flag=bool(v>=c)) for k,v,c in zip(FAULT_NAMES,p[0],t)],
                    notice='Frozen synthetic RC8.6C probabilities with separate experimental RC8.6D shift screen; combined policy not plant validated')


def reference_intervals(forecast,age):
    """Historical RC8.5C nominal calibration only at audited origin ages."""
    if age not in REFERENCE_AGES:return None
    vals=[]
    for f in forecast:
        h=f['horizon_h'];kind=REFERENCE_MODELS[h]
        u=f['predicted_U'] if kind=='hybrid' else f['physics_U'];w=REFERENCE_WIDTHS[h]
        vals.append(dict(horizon_h=h,model=kind,center=u,interval=[u-w,u+w],status='experimental_nominal_campaign_interval'))
    return vals


class Supervisor:
    """Event-time stream processor; no actuator, maintenance scheduling or writes to plant."""
    def __init__(self,profile,diagnostic=None,cadence_h=24):
        if not isinstance(profile,Profile):raise ValueError('explicit asset profile required')
        if type(cadence_h) is not int or not 1<=cadence_h<=24:raise ValueError('invalid cadence')
        self.profile=profile;self.diagnostic=diagnostic;self.cadence=cadence_h
        self.rows=[];self.last=None;self.cycle_start=None;self.previous_alert=None;self.seq=0
    def event(self,t,status,reasons,**kw):
        self.seq+=1
        # State-change logging only; repeated identical alerts are not new alerts.
        key=(status,tuple(sorted(reasons)))
        transition=None
        if status!='not_due' and key!=self.previous_alert:
            transition=dict(previous=self.previous_alert[0] if self.previous_alert else None,current=status)
            self.previous_alert=key
        return dict(asset_id=self.profile.asset_id,event_id=self.seq,timestamp=t.isoformat() if t else None,
                    mode='shadow_read_only',status=status,reasons=reasons,transition=transition,
                    action_allowed=False,maintenance_recommendation=None,**kw)
    def ingest(self,row,as_of=None):
        try:t,x=normalize(row)
        except (ValueError,TypeError) as e:
            # Unknown measurement validity breaks the continuous history.
            self.rows=[];self.cycle_start=None
            return self.event(None,'blocked',['invalid_input'],detail=str(e))
        if as_of is not None:
            now=timestamp(as_of,hourly=False)
            if t>now or now-t>timedelta(hours=2):
                return self.event(t,'blocked',['stale_or_future_timestamp'])
        if self.last is not None and t<=self.last:
            return self.event(t,'blocked',['duplicate_or_out_of_order'])
        gap=self.last is not None and t-self.last!=timedelta(hours=1)
        self.last=t
        if gap:self.rows=[];self.cycle_start=None
        try:s=sensor(*[x[k] for k in MEASUREMENTS])
        except ValueError:
            self.rows=[];self.cycle_start=None
            return self.event(t,'blocked',['invalid_physical_measurements'])
        if x['cleaning_event']:self.rows=[];self.cycle_start=t
        if self.cycle_start is None:
            return self.event(t,'blocked',['gap_requires_new_cleaning_reference' if gap else 'unknown_cleaning_reference'],sensor=s)
        age=int((t-self.cycle_start).total_seconds()/3600)
        if len(self.rows)>=MAX_HISTORY:
            self.rows=[];self.cycle_start=None
            return self.event(t,'blocked',['history_limit_requires_new_cleaning_reference'],sensor=s)
        self.rows.append(x)
        if age<72:
            return self.event(t,'blocked' if s['quality_warning'] else 'warmup', ['forecast_warmup']+(['measurement_quality_warning'] if s['quality_warning'] else []),age_h=age,sensor=s)
        if age%self.cadence and not s['quality_warning']:
            return self.event(t,'not_due',[],age_h=age,sensor=s)
        reasons=[];forecast=[];reference=None
        if s['quality_warning']:reasons.append('measurement_quality_warning')
        if not reasons:
            try:
                state=assess_history(self.rows,False);f=state['forecast']
                if not f:reasons.append('forecast_unavailable')
                elif any(not v.get('usable_for_decision',False) or v['ood']['flag'] or v['clipped'] for v in f):
                    reasons.append('forecast_ood_or_clipped')
                elif state['warnings']:reasons.append('historian_quality_warning')
                elif any(state['anomaly'].get('alarms',{}).values()):reasons.append('legacy_anomaly')
                else:
                    # Preserve original synthetic intervals and identify source separately.
                    forecast=[dict(horizon_h=v['horizon_h'],predicted_U=v['predicted_U'],interval_95=v['interval_95'],
                                   interval_status=v['interval_status'],mode=v['mode']) for v in f]
                    reference=reference_intervals(f,age)
            except (ValueError,KeyError,FileNotFoundError):reasons.append('legacy_model_unavailable_or_invalid')
        view,why=diagnostic_view(self.rows,age)
        if why:diagnosis=dict(status='unavailable',reason=why,hypotheses=None)
        elif self.diagnostic is None:diagnosis=dict(status='unavailable',reason='diagnostic_not_configured',hypotheses=None)
        else:
            try:diagnosis=self.diagnostic(*view)
            except (ValueError,RuntimeError):diagnosis=dict(status='unavailable',reason='diagnostic_error',hypotheses=None)
        if diagnosis['status']=='ood_abstained':reasons.append('diagnostic_ood')
        if diagnosis['status']=='experimental_hypotheses' and any(h['flag'] for h in diagnosis['hypotheses']):
            reasons.append('experimental_fault_hypothesis')
        if diagnosis['status']=='unavailable':reasons.append('diagnostic_unavailable:'+diagnosis['reason'])
        # Never allow operational decisions. Quality/legacy guards suppress even shadow forecast.
        status='review' if reasons and forecast else 'blocked' if reasons else 'monitoring'
        return self.event(t,status,reasons,age_h=age,sensor=s,forecast=forecast,
                          reference_intervals=reference,diagnosis=diagnosis)


def manifest(root):
    root=Path(root);paths=['models/schema.json','models/assurance.json','models/bundle.joblib','app/engine.py','app/history.py','app/assurance.py','app/rc8_diagnosis.py','app/rc8_temporal.py','app/rc8_physics.py','app/monte_carlo.py','app/rc8_nominal_confirmation.py','app/rc8_robust_diagnosis.py','app/rc8_fouling_ood.py','app/rc8_shadow.py']
    return dict(sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths},runtime={'python':sys.version.split()[0],**{k:version(k) for k in ('numpy','pandas','scikit-learn','joblib','scipy')}})
