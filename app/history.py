"""Causal inference features, matching phase 2/3 notebooks."""
import numpy as np
import pandas as pd
from .engine import sensor, FEATURES, forecast, anomaly


def history_features(rows):
    d = pd.DataFrame(rows)
    ts = pd.to_datetime(d.timestamp, utc=True)
    if not ts.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError('History must be ordered, unique and hourly')
    if not bool(d.cleaning_event.iloc[0]):
        raise ValueError('First row must mark a known cleaning event (cycle age zero)')
    cycle = d.cleaning_event.cumsum()
    vals = []
    for i, x in enumerate(d[FEATURES[:6]].to_numpy(dtype=float)):
        try:
            s = sensor(*x)
            # Analytic temperature Jacobian: fixed flows, independent sensor errors.
            mh,mc,hi,ci,ho,co=x
            ch,cc=mh*4180,mc*4180; cm=min(ch,cc); cr=cm/max(ch,cc)
            wh=cc**2/(ch**2+cc**2); wc=1-wh
            q=s['Q_kW']*1000; delta=hi-ci; e=q/(cm*delta)
            dq=np.array([wh*ch,-wc*cc,-wh*ch,wc*cc])
            de=dq/(cm*delta)-e*np.array([1,-1,0,0])/delta
            jac=cm/80*de/((1-e)*(1-cr*e))
            # Preserve the original training feature for ordinary measurements.
            try:
                fd=[]
                for j in range(2,6):
                    xp,xm=x.copy(),x.copy(); xp[j]+=.001; xm[j]-=.001
                    fd.append((sensor(*xp)['U']-sensor(*xm)['U'])/.002)
                jac=fd
            except ValueError:
                pass
            vals.append((s['U'], .15*np.linalg.norm(jac), s['Q_loss_kW'], s['balance_z']))
        except ValueError as e:
            raise ValueError(f'Invalid measurement at row {i+1}: {e}') from e
    d[['U_raw','U_est_W_m2K_std','Q_loss_est_kW','balance_z']] = np.asarray(vals)
    d['U_ewm'] = d.U_raw.groupby(cycle).transform(lambda s: s.ewm(span=12, adjust=False).mean())
    d['Rf_ewm'] = 1/d.U_ewm - 1/650
    d['age_h'] = d.groupby(cycle).cumcount()
    d['health_ewm_pct'] = 100*d.U_ewm/650
    for col in ['U_ewm','Rf_ewm','Q_loss_est_kW']:
        g = d[col].groupby(cycle)
        for lag in [1,6,24,72]: d[f'{col}_lag{lag}'] = g.shift(lag)
        for w in [6,24,72]:
            d[f'{col}_mean{w}'] = g.transform(lambda s: s.rolling(w,min_periods=w).mean())
            d[f'{col}_std{w}'] = g.transform(lambda s: s.rolling(w,min_periods=w).std())
        d[f'{col}_slope24'] = (d[col]-g.shift(24))/24
    return d


def assess_history(rows, scheduled):
    d = history_features(rows)
    last = d.iloc[-1]
    s = sensor(*last[FEATURES[:6]].to_numpy(dtype=float))
    age = int(last.age_h)
    features = last[FEATURES].to_numpy(dtype=float)
    # Instrument inconsistency should not be silently interpreted as fouling.
    warnings = []
    if s['quality_warning']: warnings.append('Current measurements or clean reference require review')
    if (d.balance_z.tail(73).abs()>3).any(): warnings.append('Recent history contains energy balance warnings')
    if age < 72: warnings.append('At least 73 hourly observations since cleaning are needed for ML features')
    if scheduled and age >= 1800: warnings.append('Age exceeds nominal cleaning schedule')
    result = None
    if not s["quality_warning"] and age >= 72 and (not scheduled or age < 1800) and np.isfinite(features).all() and (d.balance_z.tail(73).abs()>3).mean() <= .05:
        try:
            result = forecast(dict(zip(FEATURES, features)), scheduled)
        except ValueError as e:
            warnings.append(str(e))
    return {'timestamp':str(last.timestamp),'measurements':last[FEATURES[:6]].astype(float).tolist(),'age_h':age,'sensor':s,'U_ewm':float(last.U_ewm), 'U_nominal_95_interval':[float(s['U']-1.96*last.U_est_W_m2K_std),float(s['U']+1.96*last.U_est_W_m2K_std)],'forecast':result,'anomaly':anomaly(s,age) if age<1800 else {'alarms':{'reference_age_exceeded':True}},'warnings':warnings,'history':[{'timestamp':str(r.timestamp),'U':float(r.U_ewm)} for r in d.tail(720).itertuples()]}
