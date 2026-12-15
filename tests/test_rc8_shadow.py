import unittest
from unittest.mock import patch
from datetime import datetime,timezone,timedelta
import numpy as np
from app.rc8_shadow import Profile,Supervisor,normalize,timestamp,diagnostic_view,reference_intervals
from app.rc8_physics import exchanger

PROFILE=Profile('test',80,650,4180,'water','water','countercurrent')
START=datetime(2026,1,1,tzinfo=timezone.utc)
F=exchanger(550.,8.,10.,90.,25.)
def row(hour,clean=None,**kw):
    r=dict(timestamp=(START+timedelta(hours=hour)).isoformat(),cleaning_event=(hour==0 if clean is None else clean),
           m_hot_kg_s=8.,m_cold_kg_s=10.,T_hot_in_C=90.,T_cold_in_C=25.,T_hot_out_C=float(F['hot_out_C']),T_cold_out_C=float(F['cold_out_C']),
           m_hot_command_kg_s=8.,m_cold_command_kg_s=10.)
    r.update(kw);return r
def good_state():
    return dict(warnings=[],anomaly={'alarms':{}},forecast=[dict(horizon_h=h,predicted_U=510.,physics_U=515.,interval_95=[505.,515.],
           interval_status='synthetic',mode='hybrid_no_cleaning',usable_for_decision=True,ood={'flag':False},clipped=False) for h in (24,168,336)])

class ShadowTests(unittest.TestCase):
    def test_wrong_asset(self):
        with self.assertRaises(ValueError):Profile('test',90,650,4180,'water','water','countercurrent')
    def test_timestamp(self):
        with self.assertRaises(ValueError):timestamp('2026-01-01T00:00:00')
        with self.assertRaises(ValueError):timestamp('2026-01-01T00:01:00Z')
    def test_schema(self):
        with self.assertRaises(ValueError):normalize(row(0,extra=1))
        with self.assertRaises(ValueError):normalize(row(0,m_hot_kg_s=float('nan')))
        with self.assertRaises(ValueError):normalize(row(0,cleaning_event='False'))
    def test_command_missing_allowed(self):
        _,x=normalize(row(0,m_hot_command_kg_s=None));self.assertIsNone(x['m_hot_command_kg_s'])
    def test_unknown_cleaning(self):
        s=Supervisor(PROFILE);r=s.ingest(row(0,False));self.assertIn('unknown_cleaning_reference',r['reasons'])
    def test_warmup_and_no_action(self):
        s=Supervisor(PROFILE)
        for h in range(72):
            e=s.ingest(row(h));self.assertEqual(e['status'],'warmup');self.assertFalse(e['action_allowed'])
    def test_duplicates_and_order(self):
        s=Supervisor(PROFILE);s.ingest(row(0));s.ingest(row(1))
        self.assertIn('duplicate_or_out_of_order',s.ingest(row(1))['reasons'])
        self.assertIn('duplicate_or_out_of_order',s.ingest(row(0))['reasons'])
        self.assertEqual(len(s.rows),2)
    def test_gap_and_recovery(self):
        s=Supervisor(PROFILE);s.ingest(row(0));r=s.ingest(row(2))
        self.assertIn('gap_requires_new_cleaning_reference',r['reasons']);self.assertIsNone(s.cycle_start)
        self.assertIn('unknown_cleaning_reference',s.ingest(row(3))['reasons'])
        self.assertEqual(s.ingest(row(4,True))['age_h'],0)
    def test_invalid_breaks_history(self):
        s=Supervisor(PROFILE);s.ingest(row(0))
        r=s.ingest(row(1,T_hot_out_C=10))
        self.assertIn('invalid_physical_measurements',r['reasons']);self.assertFalse(s.rows)
    def test_freshness(self):
        s=Supervisor(PROFILE)
        self.assertIn('stale_or_future_timestamp',s.ingest(row(0),START+timedelta(hours=3))['reasons'])
        self.assertIn('stale_or_future_timestamp',s.ingest(row(2),START)['reasons'])
    def test_transition_dedup(self):
        s=Supervisor(PROFILE);a=s.ingest(row(0));b=s.ingest(row(1))
        self.assertIsNotNone(a['transition']);self.assertIsNone(b['transition'])
    @patch('app.rc8_shadow.assess_history',return_value=good_state())
    def test_forecast_reference_and_no_action(self,mock):
        s=Supervisor(PROFILE)
        for h in range(73):r=s.ingest(row(h))
        self.assertEqual(len(r['forecast']),3);self.assertEqual(r['reference_intervals'][2]['model'],'physics')
        self.assertFalse(r['action_allowed']);self.assertIsNone(r['maintenance_recommendation'])
        self.assertEqual(len(mock.call_args.args[0]),73);self.assertFalse(mock.call_args.args[1])
    @patch('app.rc8_shadow.assess_history')
    def test_ood_forecast_suppressed(self,mock):
        st=good_state();st['forecast'][0]['ood']['flag']=True;mock.return_value=st
        s=Supervisor(PROFILE)
        for h in range(73):r=s.ingest(row(h))
        self.assertEqual(r['forecast'],[]);self.assertIsNone(r['reference_intervals'])
        self.assertIn('forecast_ood_or_clipped',r['reasons'])
    def test_reference_age(self):
        self.assertIsNone(reference_intervals(good_state()['forecast'],240))
    def test_diagnostic_view_support(self):
        rows=[row(i) for i in range(101,221)]
        v,w=diagnostic_view(rows,220);self.assertIsNone(w);self.assertEqual(v[0].shape,(1,120,8))
        self.assertEqual(v[1][0],101)
        _,w=diagnostic_view(rows,100);self.assertEqual(w,'outside_diagnostic_age_support')
    def test_missing_command_and_range(self):
        rows=[row(i) for i in range(101,221)]
        rows[0]['m_hot_command_kg_s']=None
        self.assertEqual(diagnostic_view(rows,220)[1],'missing_flow_commands')
        rows[0]['m_hot_command_kg_s']=9.
        self.assertEqual(diagnostic_view(rows,220)[1],'outside_command_or_inlet_support')
    @patch('app.rc8_shadow.assess_history',return_value=good_state())
    def test_diagnostic_ood_independent(self,mock):
        s=Supervisor(PROFILE,lambda x,a:dict(status='ood_abstained',hypotheses=None))
        for h in range(241):r=s.ingest(row(h))
        self.assertEqual(r['diagnosis']['status'],'ood_abstained')
        self.assertIn('diagnostic_ood',r['reasons']);self.assertFalse(r['action_allowed'])
        self.assertEqual(len(r['forecast']),3)
    @patch('app.rc8_shadow.assess_history',return_value=good_state())
    def test_reset_clears_diagnostic_history(self,mock):
        s=Supervisor(PROFILE,lambda x,a:dict(status='ood_abstained',hypotheses=None))
        for h in range(241):s.ingest(row(h))
        r=s.ingest(row(241,True));self.assertEqual(r['age_h'],0);self.assertEqual(len(s.rows),1);self.assertNotIn('diagnosis',r)
