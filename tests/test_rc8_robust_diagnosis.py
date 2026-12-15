import unittest
import numpy as np
from app.rc8_robust_diagnosis import (SPLITS,REGIMES,DESIGN_REGIMES,campaigns,make_dataset,
    window_view,robust_thresholds,robust_calibration,paired_ci,confirmation_records)
from app.rc8_temporal import fit_calibration,apply_policy,HOURS,SPLITS as OLD_SPLITS
from app.rc8_sensor_layouts import run as layouts
from app.rc8_robust_report import render

class RobustTests(unittest.TestCase):
    def test_seed_disjoint(self):
        seeds=[set(s+100*j for s in v for j in range(1 if k=='train' else 5 if k=='confirmation' else 4)) for k,v in SPLITS.items()]
        self.assertEqual(len(set().union(*seeds)),sum(map(len,seeds)))
        self.assertFalse(set().union(*seeds)&set().union(*OLD_SPLITS.values()))
    def test_extreme_excluded(self):
        self.assertNotIn('extreme',DESIGN_REGIMES)
        self.assertIn('extreme',REGIMES)
    def test_randomized_reproducibility(self):
        for a,b in zip(campaigns(5,15),campaigns(5,15)):np.testing.assert_array_equal(a,b)
    def test_shapes(self):
        x,a,y=campaigns(5,15,.5,2)
        self.assertEqual(x.shape,(15,HOURS,8));self.assertEqual(y.shape,(15,7));self.assertEqual(a.shape,(15,))
        self.assertTrue(np.all(x[:,:,2:4]>0))
    def test_invalid_scales(self):
        for s,q in [(-1,1),(1,0),(1,None),(1,float('nan'))]:
            with self.assertRaises(ValueError):campaigns(5,5,s,q)
    def test_dataset_groups(self):
        d=make_dataset('confirmation',2)
        self.assertEqual(set(d['group']),set(REGIMES))
        self.assertEqual(len(d['y']),50)
        self.assertEqual(len(set(d['seeds'])),25)
    def test_window_blocks(self):
        a=np.arange(222)[None,:]
        np.testing.assert_array_equal(window_view(a,'all'),a)
        np.testing.assert_array_equal(window_view(a,'short'),a[:,:118])
        np.testing.assert_array_equal(window_view(a,'long'),np.concatenate([a[:,:14],a[:,118:]],axis=1))
    def test_bad_window(self):
        with self.assertRaises(ValueError):window_view(np.zeros((2,22)),'short')
    def test_thresholds(self):
        y=np.tile([[False,True],[True,False]],(4,1));p=.1+.8*y
        t=robust_thresholds(y,p,np.repeat(['a','b'],4))
        np.testing.assert_array_equal(p>=t,y)
    def test_calibration_no_regime_needed(self):
        rng=np.random.default_rng(5);p=rng.uniform(.01,.99,(100,7));y=rng.random((100,7))<p
        fitted=fit_calibration(y,p);choices,_=robust_calibration(fitted,y,p,np.repeat(['a','b'],50))
        c=apply_policy(fitted,p,choices)
        self.assertEqual(c.shape,p.shape);self.assertTrue(np.all((0<=c)&(c<=1)))
    def test_paired_identity(self):
        y=np.ones((5,7),bool);self.assertEqual(paired_ci(y,y,y,reps=20)['interval99'],[0,0])
    def test_paired_direction(self):
        y=np.ones((5,7),bool);self.assertEqual(paired_ci(y,~y,y,reps=20)['delta'],1)
    def test_confirmation_records(self):
        d=make_dataset('confirmation',2);p=np.full_like(d['y'],.4,dtype=float)
        r=confirmation_records(d,p,p,p)
        self.assertEqual(len({v['campaign_id'] for v in r}),len(d['y']))
        np.testing.assert_array_equal([v['labels'] for v in r],d['y'])
        np.testing.assert_array_equal([v['robust_probability'] for v in r],p)
    def test_layout_enumeration(self):
        r=layouts();self.assertEqual(len(r['layouts']),16)
        self.assertEqual([v['count'] for v in r['best_per_count']],list(range(5)))
    def test_from_start_confounding(self):
        self.assertTrue(all(v['from_start_rank']<7 for v in layouts()['layouts']))
    def test_report_escapes(self):
        d=dict(winner=dict(window='<test>',model='candidate'),promotion_gate=dict(passed=False),confirmation={})
        html=render(d,dict(best_per_count=[]));self.assertIn('&lt;test&gt;',html);self.assertIn('do not promote',html)
