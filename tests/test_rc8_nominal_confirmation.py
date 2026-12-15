import unittest
import numpy as np
from app.rc8_nominal_confirmation import plan,paired_influence,SEEDS,BATCH,MARGIN
from app.rc8_fouling_ood import (apparent_resistance,features,data,SPLITS,screen_fit,screen_score,selective_policy,select_margin)
from app.rc8_robust_diagnosis import campaigns,SPLITS as OLD,REGIMES
from app.rc8_correlated_sensors import whiten,stats,run as layouts,COSTS
from app.rc8_physics import exchanger

class NominalTests(unittest.TestCase):
    def test_power_plan(self):
        self.assertEqual(plan()['asymptotic_n'],2650)
        self.assertEqual(plan()['planned_n'],3500)
        self.assertEqual(plan()['planned_n'],len(SEEDS)*BATCH)
        self.assertEqual(MARGIN,.02)
    def test_invalid_plan(self):
        with self.assertRaises(ValueError):plan(0)
    def test_influence_identity(self):
        y=np.ones((9,7),bool);np.testing.assert_array_equal(paired_influence(y,y,y),np.zeros(9))
    def test_influence_centered(self):
        rng=np.random.default_rng(5);y=rng.random((100,7))<.3;a=rng.random(y.shape)<.4;b=rng.random(y.shape)<.5
        self.assertAlmostEqual(float(np.mean(paired_influence(y,a,b))),0)
    def test_seed_disjoint(self):
        new=[set(SEEDS)]+[set(s+100*j for s in v for j in range(1 if k=='train' else 5 if k=='test' else 4)) for k,v in SPLITS.items()]
        self.assertEqual(len(set().union(*new)),sum(map(len,new)))
        old=set(s+100*j for k,v in OLD.items() for s in v for j in range(5))
        self.assertFalse(set().union(*new)&old)
    def test_resistance_known(self):
        f=exchanger(500.,8.,10.,90.,25.)
        x=np.tile([f['hot_out_C'],f['cold_out_C'],8,10,90,25,8,10],(1,120,1))
        r,ok=apparent_resistance(x)
        np.testing.assert_allclose(r,2.,rtol=1e-10);self.assertTrue(ok.all())
    def test_invalid_marked(self):
        x,a,y=campaigns(123,2,1,1);x[:,:,0]=20
        r,ok=apparent_resistance(x);self.assertFalse(ok.any());self.assertTrue(np.isfinite(r).all())
    def test_features(self):
        x,a,y=campaigns(123,4,1,1);f,h,o=features(x,a)
        self.assertEqual(f.shape,(4,222));self.assertEqual(h.shape,(4,137));self.assertEqual(o.shape,(4,6))
        self.assertTrue(np.isfinite(h).all())
    def test_screen_threshold(self):
        a=np.zeros((10,6));f=screen_fit(a,a)
        self.assertEqual(f['threshold'],0);self.assertGreater(screen_score(f,np.ones((1,6)))[0],0)
    def test_screen_gating(self):
        y=np.ones((3,7),bool);p=np.full((3,7),.9);r=selective_policy(y,p,.5,np.array([True,False,False]),0)
        self.assertAlmostEqual(r['complete_acceptance'],2/3);self.assertAlmostEqual(r['operational_recall'][0],2/3)
    def test_empty_acceptance(self):
        y=np.zeros((3,7),bool);r=selective_policy(y,y,.5,np.ones(3,bool),0)
        self.assertIsNone(r['accepted_accuracy']);self.assertIsNone(r['complete_exact_match'])
    def test_margin_selection(self):
        y=np.ones((4,7),bool);r,_=select_margin(y,np.full_like(y,.9,dtype=float),.5,np.zeros(4,bool),np.array(['a','a','b','b']))
        self.assertTrue(r['feasible']);self.assertEqual(r['complete_acceptance'] if 'complete_acceptance' in r else r['worst_complete'],1.)
    def test_whiten_identity(self):
        a=np.arange(3*8*10,dtype=float).reshape(3,8,10)
        np.testing.assert_allclose(whiten(a,(1,),0,0),a[:,[0,1,2,3,5],:].reshape(-1,10))
    def test_bad_correlation(self):
        with self.assertRaises(ValueError):whiten(np.zeros((2,8,10)),(0,),1,0)
    def test_sensor_layouts(self):
        d=layouts();self.assertEqual(len(d['layouts']),16)
        self.assertEqual(sum(len(r['cases']) for r in d['layouts']),640)
        self.assertEqual(set(d['pareto']),set(COSTS))
        self.assertTrue(all(r['from_start_rank']<7 for r in d['layouts']))
