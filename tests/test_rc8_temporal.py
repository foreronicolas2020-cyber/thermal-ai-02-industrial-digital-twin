import unittest
import numpy as np
from app.rc8_temporal import (campaigns,feature_views,SPLITS,HOURS,reliability,selective,
                              paired_interval,fit_calibration,choose_calibration,apply_policy)
from app.rc8_identifiability import audit,jacobian

class TemporalTests(unittest.TestCase):
    def test_disjoint_splits(self):
        self.assertEqual(len(set().union(*map(set,SPLITS.values()))),sum(map(len,SPLITS.values())))
    def test_reproducibility(self):
        for a,b in zip(campaigns(123,20),campaigns(123,20)):np.testing.assert_array_equal(a,b)
    def test_shapes_and_pairing(self):
        x,a,y=campaigns(123,20);s,h=feature_views(x,a)
        self.assertEqual(x.shape,(20,HOURS,8));self.assertEqual(y.shape,(20,7))
        self.assertTrue(np.all(x[:,:,2:4]>0));np.testing.assert_array_equal(s,h[:,:s.shape[1]])
    def test_causality(self):
        x,a,_=campaigns(123,5);extended=np.concatenate([x,np.full((5,1,8),np.nan)],axis=1)
        for p,q in zip(feature_views(x,a),feature_views(extended,a,origin=HOURS-1)):np.testing.assert_array_equal(p,q)
    def test_insufficient_history(self):
        x,a,_=campaigns(123,5)
        with self.assertRaises(ValueError):feature_views(x,a,origin=10)
    def test_stress_keeps_labels(self):
        x,a,y=campaigns(123,20);z,b,v=campaigns(123,20,True)
        np.testing.assert_array_equal(y,v);np.testing.assert_array_equal(a,b);self.assertFalse(np.array_equal(x,z))
    def test_reliability_perfect(self):
        y=np.tile([False,True,False,True,False,True,False],(5,1))
        for r in reliability(y,y.astype(float)):self.assertEqual(r['brier'],0);self.assertEqual(r['ece'],0)
    def test_abstention_empty(self):
        y=np.ones((2,7),bool);r=selective(y,np.full((2,7),.5),.5,.1)
        self.assertEqual(r['label_acceptance'],0);self.assertIsNone(r['conditional_accuracy']);self.assertIsNone(r['complete_exact_match'])
    def test_paired_identity(self):
        y=np.ones((5,7),bool);self.assertEqual(paired_interval(y,y,y,reps=20)['interval'],[0.,0.])
    def test_calibration_mapping(self):
        rng=np.random.default_rng(23);p=rng.uniform(.01,.99,(100,7));y=rng.random((100,7))<p
        fitted=fit_calibration(y,p);c,s=choose_calibration(fitted,y,p);z=apply_policy(fitted,p,c)
        self.assertEqual(z.shape,p.shape);self.assertTrue(np.all((z>=0)&(z<=1)))
    def test_snapshot_rank_bound(self):
        self.assertLessEqual(audit([119.])['relative_rank'],4)
    def test_finite_difference(self):
        r=audit(np.arange(120.));self.assertLess(r['finite_difference_relative_error'],1e-5)
    def test_start_confounding(self):
        j=jacobian(np.arange(120.),onset=0)
        c=j[:,2];k=j[:,9];self.assertLess(np.linalg.norm(c-k*(c@k)/(k@k))/np.linalg.norm(c),1e-6)
    def test_redundancy_channels(self):
        self.assertEqual(audit(np.arange(120.),redundant=True)['channels'],8)
