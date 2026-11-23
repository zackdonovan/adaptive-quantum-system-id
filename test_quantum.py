import unittest
import numpy as np
from quantum import *

class Physics(unittest.TestCase):
    def test_echo_limit(self):
        np.testing.assert_allclose(probability([.17,.11,0,0],Action('echo',10)),1)
        np.testing.assert_allclose(probability([.17,.11,.12,.05],Action('echo',10)),.5*(1+.9*np.exp(-1.2)))
    def test_non_identifiable(self):
        # Echo-only likelihood is identical at any detuning and slow width.
        for t in (1,5,20):
            self.assertEqual(probability([-.18,.005,.1,.06],Action('echo',t)),probability([.18,.12,.1,.06],Action('echo',t)))
        # In-phase Ramsey lacks detuning sign and at fixed t confounds the two noise terms.
        t=2
        self.assertAlmostEqual(probability([.1,.02,.09,.03],Action('ramsey',t)),
                               probability([-.1,.02,.09,.03],Action('ramsey',t)))
        fast=.09+2*np.pi**2*(.02**2-.009**2)*t
        self.assertAlmostEqual(probability([.1,.02,.09,.03],Action('ramsey',t)),
                               probability([.1,.009,fast,.03],Action('ramsey',t)))
        self.assertNotAlmostEqual(probability([.1,.02,.09,.03],Action('ramsey',t,np.pi/2)),
                                  probability([-.1,.02,.09,.03],Action('ramsey',t,np.pi/2)))
    def test_readout(self): self.assertEqual(probability([.17,.11,.1,.06],Action('readout')),.06)
    def test_likelihood_and_eig(self):
        np.testing.assert_allclose(LIK.sum(axis=-1),1.,atol=1e-14)
        w=np.eye(len(GRID))[140]
        np.testing.assert_allclose(information_gain(w),0.,atol=1e-13)
        w=np.ones(len(GRID))/len(GRID); a=7
        brute=entropy(w)-sum((w@LIK[a,:,j])*entropy(posterior(w,a,j)) for j in range(SHOTS+1))
        self.assertAlmostEqual(brute,information_gain(w)[a],places=12)
    def test_budgets(self):
        for policy in ('fixed','eig','eig_rate','rl'):
            r=run_episode(7,'nominal',policy,np.zeros((len(ACTIONS),12)))
            self.assertLessEqual(r['shots'],SHOT_MAX);self.assertLessEqual(r['time'],TIME_US+1e-9)
            self.assertEqual(r['shots'],r['actions'].sum()*SHOTS)
    def test_reproducible(self):
        np.testing.assert_array_equal(run_episode(8,'edge','eig')['mean'],run_episode(8,'edge','eig')['mean'])

if __name__=='__main__':unittest.main()
