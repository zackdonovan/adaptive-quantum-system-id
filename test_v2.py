import unittest
import numpy as np
from quantum import GRID,COST,SHOTS,SHOT_MAX,LIK,posterior,information_gain
from policies import lookahead,CWEIGHT,policy_distributions,RL_BOUND
from experiment import run

class V2(unittest.TestCase):
    def test_true_two_step_oracle(self):
        w=np.ones(len(GRID))/len(GRID);budget=88.
        cand,score=lookahead(w,budget,SHOT_MAX-2*SHOTS,shortlist=None)
        g=information_gain(w)/CWEIGHT
        expected=[]
        for a in cand:
            best=g[a]
            later=np.flatnonzero(COST<=budget-COST[a])
            if len(later):
                for k in range(SHOTS+1):
                    prob=w@LIK[a,:,k]
                    best+=prob*np.max((information_gain(posterior(w,a,k))/CWEIGHT)[later])
            expected.append(best)
        np.testing.assert_allclose(score,expected,atol=2e-14)
        a,s=lookahead(w,budget,SHOT_MAX-SHOTS,shortlist=None)
        np.testing.assert_allclose(s,g[a])
    def test_kl_guard_extreme_weights(self):
        w=np.ones(len(GRID))/len(GRID);gain=information_gain(w);allowed=np.flatnonzero(COST<=1800)
        weights=np.random.default_rng(1).normal(size=(len(COST),12))*1e5
        ref,pi,*_=policy_distributions(w,allowed,1800,0,gain,weights)
        self.assertLessEqual(float(pi@np.log(pi/ref)), RL_BOUND**2/2+1e-14)
        self.assertTrue(np.all(pi>0))
    def test_run_constraints(self):
        for p in ('fixed','eig','eig_rate','lookahead','bayes_soft','rl','rl_greedy'):
            r=run(200044,'nominal',p,np.zeros((len(COST),12)),budget=88,max_shots=16)
            self.assertLessEqual(r['shots'],16)
            self.assertLessEqual(r['time'],88)

if __name__=='__main__':unittest.main()
