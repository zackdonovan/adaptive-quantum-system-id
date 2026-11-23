"""Two batches and 88us planned late-budget diagnostic from the uniform prior.

Compare exact expected terminal risk of optimizing the frozen two-step criterion vs
receding greedy EIG-cost. Compute an exact MSE-targeted finite-horizon oracle as a
calibration ceiling, not an alternative selected on evaluation seeds.
"""
import json
from pathlib import Path
import numpy as np
from quantum import GRID,COST,LIK,SHOTS,SHOT_MAX,SCALED,ACTIONS,posterior,information_gain
from policies import lookahead,CWEIGHT

def risk(w):
    m=w@SCALED
    return np.mean(w@(SCALED**2)-m*m)
def risk_after(w,a):
    return sum((w@LIK[a,:,k])*risk(posterior(w,a,k)) for k in range(SHOTS+1))
def evaluate():
    t=88.
    w=np.ones(len(GRID))/len(GRID)
    valid=np.flatnonzero(COST<=t)
    greedy=valid[np.argmax((information_gain(w)/CWEIGHT)[valid])]
    exact,scores=lookahead(w,t,SHOT_MAX-2*SHOTS,shortlist=None)
    short,cost=lookahead(w,t,SHOT_MAX-2*SHOTS)
    def with_first(a, oracle=False):
        rem=np.flatnonzero(COST<=t-COST[a])
        if not len(rem): return risk_after(w,a)
        result=0.
        for k in range(SHOTS+1):
            p=posterior(w,a,k)
            if oracle: v=min(risk_after(p,b) for b in rem)
            else: v=risk_after(p,rem[np.argmax((information_gain(p)/CWEIGHT)[rem])])
            result+=(w@LIK[a,:,k])*v
        return result
    lower=min((with_first(a,True),int(a)) for a in valid)
    selections={'greedy':greedy,'two_step_shortlist':short[np.argmax(cost)],'two_step_full':exact[np.argmax(scores)]}
    return dict(time_us=t,maximum_shots=2*SHOTS,prior_risk=risk(w),
      oracle=dict(expected_terminal_risk=lower[0],action=vars(ACTIONS[lower[1]])),
      choices={k:dict(action=vars(ACTIONS[a]),expected_terminal_risk=with_first(a)) for k,a in selections.items()})

if __name__=='__main__':
    output=json.dumps(evaluate(),indent=2)+'\n'; print(output,end='')
    (Path(__file__).parent/'diagnostic.json').write_text(output)
