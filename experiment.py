"""V2 run: immutable matched truths, separate policy randomness, fresh evaluations."""
from time import perf_counter_ns
import numpy as np
from quantum import (
    ACTIONS,COST,FIXED_ORDER,GRID,HIGH,LOW,NAMES,SHOT_MAX,SHOTS,TIME_US,
    information_gain,posterior,probability,sample_theta,
)
from policies import CWEIGHT,lookahead,policy_distributions

MARG=[np.unique(GRID[:,c],return_inverse=True) for c in range(4)]
TRAIN_IDS=(92051,92052,92053,92054,92055)
N_TRAIN=480
REGIMES=('nominal','edge','nonmarkov')

def run(seed, regime, policy, weights=None, policy_seed=75881, budget=TIME_US, max_shots=SHOT_MAX, trace=False):
    rng=np.random.default_rng(seed); theta=sample_theta(rng,regime)
    policy_rng=np.random.default_rng([seed,policy_seed])
    p=np.array([probability(theta,a,regime) for a in ACTIONS])
    u=rng.random((max_shots//SHOTS,len(ACTIONS),SHOTS))
    w=np.full(len(GRID),1/len(GRID)); remaining=budget; shots=0; step=0; j=0
    act=np.zeros(len(ACTIONS),int); traces=[]; latency=0; kl_max=0.
    while shots+SHOTS<=max_shots:
        allowed=np.flatnonzero(COST<=remaining+1e-9)
        if not len(allowed): break
        tic=perf_counter_ns()
        if policy=='fixed':
            order=np.take(FIXED_ORDER,np.arange(j,j+len(FIXED_ORDER)),mode='wrap')
            ok=np.flatnonzero(COST[order]<=remaining+1e-9)
            if not len(ok):break
            idx=order[ok[0]];j+=ok[0]+1
        else:
            gain=information_gain(w)
            if policy=='eig': idx=allowed[np.argmax(gain[allowed])]
            elif policy=='eig_rate': idx=allowed[np.argmax((gain/CWEIGHT)[allowed])]
            elif policy=='lookahead':
                cand,score=lookahead(w,remaining,shots+SHOT_MAX-max_shots,gain)
                idx=cand[np.argmax(score)]
            elif policy in ('bayes_soft','rl','rl_greedy'):
                ref,pi,f,slope=policy_distributions(w,allowed,remaining,shots,gain,weights if policy!='bayes_soft' else None)
                k=float(pi@np.log(pi/ref));kl_max=max(kl_max,k)
                picked=int(np.argmax(pi)) if policy=='rl_greedy' else policy_rng.choice(len(allowed),p=pi)
                idx=allowed[picked]
                if trace: traces.append((allowed,ref,pi,f,slope,picked,k))
            else:
                raise ValueError(policy)
        latency+=perf_counter_ns()-tic
        count=int(np.sum(u[step,idx]<p[idx]))
        w=posterior(w,idx,count)
        remaining-=COST[idx]; shots+=SHOTS; step+=1;act[idx]+=1
    mean=w@GRID
    intervals=[]
    for values,inv in MARG:
        cdf=np.cumsum(np.bincount(inv,weights=w))
        intervals.append(values[np.searchsorted(cdf,[.05,.95])])
    intervals=np.asarray(intervals)
    return dict(theta=theta,mean=mean,se=((mean-theta)/(HIGH-LOW))**2,shots=shots,time=budget-remaining,
                traces=traces,actions=act,cover=(intervals[:,0]<=theta)&(theta<=intervals[:,1]),
                decision_ns_per_batch=latency/max(1,step),kl_max=kl_max)

def train(init,n=N_TRAIN):
    rng=np.random.default_rng(init)
    weights=rng.normal(0,.003,(len(ACTIONS),12)); adam_m=weights*0; adam_v=weights*0
    grad=weights*0; base=0.; rewards=[]; updates=0
    for i in range(n):
        # Same truths as matched Bayesian baseline, paired on simulation randomness.
        seed=60000+i
        ref=run(seed,'nominal','bayes_soft',policy_seed=init)
        r=run(seed,'nominal','rl',weights,policy_seed=init,trace=True)
        reward=100*(np.mean(ref['se'])-np.mean(r['se']))
        rewards.append(reward)
        advantage=np.clip(reward-base,-8,8);base=.98*base+.02*reward
        for allowed,q,p,f,slope,picked,kl in r['traces']:
            score=-p.copy();score[picked]+=1
            # dKL(p||q)/dz = p*(log(p/q)-KL), in addition to hard tilt bound.
            g=(advantage*score-1.0*p*(np.log(p/q)-kl))*slope
            grad[allowed]+=g[:,None]*f[None,:]
        if (i+1)%16==0:
            updates+=1
            g=grad/16-.01*weights
            adam_m=.9*adam_m+.1*g;adam_v=.999*adam_v+.001*g*g
            weights+=.018*(adam_m/(1-.9**updates))/(np.sqrt(adam_v/(1-.999**updates))+1e-7)
            grad.fill(0)
    return weights,np.array(rewards)
