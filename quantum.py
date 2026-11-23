"""CPU Bayesian benchmark for adaptive Ramsey, Hahn echo, and readout calibration."""
from dataclasses import dataclass
from itertools import product
import math
import numpy as np

# detuning and quasi-static sigma in MHz, gamma in inverse µs, symmetric readout error.
LOW = np.array([-.18, .005, .01, .01])
HIGH = np.array([.18, .12, .24, .18])
NAMES = ('detuning_MHz', 'slow_sigma_MHz', 'fast_gamma_inv_us', 'readout_error')
GRID = np.array(list(product(*(np.linspace(lo,hi,n) for lo,hi,n in zip(LOW,HIGH,(9,6,6,5))))))
SHOTS = 8
TIME_US = 1800.
SHOT_MAX = 640

@dataclass(frozen=True)
class Action:
    kind: str
    t: float = 0.
    phase: float = 0.
    @property
    def shot_us(self):
        return 2. + self.t + (.5 if self.kind=='echo' else 0.)

ACTIONS = tuple([Action('readout')] + [Action('ramsey',t,p) for t in (.5,1,2,3,5,8,12) for p in (0.,np.pi/2)] +
                [Action('echo',t,p) for t in (1,2,4,7,12,20) for p in (0.,)])
COST = np.array([a.shot_us*SHOTS for a in ACTIONS])

def probability(theta, action, regime='nominal'):
    """Probability recorded 1; shot-static independent detuning Gaussian averaged analytically."""
    det, slow, gamma, err = np.moveaxis(np.asarray(theta),-1,0)
    if action.kind=='readout':
        return err
    if action.kind not in ('ramsey','echo'):
        raise ValueError(action.kind)
    if regime not in ('nominal','edge','nonmarkov'):
        raise ValueError(regime)
    t=action.t
    decay=np.exp(-gamma*t)
    if regime=='nonmarkov':
        # Counterfactual misspecification: pulse imperfection and super-exponential envelope.
        decay=np.exp(-(gamma*t)**1.35)
        if action.kind=='echo':
            decay=decay*.9
    if action.kind=='ramsey':
        decay=decay*np.exp(-.5*(2*np.pi*slow*t)**2)
        phase=2*np.pi*det*t+action.phase
    else:
        phase=action.phase
    return .5*(1+(1-2*err)*decay*np.cos(phase))

def binomial_probs(p, n=SHOTS):
    k=np.arange(n+1)
    return np.array([math.comb(n,int(i)) for i in k])*p[...,None]**k*(1-p[...,None])**(n-k)

def entropy(prob):
    return -np.sum(prob*np.log(np.maximum(prob,1e-300)),axis=-1)

LIK=np.stack([binomial_probs(probability(GRID,a)) for a in ACTIONS])
HCOND = entropy(LIK)
LFLAT = LIK.reshape(-1,len(GRID),SHOTS+1).transpose(0,2,1).copy().reshape(-1,len(GRID))
SCALED=(GRID-LOW)/(HIGH-LOW)

def information_gain(w):
    """Exact mutual information of batch count and theta under the finite prior."""
    predictive=(LFLAT@w).reshape(len(ACTIONS),SHOTS+1)
    return np.maximum(entropy(predictive)-HCOND@w,0)

def posterior(w, a, count):
    w = w*LIK[a,:,count]
    return w/w.sum()

# A priori balanced fixed schedule spans both Ramsey quadratures, several delays and echo.
FIXED = tuple(ACTIONS.index(a) for a in (
    Action('readout'),Action('ramsey',1.,0.),Action('ramsey',1.,np.pi/2),
    Action('echo',7.,0.),Action('ramsey',3.,0.),Action('ramsey',3.,np.pi/2),
    Action('echo',4.,0.),Action('ramsey',.5,np.pi/2),Action('ramsey',5.,0.),
    Action('echo',12.,0.),Action('ramsey',5.,np.pi/2)))
FIXED_ORDER=np.array(FIXED)

def sample_theta(rng, regime):
    if regime=='nominal' or regime=='nonmarkov':
        u=rng.uniform(.05,.95,4)
    elif regime=='edge':
        u=np.where(rng.integers(2,size=4),rng.uniform(.76,1.,4),rng.uniform(0.,.24,4))
    else:
        raise ValueError(regime)
    return LOW+u*(HIGH-LOW)

def features(w, budget, shots):
    mean=w@SCALED
    sd=np.sqrt(np.maximum(w@(SCALED**2)-mean**2,0))
    return np.r_[1.,mean-.5,sd*3,budget/TIME_US,shots/SHOT_MAX,entropy(w)/np.log(len(GRID))]

def run_episode(seed, regime, policy, weights=None, train_rng=None):
    rng=np.random.default_rng(seed); theta=sample_theta(rng,regime)
    p=np.array([probability(theta,a,regime) for a in ACTIONS])
    # Common random numbers pair policies, while unused rows do not leak outcomes.
    u=rng.random((SHOT_MAX//SHOTS,len(ACTIONS),SHOTS))
    w=np.full(len(GRID),1/len(GRID)); remaining=TIME_US; shots=0; step=0; j=0; traces=[]
    action_counts=np.zeros(len(ACTIONS),int)
    while shots+SHOTS<=SHOT_MAX:
        allowed=np.flatnonzero(COST<=remaining+1e-9)
        if not len(allowed): break
        if policy=='fixed':
            while COST[FIXED_ORDER[j%len(FIXED_ORDER)]]>remaining+1e-9:
                j+=1
                if j%len(FIXED_ORDER)==0 and not np.any(COST[FIXED_ORDER]<=remaining+1e-9): break
            if not np.any(COST[FIXED_ORDER]<=remaining+1e-9): break
            idx=FIXED_ORDER[j%len(FIXED_ORDER)];j+=1
        elif policy in ('eig','eig_rate','rl'):
            gain=information_gain(w)
            ratio=gain/(COST/SHOTS)**.65
            if policy=='eig': idx=allowed[np.argmax(gain[allowed])]
            elif policy=='eig_rate': idx=allowed[np.argmax(ratio[allowed])]
            else:
                f=features(w,remaining,shots)
                # EIG skip connection and learned residual over entire action menu.
                z=12*ratio[allowed]+weights[allowed]@f
                probs=np.exp(z-z.max()); probs/=probs.sum()
                if train_rng is None: idx=allowed[np.argmax(z)]
                else:
                    idx=train_rng.choice(allowed,p=probs)
                    traces.append((allowed,probs,idx,f))
        else: raise ValueError(policy)
        count=int(np.sum(u[step,idx]<p[idx]))
        w=posterior(w,idx,count); remaining-=COST[idx]; shots+=SHOTS; step+=1; action_counts[idx]+=1
    mean=w@GRID
    # Marginal equal-tailed credible intervals on the finite grid.
    intervals=[]
    for c in range(4):
        values,inv=np.unique(GRID[:,c],return_inverse=True)
        cdf=np.cumsum(np.bincount(inv,weights=w))
        intervals.append(values[np.searchsorted(cdf,[.05,.95])])
    intervals=np.asarray(intervals)
    return dict(theta=theta, mean=mean, se=((mean-theta)/(HIGH-LOW))**2, shots=shots, time=TIME_US-remaining,
                traces=traces, actions=action_counts, cover=(intervals[:,0]<=theta)&(theta<=intervals[:,1]))
