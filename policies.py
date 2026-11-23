"""Budgeted two-step design and a bounded Bayesian-residual policy."""
import numpy as np
from quantum import ACTIONS,COST,GRID,HCOND,LIK,LFLAT,SHOT_MAX,SHOTS,entropy,features,information_gain

CWEIGHT=(COST/SHOTS)**.65
RL_BOUND=.35
TEMPERATURE=8.
TOP_K=3

def lookahead(w, budget, shots, gain=None, shortlist=TOP_K):
    """Rank feasible first actions by immediate plus expected next cost-weighted EIG.

    Exact count enumeration and downstream optimization for every shortlisted first action.
    The objective is a sum of two separately cost-weighted gains, not information per
    combined cost and not globally optimal at the episode horizon.
    """
    if gain is None: gain=information_gain(w)
    allowed=np.flatnonzero(COST<=budget+1e-9)
    if not len(allowed): raise ValueError('no affordable action')
    rank=allowed[np.argsort(-gain[allowed]/CWEIGHT[allowed],kind='stable')]
    cand=rank if shortlist is None else rank[:shortlist]
    score=(gain/CWEIGHT)[cand].copy()
    if shots+2*SHOTS>SHOT_MAX: return cand,score
    viable=[(i,a) for i,a in enumerate(cand) if np.any(COST<=budget-COST[a]+1e-9)]
    if not viable: return cand,score
    post=np.concatenate([LIK[a].T*w for i,a in viable],axis=0)
    pmf=post.sum(axis=-1)
    np.divide(post,pmf[:,None],out=post,where=pmf[:,None]>0)
    p1=(LFLAT@post.T).reshape(len(ACTIONS),SHOTS+1,-1).transpose(2,0,1)
    subsequent=(entropy(p1)-post@HCOND.T)/CWEIGHT
    for j,(i,a) in enumerate(viable):
        block=slice(j*(SHOTS+1),(j+1)*(SHOTS+1))
        allow=COST<=budget-COST[a]+1e-9
        score[i]+=pmf[block]@np.maximum(0,subsequent[block][:,allow].max(axis=-1))
    return cand,score

def policy_distributions(w, allowed, budget, shots, gain, weights):
    score=(gain/CWEIGHT)[allowed]
    logits=TEMPERATURE*score/max(score.max(),1e-14)
    ref=softmax(logits)
    f=features(w,budget,shots)
    if weights is None: return ref,ref,f,np.zeros_like(ref)
    tr=np.tanh(weights[allowed]@f)
    return ref,softmax(logits+RL_BOUND*tr),f,RL_BOUND*(1-tr**2)

def softmax(z):
    e=np.exp(z-z.max());return e/e.sum()
