"""Frozen comparison. Use --train first, then hash weights, then --eval."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import numpy as np
from quantum import ACTIONS,NAMES
from experiment import run,train,TRAIN_IDS,N_TRAIN,REGIMES

OUT=Path(__file__).parent/'outputs'
TEST_N=500
TEST_START=(300000,310000,320000)
POLICIES=[(p,None) for p in ('fixed','eig','eig_rate','lookahead')] + [
    (p,i) for i in TRAIN_IDS for p in ('bayes_soft','rl','rl_greedy')]

def trained(i):
    w,r=train(i)
    np.save(OUT/f'weights_{i}.npy',w);np.save(OUT/f'train_reward_{i}.npy',r)
    return i,float(r.mean())

def evaluated(task):
    reg,base,policy,init=task
    w=np.load(OUT/f'weights_{init}.npy') if policy in ('rl','rl_greedy') else None
    rows=[]
    for i in range(TEST_N):
        seed=base+i
        r=run(seed,reg,policy,w,policy_seed=init or 75881)
        rows.append(dict(seed=seed,nmse=float(np.mean(r['se'])),**{k:r[k] for k in
                         ('theta','mean','shots','time','cover','actions','decision_ns_per_batch','kl_max')}))
    print('finished',reg,policy,init,round(np.mean([r['nmse'] for r in rows]),5),flush=True)
    return reg,policy,init,rows

def report(data):
    rng=np.random.default_rng(282852);boot=rng.integers(TEST_N,size=(4000,TEST_N))
    tables={}
    with (OUT/'paired_trials.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['regime','policy','learner_init','truth_seed','norm_mse','shots','time_us','policy_ns_per_batch',
                         'max_kl','action_counts']+[f'{tag}_{k}' for tag in ('true','est','cover') for k in NAMES])
        for reg,p,i,rows in data:
            for r in rows:
                writer.writerow([reg,p,i,r['seed'],r['nmse'],r['shots'],r['time'],r['decision_ns_per_batch'],r['kl_max'],
                                 ';'.join(map(str,r['actions'])),*r['theta'],*r['mean'],*map(int,r['cover'])])
    for reg in REGIMES:
        by={(p,i):r for rr,p,i,r in data if rr==reg}
        out={}
        for (p,i),rows in by.items():
            e=np.array([r['nmse'] for r in rows])
            pack=lambda other:(e-np.array([r['nmse'] for r in by[other]]))
            def metrics(d): return [float(d.mean()),*np.quantile(d[boot].mean(axis=1),[.025,.975]).tolist()]
            action_counts=np.stack([r['actions'] for r in rows])
            row=dict(nmse=float(e.mean()),paired_diff_vs_eig_rate=metrics(pack(('eig_rate',None))),
                     mean_shots=float(np.mean([r['shots'] for r in rows])),mean_time_us=float(np.mean([r['time'] for r in rows])),
                     median_policy_us_per_batch=float(np.median([r['decision_ns_per_batch'] for r in rows])/1000),
                     marginal_90_coverage=np.mean([r['cover'] for r in rows],axis=0).tolist(),
                     max_kl=float(max(r['kl_max'] for r in rows)),mean_actions=action_counts.mean(axis=0).tolist(),
                     median_distinct_actions=float(np.median(np.sum(action_counts>0,axis=1))))
            if p.startswith('rl'): row['paired_diff_vs_bayes_soft']=metrics(pack(('bayes_soft',i)))
            out[p if i is None else f'{p}_{i}']=row
        tables[reg]=out
    (OUT/'metrics.json').write_text(json.dumps(dict(test_n=TEST_N,train_n=N_TRAIN,
       params=NAMES,actions=[(a.kind,a.t,a.phase) for a in ACTIONS],regimes=tables),indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('train','eval'));ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args();OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        if args.stage=='train':
            print(list(ex.map(trained,TRAIN_IDS)),flush=True)
        else:
            tasks=[(r,b,p,i) for r,b in zip(REGIMES,TEST_START) for p,i in POLICIES]
            report(list(ex.map(evaluated,tasks)))
            from calibration import write_report
            write_report(OUT, POLICIES, TEST_START, TEST_N)
