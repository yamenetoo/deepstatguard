"""Matched Monte Carlo comparison, one direction, one endpoint, per-method alpha."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp


def simulate(replications=2000, pre=800, post=600, seed=51):
    rng=np.random.default_rng(seed); tau=.1; alpha=.05
    fractions=np.array([.05,.1,.2,.4,.7,.95]); lam=fractions/tau
    results={}
    for name,p in [('null',tau),('change',.2)]:
        fixed=np.zeros((replications,len(lam))); restart=np.full_like(fixed,-np.inf)
        first=np.zeros((2,replications),dtype=int)
        for n in range(1,pre+post+1):
            x=(rng.random(replications)<(tau if n<=pre else p))[:,None]
            inc=np.log1p((x-tau)*lam)
            fixed+=inc; restart=np.logaddexp(restart,-np.log(n)-np.log(n+1))+inc
            e1=logsumexp(fixed,axis=1)-np.log(len(lam))
            e2=np.logaddexp(logsumexp(restart,axis=1)-np.log(len(lam)),-np.log(n+1))
            for k,e in enumerate((e1,e2)):
                first[k,(first[k]==0)&(e>=-np.log(alpha))]=n
        results[name]={}
        for label,f in zip(('all_history','weighted_start'),first):
            eligible=(f==0)|(f>pre); detections=f[f>pre]-pre
            results[name][label]=dict(any_alarm=float(np.mean(f>0)),pre_alarm=float(np.mean((f>0)&(f<=pre))),post_detection_given_no_pre_alarm=float(len(detections)/eligible.sum()),median_delay_among_post_detections=float(np.median(detections)) if len(detections) else None)
    return dict(replications_per_scenario=replications,pre=pre,post=post,seed=seed,limit=tau,changed_risk=.2,alpha=alpha,results=results)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',default='docs/evidence/change_simulation.json'); args=parser.parse_args()
    result=simulate(); Path(args.output).write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
