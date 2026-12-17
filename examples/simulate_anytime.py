"""Matched Bernoulli monitoring comparison at fixed batch checkpoints.
One-sided upward tests for persistent null p<=tau; 5% each method. CS uses 5%
(two-sided); package joint mode splits alpha, so not identical to single-method benchmark.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom
from scipy.special import logsumexp


def run(rep=10000,windows=40,batch=100,tau=.1,alpha=.05,seed=204):
    rng=np.random.default_rng(seed); f=np.array([.02,.05,.1,.2,.4,.7,.95]); lam=f/tau
    results={}
    for name,p in [('boundary_null',tau),('safe_null',.07),('persistent_alternative',.15)]:
        x=rng.binomial(batch,p,size=(rep,windows)); s=np.cumsum(x,axis=1); n=batch*np.arange(1,windows+1)
        point=binom.sf(x-1,batch,tau)<=alpha
        spending=binom.sf(x-1,batch,tau)<=alpha/(np.arange(1,windows+1)*(np.arange(1,windows+1)+1))
        loge=logsumexp(s[:,:,None]*np.log1p(lam*(1-tau))+(n-s)[:,:,None]*np.log1p(-lam*tau),axis=2)-np.log(len(f))
        bet=loge>=-np.log(alpha)
        radius=np.sqrt((n/4+10)*(np.log1p(n/40)-2*np.log(alpha)))/n
        cs=(s/n-radius)>tau
        results[name]={}
        for k,r in [('repeated_pointwise',point),('alpha_spending',spending),('mixture_e_process',bet),('normal_mixture_cs',cs)]:
            any_=r.any(1); rate=float(any_.mean()); se=float(np.sqrt(rate*(1-rate)/rep)); first=np.argmax(r,axis=1)+1
            results[name][k]=dict(crossing_rate=rate,mc_se=se,median_first_window_among_crossers=float(np.median(first[any_])) if any_.any() else None)
    return dict(replications=rep,windows=windows,batch_size=batch,tau=tau,alpha=alpha,seed=seed,scope='Checkpoint crossings only; standalone alpha per method, not combined family allocation. Constant IID Bernoulli.',results=results)

if __name__=='__main__':
    Path('outputs').mkdir(parents=True, exist_ok=True)
    r=run(); Path('outputs/anytime_simulation.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
