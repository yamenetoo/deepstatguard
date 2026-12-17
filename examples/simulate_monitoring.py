"""Repeated-look erroneous safety declaration experiment (independent binomial windows)."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binom


def simulate(replications=20000,looks=30,endpoints=3,n=300,limit=.1,p=.101,alpha=.05,seed=2026):
    rng=np.random.default_rng(seed)
    counts=rng.binomial(n,p,(replications,looks,endpoints))
    # Clopper-Pearson upper <= limit iff binomial CDF at the limit <= tail alpha.
    tails=binom.cdf(counts,n,limit)
    naive=(tails<=alpha/(2*endpoints)).any(axis=(1,2))
    t=np.arange(1,looks+1,dtype=float); spending=(tails<=alpha/(2*endpoints*t*(t+1))[None,:,None]).any(axis=(1,2))
    return dict(replications=replications,looks=looks,endpoints=endpoints,n=n,risk_limit=limit,true_risk=p,alpha=alpha,seed=seed,
                repeated_fixed_family_error=float(naive.mean()),lifetime_spending_error=float(spending.mean()),
                interpretation='Fraction with at least one false within-limit decision; all true risks exceed the limit. Independent simulated looks; not a production benchmark.')

if __name__=='__main__':
    Path('outputs').mkdir(parents=True, exist_ok=True)
    r=simulate(); print(json.dumps(r,indent=2));Path('outputs/monitoring_simulation.json').write_text(json.dumps(r,indent=2)+'\n')
