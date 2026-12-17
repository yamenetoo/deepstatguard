"""Illustrative exact McNemar + Holm experiment under a known complete null."""
import argparse,json
from pathlib import Path
import numpy as np
from deepstatguard.statistics import paired_comparison,holm,wilson

def main():
    p=argparse.ArgumentParser();p.add_argument('--replications',type=int,default=1000);p.add_argument('--n',type=int,default=100);p.add_argument('--comparisons',type=int,default=5);p.add_argument('--seed',type=int,default=2026);a=p.parse_args()
    if min(a.replications,a.n,a.comparisons)<1: p.error('Positive counts required')
    rng=np.random.default_rng(a.seed);raw=corrected=0;y=np.zeros(a.n,dtype=int)
    for _ in range(a.replications):
        main=rng.binomial(1,.2,size=a.n);pvals=[paired_comparison(y,main,rng.binomial(1,.2,size=a.n),'classification')['p_value'] for _ in range(a.comparisons)]
        raw+=int(min(pvals)<=.05);corrected+=int(min(holm(pvals))<=.05)
    out=dict(design='Equal 0.2 error rates, independent observations and shared main predictor',replications=a.replications,n=a.n,comparisons=a.comparisons,seed=a.seed,alpha=.05,raw_fwer=raw/a.replications,holm_fwer=corrected/a.replications,raw_mc_ci=wilson(raw,a.replications),holm_mc_ci=wilson(corrected,a.replications))
    Path('outputs').mkdir(exist_ok=True);Path('outputs/fwer_simulation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
