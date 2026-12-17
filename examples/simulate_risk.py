"""False within-limit decisions for 10 independent endpoints at boundary risk.
All endpoints have true risk just above the acceptable threshold. Compare
plug-in decision, pointwise two-sided exact intervals, and family intervals.
Vectorized Monte Carlo of the implemented CP decision rule; no competitor benchmark.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from deepstatguard import binomial_bounds
rng=np.random.default_rng(20261217)
R=20000;m=10;n=200;limit=.1;true=.101;alpha=.05
k=rng.binomial(n,true,size=(R,m))
def upper(delta):
    z=beta.ppf(1-delta,k+1,np.maximum(n-k,1));return np.where(k==n,1,z)
point=upper(alpha/2);joint=upper(alpha/(2*m));assert np.isclose(joint[0,0],binomial_bounds(int(k[0,0]),n,alpha/(2*m))[1]);
res={'replications':R,'endpoints':m,'n_per_endpoint':n,'true_risk':true,'risk_limit':limit,'alpha':alpha,'seed':20261217,'family_false_within_limit':{name:float(np.mean(np.any(a<=limit,axis=1))) for name,a in [('plug_in',k/n),('pointwise_CP',point),('simultaneous_CP',joint)]},'simultaneous_interval_coverage':float(np.mean(np.all((np.where(k==0,0,beta.ppf(alpha/(2*m),np.maximum(k,1),n-k+1))<=true)&(joint>=true),axis=1)))}
Path('outputs').mkdir(exist_ok=True);Path('outputs/risk_simulation.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
