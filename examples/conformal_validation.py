"""Repeated split conformal coverage with a fixed predictor and IID residuals."""
import json
from pathlib import Path
import numpy as np
from deepstatguard import SplitConformalRegressor
rng=np.random.default_rng(42);R=2000;n=99;alpha=.1;hits=[];widths=[]
for i in range(R):
    y=rng.standard_t(4,n);m=SplitConformalRegressor().fit(y,np.zeros(n),alpha=alpha);lo,hi=m.predict([0])[0];hits.append(lo<=rng.standard_t(4)<=hi);widths.append(hi-lo)
res=dict(replications=R,calibration_n=n,nominal_coverage=1-alpha,empirical_coverage=float(np.mean(hits)),mean_interval_width=float(np.mean(widths)),seed=42,distribution='Student t, df=4')
Path('outputs').mkdir(exist_ok=True);Path('outputs/conformal_validation.json').write_text(json.dumps(res,indent=2));print(res)
