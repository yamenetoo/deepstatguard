"""Synthetic deployment with drift, delayed labels, and service degradation."""
from pathlib import Path
import numpy as np
import pandas as pd
from deepstatguard import ProductionMonitor


def main(output='outputs'):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2026)
    ref=pd.DataFrame({'signal':rng.normal(size=1200),'region':rng.choice(['A','B'],1200)})
    # In-memory journal for repeatable demo. Use database='monitor.sqlite' for persistence.
    with ProductionMonitor(ref,model_id='demo-v1',risk_limits={'error':.15,'service_failure':.03},
                           enable_inference=True,metric_limits={'accuracy':('min',.85),'latency_p95_ms':('max',150)}) as m:
        for t in range(1,13):
            shifted=t>=7;n=1000
            x=pd.DataFrame({'signal':rng.normal(1.3 if shifted else 0,1,n),'region':rng.choice(['A','B','C'] if shifted else ['A','B'],n)})
            y=rng.integers(0,2,n); error=rng.random(n)<(.28 if shifted else .05);pred=np.where(error,1-y,y)
            failure=rng.random(n)<(.09 if shifted else .005); latency=rng.lognormal(np.log(180 if shifted else 65),.25,n)
            # Unlabeled window 4: no accuracy/error claim. Others are independent simulated units.
            r=m.update(f'window-{t:02}',x,y_true=None if t==4 else y,y_pred=pred,latency_ms=latency,
                       service_errors=failure,risk_events={'service_failure':failure},iid_untouched=True,
                       timestamp=f'2026-12-{t:02}T00:00:00+00:00')
            print(t, round(r['drift']['signal']['distance'],3),r['performance'].get('accuracy'),len(r['alerts']),[v['status'] for v in r['risks']])
        m.report(out/'production_monitor.html');m.report(out/'production_monitor.json')

if __name__=='__main__':main()
