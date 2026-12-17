"""Deterministic synthetic demo of joint shift and persistent anytime monitoring."""
from pathlib import Path
import json
import numpy as np
from deepstatguard import AnytimeMonitor,multivariate_shift,slo_summary

if __name__=='__main__':
    rng=np.random.default_rng(77); out=Path('outputs'); out.mkdir(exist_ok=True)
    x=rng.normal(size=500); reference=np.column_stack([x,x+rng.normal(0,.1,500)])
    current=np.column_stack([x,-x+rng.normal(0,.1,500)])
    with AnytimeMonitor({'error':.1,'latency_exceedance':.05},database=':memory:',stream_id='demo') as m:
        for i in range(1,21):
            error=rng.binomial(1,.04 if i<=8 else .22,250)
            latency=rng.lognormal(np.log(70 if i<=8 else 170),.3,250)
            m.update(f'window-{i}',{'error':error,'latency_exceedance':latency>150},assumptions_confirmed=True)
        result=dict(history=m.history(),joint_shift=multivariate_shift(reference,current),last_slo=slo_summary(latency,limit_ms=150))
    (out/'anytime_demo.json').write_text(json.dumps(result,indent=2,allow_nan=False))
