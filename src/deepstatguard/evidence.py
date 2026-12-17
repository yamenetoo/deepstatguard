"""Simultaneous one-sided risk bounds for a fixed family of Bernoulli endpoints.
No claim is certified without an explicitly independent untouched evaluation set.
"""
import numpy as np
from scipy.stats import beta


def _gate(design, untouched):
    if not isinstance(untouched,(bool,np.bool_)):
        raise ValueError('test_untouched must be boolean')
    return design=='iid' and bool(untouched)


def binomial_bounds(k,n,delta):
    if not isinstance(k,(int,np.integer)) or not isinstance(n,(int,np.integer)) or not 0<=k<=n or n<1 or not 0<delta<1:
        raise ValueError('Invalid binomial counts or tail probability')
    return (0. if k==0 else float(beta.ppf(delta,k,n-k+1)),1. if k==n else float(beta.ppf(1-delta,k+1,n-k)))


def risk_envelope(endpoints, *, alpha=.05, design='unknown', test_untouched=False):
    """Mapping name -> (binary adverse outcomes, maximum acceptable risk).
    Two tails per endpoint share alpha via Bonferroni. No independence across
    endpoints is required; rows within each endpoint must be IID. Fixed family,
    tolerances, models and selection rules before seeing test outcomes.
    """
    if not endpoints or not 0<alpha<1: raise ValueError('Nonempty family and alpha in (0,1) required')
    eligible=_gate(design,test_untouched); delta=alpha/(2*len(endpoints)); rows=[]
    for name,(outcomes,limit) in endpoints.items():
        x=np.asarray(outcomes)
        if x.ndim!=1 or not np.isin(x,[0,1]).all() or not 0<limit<1: raise ValueError('Binary outcomes and risk limit in (0,1) required')
        n=len(x);k=int(x.sum());lo=hi=None;status='not_assessed'
        if n and eligible:
            lo,hi=binomial_bounds(k,n,delta)
            status='within_limit' if hi<=limit else 'above_limit' if lo>limit else 'inconclusive'
        rows.append(dict(endpoint=str(name),n=n,events=k,risk=k/n if n else None,limit=float(limit),lower=lo,upper=hi,status=status))
    return dict(alpha=alpha,family_size=len(rows),per_tail_alpha=delta,inference_enabled=eligible,endpoints=rows,assumptions='Fixed family and limits; independent untouched test units; conditional on frozen models and predeclared selection rules. Not a global model certificate.')


def selective_risk(y,pred,confidence,thresholds,*,max_risk=.1,alpha=.05,design='unknown',test_untouched=False):
    """Simultaneous risk intervals conditional on acceptance at fixed thresholds."""
    from .metrics import validate
    y,pred=validate(y,pred,'classification');c=np.asarray(confidence,float);ts=np.asarray(thresholds,float)
    if c.shape!=y.shape or not np.isfinite(c).all() or np.any((c<0)|(c>1)) or ts.ndim!=1 or not len(ts) or not np.isfinite(ts).all() or np.any((ts<0)|(ts>1)) or len(np.unique(ts))!=len(ts):raise ValueError('Invalid confidence or thresholds')
    masks=[c>=t for t in ts];r=risk_envelope({str(float(t)):((y!=pred)[m],max_risk) for t,m in zip(ts,masks)},alpha=alpha,design=design,test_untouched=test_untouched)
    for row,t,m in zip(r['endpoints'],ts,masks):row.update(threshold=float(t),coverage=float(m.mean()))
    return r
