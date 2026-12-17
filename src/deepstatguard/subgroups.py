"""Predeclared subgroup error-rate evidence; not a fairness certification."""
import numpy as np
import pandas as pd
from .evidence import risk_envelope


def subgroup_risk(y_true,y_pred,groups,limits,*,alpha=.05,design='unknown',test_untouched=False):
    """Simultaneous conditional error rates for fixed string-valued groups.
    Requires IID untouched evaluation units for inference. Empty groups stay unassessed;
    unknown groups are rejected so a monitored group cannot silently disappear.
    """
    y,p,g=map(np.asarray,(y_true,y_pred,groups))
    if y.ndim!=1 or not len(y) or p.shape!=y.shape or g.shape!=y.shape or pd.isna(y).any() or pd.isna(p).any() or pd.isna(g).any() or not limits or not all(isinstance(k,str) and k for k in limits) or not all(isinstance(k,str) for k in g) or not set(g)<=set(limits): raise ValueError('Aligned labels, string groups and fixed group limits required')
    result=risk_envelope({k:((y!=p)[g==k],v) for k,v in limits.items()},alpha=alpha,design=design,test_untouched=test_untouched)
    observed=[r['risk'] for r in result['endpoints'] if r['risk'] is not None]
    result['observed_error_gap']=max(observed)-min(observed) if len(observed)>=2 else None
    result['scope']='Conditional subgroup error; observed gap descriptive, not a fairness guarantee or a test of equal errors.'
    return result
