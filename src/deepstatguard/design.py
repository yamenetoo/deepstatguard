"""Additional inferential tools. Caller must establish independent sampling units."""
import numpy as np
from scipy.stats import norm,binom
from .evidence import binomial_bounds

def test_size_for_risk(max_risk,*,alpha=.05,family_size=1):
    """Minimum n to place simultaneous upper bound <= limit with zero events.
    Uses the same two-tail Bonferroni allocation as risk_envelope; not power.
    """
    if not 0<max_risk<1 or not 0<alpha<1 or not isinstance(family_size,int) or family_size<1:raise ValueError('Invalid settings')
    d=alpha/(2*family_size);return int(np.ceil(np.log(d)/np.log1p(-max_risk)))

def risk_certification_power(n,true_risk,max_risk,*,alpha=.05,family_size=1):
    """Exact marginal probability of within-limit decision for a single endpoint."""
    if not isinstance(n,int) or n<1 or not 0<=true_risk<=1 or not 0<max_risk<1 or not 0<alpha<1 or not isinstance(family_size,int) or family_size<1:raise ValueError('Invalid settings')
    # CP upper <= limit iff binomial CDF at the limit <= tail alpha.
    delta=alpha/(2*family_size);lo=-1;hi=n
    while hi-lo>1:
        k=(hi+lo)//2
        if binom.cdf(k,n,max_risk)<=delta:lo=k
        else:hi=k
    return float(binom.cdf(lo,n,true_risk))

def paired_bounded_loss_interval(loss_a,loss_b,*,bound=1.,alpha=.05,family_size=1):
    """Hoeffding simultaneous interval for mean loss improvement (B - A).
    Losses must be pre-defined in [0,bound], rows IID, models frozen.
    """
    a=np.asarray(loss_a,float);b=np.asarray(loss_b,float)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(bound) or bound<=0 or np.any((a<0)|(a>bound)|(b<0)|(b>bound)) or not 0<alpha<1 or not isinstance(family_size,int) or family_size<1:raise ValueError('Invalid bounded losses or settings')
    mean=float(np.mean(b-a));rad=bound*np.sqrt(2*np.log(2*family_size/alpha)/len(a));return dict(mean_improvement=mean,lower=float(max(-bound,mean-rad)),upper=float(min(bound,mean+rad)),n=len(a),bound=float(bound),family_size=family_size,alpha=alpha)
