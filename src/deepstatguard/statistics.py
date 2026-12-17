"""Statistical primitives; inference assumes independent held-out units."""
import numpy as np
from scipy.stats import norm, binomtest


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('p-values must be a finite vector in [0, 1]')
    order = np.argsort(p, kind='stable')
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adjusted


def wilson(k, n, alpha=.05):
    if not 0 < alpha < 1 or n <= 0 or not 0 <= k <= n:
        raise ValueError('Require 0 < alpha < 1 and 0 <= k <= n, n > 0')
    z = norm.ppf(1-alpha/2); p = k/n; den = 1+z*z/n
    mid = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,mid-half)), float(min(1,mid+half))]


def accuracy_precision_n(half_width=.05, alpha=.05):
    """Conservative normal-approximation planning for accuracy, not training size."""
    if not 0 < half_width < .5 or not 0 < alpha < 1:
        raise ValueError('Invalid half width or alpha')
    return int(np.ceil(norm.ppf(1-alpha/2)**2/(4*half_width**2)))


def bootstrap_mean(values, *, alpha=.05, n_resamples=1000, seed=42, transform=None):
    """Pointwise percentile interval, conditional on fitted models; O(n) memory."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v)<2 or not np.isfinite(v).all():
        raise ValueError('At least two finite observations required')
    if n_resamples < 100 or not 0 < alpha < 1:
        raise ValueError('Require >=100 resamples and 0 < alpha < 1')
    rng=np.random.default_rng(seed); draws=np.empty(n_resamples)
    for i in range(n_resamples):
        draws[i]=v[rng.integers(len(v),size=len(v))].mean()
    if transform is not None: draws=transform(draws)
    return np.quantile(draws,[alpha/2,1-alpha/2]).tolist()


def paired_comparison(y, pred, baseline, task):
    """Exact McNemar or exact sign test; two-sided. No independent-model claim."""
    y=np.asarray(y); a=np.asarray(pred); b=np.asarray(baseline)
    if y.ndim != 1 or y.shape!=a.shape or y.shape!=b.shape or not len(y):
        raise ValueError('Paired predictions must be nonempty aligned vectors')
    if task=='classification':
        a_loss=(a!=y).astype(float); b_loss=(b!=y).astype(float)
        method='Exact McNemar (equal marginal error probabilities)'
    elif task=='regression':
        a_loss=np.abs(a.astype(float)-y.astype(float)); b_loss=np.abs(b.astype(float)-y.astype(float))
        method='Exact sign test (equal win/loss probabilities among non-ties)'
    else: raise ValueError('Unknown task')
    diff=b_loss-a_loss
    wins=int(np.sum(diff>0)); losses=int(np.sum(diff<0)); ties=len(y)-wins-losses
    p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.0
    return dict(method=method,p_value=p,wins=wins,losses=losses,ties=ties,mean_loss_improvement=float(diff.mean()),difference=diff)
