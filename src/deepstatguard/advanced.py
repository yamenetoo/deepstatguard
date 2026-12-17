"""Additional statistical tests with explicit assumptions and bounded resources."""
import math
import numpy as np
from scipy.spatial.distance import cdist


def e_bh(evalues, alpha=.05):
    """e-BH FDR control for a fixed family of valid e-values, arbitrary dependence.

    Inputs must be e-values, not running maxima or reciprocals of ordinary p-values.
    """
    e = np.asarray(evalues, float)
    if e.ndim != 1 or not len(e) or np.isnan(e).any() or np.any(e < 0) or not 0 < alpha < 1:
        raise ValueError('Nonnegative e-values and alpha in (0,1) required')
    order = np.argsort(-e, kind='stable'); m = len(e)
    k = np.flatnonzero(e[order] >= m/(alpha*np.arange(1,m+1)))
    reject = np.zeros(m, bool)
    if len(k): reject[order[:k[-1]+1]] = True
    return reject


def cluster_mean_interval(cluster_losses, *, alpha=.05, independent_clusters=False):
    """Hoeffding CI for equally weighted independent cluster mean risks in [0,1].

    Arbitrary within-cluster dependence; targets average expected cluster mean, not
    individual-weighted risk. Clusters must be independent and sampling prespecified.
    """
    if independent_clusters is not True or not 0 < alpha < 1:
        raise ValueError('Confirm independent clusters and valid alpha')
    means = []
    for v in cluster_losses:
        a = np.asarray(v,float)
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
            raise ValueError('Nonempty bounded cluster losses required')
        means.append(float(a.mean()))
    if not means: raise ValueError('At least one cluster required')
    n = len(means); mean = float(np.mean(means)); radius = math.sqrt(math.log(2/alpha)/(2*n))
    return dict(n_clusters=n, mean=mean, lower=max(0.,mean-radius), upper=min(1.,mean+radius), alpha=alpha)


def mmd_permutation_test(reference, current, *, permutations=499, seed=0, exchangeable=False):
    """RBF MMD biased statistic, pooled label-invariant bandwidth, Monte Carlo p-value.

    Under null pooled observations exchangeable. Single prespecified look only;
    overlapping/repeated windows need separate error control.
    """
    if exchangeable is not True: raise ValueError('Confirm pooled exchangeability')
    a,b = np.asarray(reference,float),np.asarray(current,float)
    if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not a.shape[1]
            or min(len(a),len(b))<2 or len(a)+len(b)>600 or not np.isfinite(a).all()
            or not np.isfinite(b).all() or type(permutations) is not int or not 1<=permutations<=9999):
        raise ValueError('Finite matched matrices, 4–600 pooled rows and 1–9999 permutations required')
    z=np.vstack((a,b)); d=cdist(z,z,'sqeuclidean')
    if not np.isfinite(d).all(): raise ValueError('Distance overflow')
    positive=d[d>0]; bw=float(np.median(positive)) if len(positive) else 1.
    k=np.exp(-.5*(d/bw)); n=len(a); N=len(z); w=np.full(N,-1/len(b)); w[:n]=1/n
    observed=max(0.,float(w@k@w)); rng=np.random.default_rng(seed); exceed=0
    for start in range(0,permutations,64):
        rows=np.stack([rng.permutation(w) for _ in range(min(64,permutations-start))])
        values=np.sum((rows@k)*rows,axis=1)
        exceed+=int(np.sum(values>=observed-1e-12))
    return dict(mmd_squared=observed,p_value=(1+exceed)/(1+permutations),bandwidth_squared=bw,permutations=permutations,reference_n=n,current_n=len(b))
