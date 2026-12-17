"""Multivariate distribution and operational diagnostics (descriptive by default)."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import wasserstein_distance


def multivariate_shift(reference,current,*,projections=64,seed=0,max_rows=1000):
    """Reference-standardized sliced W1, RBF MMD² (biased), covariance and correlation shift.
    Complete finite numeric matrices, same columns. Seeded subsampling, O(max_rows²).
    No p-value or universal threshold; changing the sample size changes estimators.
    """
    a,b=np.asarray(reference,float),np.asarray(current,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or a.shape[1]==0 or min(len(a),len(b))<2 or not np.isfinite(a).all() or not np.isfinite(b).all() or type(projections) is not int or projections<1 or type(max_rows) is not int or not 2<=max_rows<=5000: raise ValueError('Invalid complete matrices or resource limits')
    rng=np.random.default_rng(seed); mean=a.mean(0); sd=a.std(0); sd=np.where(sd>0,sd,1.)
    a,b=(a-mean)/sd,(b-mean)/sd
    a=a[rng.choice(len(a),min(len(a),max_rows),replace=False)]; b=b[rng.choice(len(b),min(len(b),max_rows),replace=False)]
    if not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Standardization overflow')
    directions=rng.normal(size=(a.shape[1],projections)); directions/=np.linalg.norm(directions,axis=0)
    ap,bp=a@directions,b@directions
    sw=float(np.mean([wasserstein_distance(ap[:,i],bp[:,i]) for i in range(projections)]))
    # Median bandwidth on reference only; constant reference uses 1.
    d=pdist(a,'sqeuclidean'); positive=d[d>0]; bw=float(np.median(positive)) if len(positive) else 1.
    def kernel(x,y): return np.exp(-cdist(x,y,'sqeuclidean')/(2*bw)).mean()
    mmd=max(0.,float(kernel(a,a)+kernel(b,b)-2*kernel(a,b)))
    ca,cb=np.atleast_2d(np.cov(a,rowvar=False)),np.atleast_2d(np.cov(b,rowvar=False))
    def corr(c):
        s=np.sqrt(np.maximum(np.diag(c),0)); den=np.outer(s,s); return np.divide(c,den,out=np.zeros_like(c),where=den>0)
    return dict(sliced_wasserstein=sw,mmd_squared_biased=mmd,rbf_bandwidth_squared=bw,covariance_frobenius=float(np.linalg.norm(ca-cb)),correlation_frobenius=float(np.linalg.norm(corr(ca)-corr(cb))),mean_shift_l2=float(np.linalg.norm(a.mean(0)-b.mean(0))),reference_n=len(a),current_n=len(b),projections=projections,seed=seed)


def slo_summary(latencies_ms, *, limit_ms, service_errors=None):
    """Descriptive latency exceedance, tail quantiles and service reliability."""
    a=np.asarray(latencies_ms,float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any(a<0) or not np.isfinite(limit_ms) or limit_ms<0: raise ValueError('Invalid latency or limit')
    r=dict(n=len(a),mean_ms=float(a.mean()),p50_ms=float(np.quantile(a,.5)),p95_ms=float(np.quantile(a,.95)),p99_ms=float(np.quantile(a,.99)),exceedance_rate=float(np.mean(a>limit_ms)),limit_ms=float(limit_ms))
    if service_errors is not None:
        e=np.asarray(service_errors)
        if e.shape!=a.shape or not np.isin(e,[0,1]).all(): raise ValueError('Aligned binary errors required')
        r['service_error_rate']=float(e.mean())
    return r
