"""Descriptive univariate shift screening; no automatic causal or leakage claim."""
import numpy as np
from scipy.stats import ks_2samp,wasserstein_distance,energy_distance
from scipy.spatial.distance import jensenshannon


def numeric_drift(reference,current,*,bins=10):
    a=np.asarray(reference,float);b=np.asarray(current,float)
    if a.ndim==1:a=a[:,None]
    if b.ndim==1:b=b[:,None]
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not len(a) or not len(b) or bins<2:raise ValueError('Expected aligned numeric feature matrices')
    rows=[]
    for i in range(a.shape[1]):
        x=a[:,i];y=b[:,i];x=x[np.isfinite(x)];y=y[np.isfinite(y)];row=dict(feature=i,n_reference=len(x),n_current=len(y))
        if len(x)<2 or len(y)<2:rows.append(row);continue
        edges=np.unique(np.quantile(x,np.linspace(0,1,bins+1)))[1:-1];edges=np.r_[-np.inf,edges,np.inf];p=np.histogram(x,edges)[0]+.5;q=np.histogram(y,edges)[0]+.5;p=p/p.sum();q=q/q.sum();sd=np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2)
        row.update(ks_statistic=float(ks_2samp(x,y).statistic),wasserstein=float(wasserstein_distance(x,y)),energy_distance=float(energy_distance(x,y)),jensen_shannon_distance=float(jensenshannon(p,q)),psi=float(np.sum((q-p)*np.log(q/p))),standardized_mean_difference=float((y.mean()-x.mean())/sd) if sd else None,reference_missing=len(a)-len(x),current_missing=len(b)-len(y));rows.append(row)
    return rows
