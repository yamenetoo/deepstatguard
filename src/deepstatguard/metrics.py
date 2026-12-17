"""Metrics and top-label calibration for supervised predictions."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, r2_score, roc_auc_score
from .statistics import wilson, bootstrap_mean


def validate(y,p,task):
    y=np.asarray(y); p=np.asarray(p)
    if y.ndim!=1 or p.ndim!=1 or y.shape!=p.shape or len(y)<2: raise ValueError('Expected aligned 1-D vectors of at least two observations')
    if task=='regression':
        y=y.astype(float);p=p.astype(float)
        if not np.isfinite(y).all() or not np.isfinite(p).all(): raise ValueError('Regression values must be finite')
    elif task=='classification':
        import pandas as pd
        if pd.isna(y).any() or pd.isna(p).any(): raise ValueError('Missing labels are not allowed')
    else: raise ValueError('task must be classification or regression')
    return y,p


def calibration(y,proba,classes,n_bins=10):
    if not isinstance(n_bins,int) or n_bins<1: raise ValueError('n_bins must be a positive integer')
    p=np.asarray(proba,dtype=float); cls=np.asarray(classes)
    if cls.ndim!=1 or len(cls)<2 or len(set(cls.tolist()))!=len(cls) or p.shape!=(len(y),len(cls)):
        raise ValueError('Probability columns must correspond to unique class labels')
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.allclose(p.sum(1),1,atol=1e-6): raise ValueError('Invalid probabilities: rows must sum to 1')
    if not np.isin(y,cls).all(): raise ValueError('True labels missing from probability classes')
    target=(np.asarray(y)[:,None]==cls[None,:]).astype(float); correct=(cls[p.argmax(1)]==y); conf=p.max(1)
    bins=np.minimum((conf*n_bins).astype(int),n_bins-1); rows=[]; ece=0.
    for j in range(n_bins):
        m=bins==j; n=int(m.sum())
        if not n: continue
        acc=float(correct[m].mean()); avg=float(conf[m].mean()); ece+=n/len(y)*abs(acc-avg)
        rows.append(dict(lower=j/n_bins,upper=(j+1)/n_bins,n=n,accuracy=acc,confidence=avg))
    out=dict(top_label_ece=float(ece),multiclass_brier=float(np.mean(np.sum((p-target)**2,axis=1))),log_loss=float(-np.log(np.clip(p[target.astype(bool)],1e-15,1)).mean()),bins=rows)
    if len(cls)==2 and len(np.unique(y))==2: out['roc_auc']=float(roc_auc_score(y==cls[1],p[:,1]))
    return out


def evaluate(y,p,task,*,infer=False,alpha=.05,n_resamples=1000,seed=42):
    if task=='classification':
        cls=np.unique(np.concatenate([y,p])); correct=(y==p); n=len(y)
        counts=[dict(label=str(c),n=int(np.sum(y==c))) for c in cls]
        # Balanced accuracy defined over classes actually observed in y.
        bal=float(np.mean([np.mean(p[y==c]==c) for c in np.unique(y)]))
        out=dict(accuracy=float(accuracy_score(y,p)),balanced_accuracy=bal,macro_f1=float(f1_score(y,p,labels=cls,average='macro',zero_division=0)),class_counts=counts,confusion_matrix=[[n]] if len(cls)==1 else confusion_matrix(y,p,labels=cls).tolist(),labels=[str(c) for c in cls])
        if infer: out['accuracy_ci']=wilson(int(correct.sum()),n,alpha)
    else:
        err=p-y; sq=err**2; ab=np.abs(err)
        out=dict(mae=float(ab.mean()),rmse=float(np.sqrt(sq.mean())),mean_error=float(err.mean()),r2=None if np.ptp(y)==0 else float(r2_score(y,p)))
        if infer:
            out['mae_ci']=bootstrap_mean(ab,alpha=alpha,n_resamples=n_resamples,seed=seed)
            out['rmse_ci']=bootstrap_mean(sq,alpha=alpha,n_resamples=n_resamples,seed=seed,transform=np.sqrt)
    return out
