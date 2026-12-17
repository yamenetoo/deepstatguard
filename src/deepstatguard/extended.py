"""Extended descriptive metrics with explicit undefined-value handling."""
import numpy as np
from scipy import stats
from sklearn import metrics as sm
from .metrics import validate


def _num(x):
    return float(x) if np.isfinite(x) else None

def classification_metrics(y,p):
    y,p=validate(y,p,'classification'); cls=np.unique(np.r_[y,p]);cm=np.array([[len(y)]]) if len(cls)==1 else sm.confusion_matrix(y,p,labels=cls);n=len(y);rows=[]
    def div(a,b):return float(a/b) if b else None
    for i,c in enumerate(cls):
        tp=int(cm[i,i]);fn=int(cm[i].sum()-tp);fp=int(cm[:,i].sum()-tp);tn=n-tp-fn-fp
        rows.append(dict(label=str(c),support=tp+fn,sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),precision=div(tp,tp+fp),npv=div(tn,tn+fn),false_positive_rate=div(fp,fp+tn),false_negative_rate=div(fn,fn+tp),f1=div(2*tp,2*tp+fp+fn),youden_j=(tp/(tp+fn)+tn/(tn+fp)-1) if tp+fn and tn+fp else None))
    return dict(mcc=_num(sm.matthews_corrcoef(y,p)) if len(cls)>1 else None,cohen_kappa=_num(sm.cohen_kappa_score(y,p)) if len(cls)>1 else None,weighted_f1=float(sm.f1_score(y,p,average='weighted',zero_division=0)),macro_precision=float(sm.precision_score(y,p,average='macro',zero_division=0)),macro_recall=float(sm.recall_score(y,p,average='macro',zero_division=0)),error_rate=float(np.mean(y!=p)),per_class=rows)


def regression_metrics(y,p):
    y,p=validate(y,p,'regression');e=p-y; a=np.abs(e); den=np.abs(y)+np.abs(p);nz=y!=0
    return dict(mse=float(np.mean(e**2)),median_absolute_error=float(np.median(a)),error_sd=float(np.std(e,ddof=1)),max_absolute_error=float(a.max()),absolute_error_p90=float(np.quantile(a,.9)),smape=float(200*np.mean(np.divide(a,den,out=np.zeros_like(a),where=den>0))),mape_nonzero=float(100*np.mean(a[nz]/np.abs(y[nz]))) if nz.any() else None,mape_n=int(nz.sum()),pearson_r=_num(stats.pearsonr(y,p).statistic) if np.ptp(y)>0 and np.ptp(p)>0 else None,spearman_rho=_num(stats.spearmanr(y,p).statistic) if np.ptp(y)>0 and np.ptp(p)>0 else None,explained_variance=_num(sm.explained_variance_score(y,p)) if np.ptp(y)>0 else None,mean_underprediction=float(np.mean(np.maximum(-e,0))),mean_overprediction=float(np.mean(np.maximum(e,0))))


def probability_metrics(y,prob,classes):
    from .metrics import calibration
    c=calibration(y,prob,classes);p=np.asarray(prob,float); y=np.asarray(y);cls=np.asarray(classes); target=(y[:,None]==cls[None,:]).astype(int)
    rows=[]
    for i,k in enumerate(cls):
        z=target[:,i]; valid=0<z.sum()<len(z)
        rows.append(dict(label=str(k),roc_auc=float(sm.roc_auc_score(z,p[:,i])) if valid else None,average_precision=float(sm.average_precision_score(z,p[:,i])) if valid else None,brier=float(np.mean((z-p[:,i])**2))))
    vals=[r['roc_auc'] for r in rows if r['roc_auc'] is not None]; ap=[r['average_precision'] for r in rows if r['average_precision'] is not None]
    return dict(macro_ovr_auc=float(np.mean(vals)) if vals else None,macro_average_precision=float(np.mean(ap)) if ap else None,max_calibration_error=max(abs(b['accuracy']-b['confidence']) for b in c['bins']),mean_predictive_entropy=float(np.mean(-np.sum(p*np.log(np.clip(p,1e-15,1)),axis=1))),per_class=rows)
