"""Split conformal absolute residual intervals and LAC classification sets."""
import numpy as np
from .metrics import validate,calibration

def conformal_quantile(scores,alpha=.1):
    s=np.asarray(scores,float)
    if s.ndim!=1 or not len(s) or not np.isfinite(s).all() or not 0<alpha<1:raise ValueError('Invalid scores or alpha')
    k=int(np.ceil((len(s)+1)*(1-alpha)))
    return float(np.sort(s)[k-1]) if k<=len(s) else float('inf')

class SplitConformalRegressor:
    def fit(self,y_cal,pred_cal,*,alpha=.1):
        y,p=validate(y_cal,pred_cal,'regression');self.q_=conformal_quantile(abs(y-p),alpha);return self
    def predict(self,pred):
        p=np.asarray(pred,float)
        if p.ndim!=1 or not np.isfinite(p).all():raise ValueError('Invalid predictions')
        return np.column_stack([p-self.q_,p+self.q_])

class SplitConformalClassifier:
    def fit(self,y_cal,prob_cal,classes,*,alpha=.1):
        y=np.asarray(y_cal);calibration(y,prob_cal,classes);self.classes_=np.asarray(classes);p=np.asarray(prob_cal,float);self.q_=conformal_quantile(1-p[(y[:,None]==self.classes_[None,:])],alpha);return self
    def predict(self,prob):
        p=np.asarray(prob,float)
        if p.ndim!=2 or p.shape[1]!=len(self.classes_) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.allclose(p.sum(1),1):raise ValueError('Invalid probabilities')
        return (1-p)<=self.q_
