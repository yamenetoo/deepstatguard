"""Main user interface: evaluate fixed predictions on an untouched test set."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .data import audit_data
from .metrics import validate,evaluate,calibration
from .statistics import paired_comparison,holm,bootstrap_mean,accuracy_precision_n
from .diagnostics import seed_stability,training_history
from .recommendations import recommendations

@dataclass
class AuditResult:
    data: dict
    def to_dict(self): return self.data
    def report(self, path=None, *, format='html'):
        from .report import render
        value=render(self.data,format)
        if path is not None: Path(path).write_text(value,encoding='utf-8')
        return value

class Auditor:
    def __init__(self, *, y_test, y_pred=None, model=None, X_test=None, X_train=None,y_train=None,y_train_pred=None,task='classification',probabilities=None,classes=None,baselines=None,seed_predictions=None,history=None,design='unknown',test_untouched=False,alpha=.05,n_resamples=1000,random_state=42,precision=.05,train_ids=None,test_ids=None,train_groups=None,test_groups=None,train_times=None,test_times=None,risk_limits=None,confidence_thresholds=None,selective_max_risk=.1):
        if not isinstance(test_untouched,(bool,np.bool_)): raise ValueError('test_untouched must be boolean')
        if design not in {'unknown','iid','grouped','temporal'}: raise ValueError('Invalid design')
        if not 0<alpha<1 or n_resamples<100: raise ValueError('Invalid inference settings')
        if y_pred is None:
            if model is None or X_test is None: raise ValueError('Provide y_pred or fitted model and X_test')
            y_pred=model.predict(X_test)
        if probabilities is None and task=='classification' and model is not None and X_test is not None and hasattr(model,'predict_proba'):
            probabilities=model.predict_proba(X_test)
            if classes is None: classes=getattr(model,'classes_',None)
        if y_train_pred is None and model is not None and X_train is not None and y_train is not None: y_train_pred=model.predict(X_train)
        self.y,self.p=validate(y_test,y_pred,task);self.task=task;self.alpha=alpha;self.n_resamples=n_resamples;self.seed=random_state;self.precision=precision
        self.probabilities=probabilities;self.classes=classes;self.baselines=baselines or {};self.seed_predictions=seed_predictions;self.history=history;self.design=design;self.test_untouched=bool(test_untouched)
        self.y_train=y_train;self.y_train_pred=y_train_pred
        self.data_args=dict(X_train=X_train,X_test=X_test,y_train=y_train,train_ids=train_ids,test_ids=test_ids,train_groups=train_groups,test_groups=test_groups,train_times=train_times,test_times=test_times)
        self.risk_limits=risk_limits;self.confidence_thresholds=confidence_thresholds;self.selective_max_risk=selective_max_risk
        self.result=None
    def run(self):
        details,findings,blockers=audit_data(self.y,**self.data_args)
        if self.design!='iid': blockers.append('IID test observations not declared; cluster/time-aware inference is not implemented.')
        if not self.test_untouched: blockers.append('Untouched test set not confirmed; selection bias may invalidate inference.')
        infer=not blockers
        if self.task=='classification':
            classes=np.unique(self.y); counts=[int(np.sum(self.y==c)) for c in classes]; details['test_class_counts']={str(c):n for c,n in zip(classes,counts)}
            ratio=min(counts)/max(counts);findings.append(dict(code='class_balance',status='warning' if len(classes)<2 or ratio<.2 else 'clear',message=f'Observed class count ratio (minority/majority): {ratio:.3f}. Threshold 0.2 is a heuristic; a single observed class cannot assess discrimination.'))
            details['approx_test_n_for_accuracy_precision']=accuracy_precision_n(self.precision,self.alpha);details['target_half_width']=self.precision
        perf=evaluate(self.y,self.p,self.task,infer=infer,alpha=self.alpha,n_resamples=self.n_resamples,seed=self.seed)
        from .extended import classification_metrics,regression_metrics,probability_metrics
        perf.update(classification_metrics(self.y,self.p) if self.task=='classification' else regression_metrics(self.y,self.p))
        if self.probabilities is not None:
            if self.task!='classification' or self.classes is None: raise ValueError('Classification probabilities require explicit class order')
            perf['calibration']=calibration(self.y,self.probabilities,self.classes)
            prob=np.asarray(self.probabilities,float); cls=np.asarray(self.classes)
            if not np.isin(self.p,cls).all() or not np.allclose(prob[np.arange(len(self.p)),(self.p[:,None]==cls).argmax(1)],prob.max(1),atol=1e-10,rtol=0): raise ValueError('Predictions must agree with maximum-probability classes; audit threshold-based decisions separately without probabilities.')
            perf['probability_metrics']=probability_metrics(self.y,prob,cls)
        else: findings.append(dict(code='calibration',status='not_checked',message='Class probabilities not supplied; probability calibration unavailable.')) if self.task=='classification' else None
        if self.y_train_pred is not None:
            if self.y_train is None: raise ValueError('Training predictions require y_train')
            a,b=validate(self.y_train,self.y_train_pred,self.task);train=evaluate(a,b,self.task)
            gap=train['accuracy']-perf['accuracy'] if self.task=='classification' else perf['mae']-train['mae']
            findings.append(dict(code='generalization_gap',status='descriptive',message='Positive gap indicates worse test performance; sampling, distribution shift and model fitting can all contribute.',value=float(gap)))
        comparisons=[]
        for name,p in self.baselines.items():
            _,b=validate(self.y,p,self.task);x=paired_comparison(self.y,self.p,b,self.task);diff=x.pop('difference');x['baseline']=str(name)
            if infer: x['mean_loss_improvement_ci']=bootstrap_mean(diff,alpha=self.alpha,n_resamples=self.n_resamples,seed=self.seed)
            else: x['p_value']=None
            comparisons.append(x)
        if infer and comparisons:
            adjusted=holm([c['p_value'] for c in comparisons]);
            for c,q in zip(comparisons,adjusted): c.update(p_holm=float(q),reject_equal_win_loss=bool(q<=self.alpha))
        result=dict(version='0.3.0',task=self.task,settings=dict(design=self.design,test_untouched=self.test_untouched,alpha=self.alpha,n_resamples=self.n_resamples,random_state=self.seed),inference_enabled=infer,inference_blockers=blockers,data=details,findings=findings,metrics=perf,comparisons=comparisons,limitations=['No diagnostic certifies model validity or detects all leakage.','Intervals are pointwise, conditional on fitted models and independent test units; not simultaneous or training-variance intervals.','Holm correction covers supplied pre-specified paired tests only. Regression sign tests assess win/loss probability, not equal mean loss.','A non-significant result is not proof of equivalence or adequacy.','No automatic training sample-size, architecture or hyperparameter guarantee.'])
        if self.seed_predictions is not None: result['seed_stability']=seed_stability(self.y,self.seed_predictions,self.task)
        if self.history is not None: result['training_history']=training_history(*self.history)
        from .evidence import risk_envelope
        endpoints={}; selective=[]
        if self.risk_limits is not None:
            if self.task!='classification': raise ValueError('risk_limits currently supports classification')
            for name,limit in self.risk_limits.items():
                if name=='error': x=self.y!=self.p
                else: raise ValueError('Supported risk endpoint: error')
                endpoints[name]=(x,limit)
        if self.confidence_thresholds is not None:
            if self.task!='classification' or self.probabilities is None:raise ValueError('Selective risk requires classification probabilities')
            ts=np.asarray(self.confidence_thresholds,float)
            if ts.ndim!=1 or not len(ts) or not np.isfinite(ts).all() or np.any((ts<0)|(ts>1)) or len(np.unique(ts))!=len(ts):raise ValueError('Invalid thresholds')
            for t in ts:
                m=prob.max(1)>=t;name=f'accepted@{t}';endpoints[name]=((self.y!=self.p)[m],self.selective_max_risk);selective.append((name,float(t),float(m.mean())))
        if endpoints:
            result['risk_envelope']=risk_envelope(endpoints,alpha=self.alpha,design='iid' if infer else 'unknown',test_untouched=infer)
            for row in result['risk_envelope']['endpoints']:
                for name,t,c in selective:
                    if row['endpoint']==name: row.update(threshold=t,coverage=c)
            result['limitations'].append('Risk envelope is simultaneous only within its predeclared endpoint family; other tests and intervals use separate error budgets.')
        result['recommendations']=recommendations(result)
        self.result=AuditResult(result);return self.result
    def report(self,path=None,*,format='html'):
        if self.result is None: raise RuntimeError('Call run() first')
        return self.result.report(path,format=format)
