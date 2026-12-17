"""Pre-training study planning and leakage-safe numeric baseline comparisons.
No universal sample-size or optimal architecture claim is made.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold,KFold,GroupKFold,TimeSeriesSplit,cross_validate,learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.neural_network import MLPClassifier,MLPRegressor
from .statistics import accuracy_precision_n

class ResearchAdvisor:
    def __init__(self,data,target,*,task,design='unknown',random_state=42):
        if task not in ('classification','regression') or design not in ('unknown','iid','grouped','temporal'):raise ValueError('Declare task and design')
        self.df=pd.read_csv(data) if isinstance(data,(str,__import__('pathlib').Path)) else pd.DataFrame(data).copy()
        if target not in self.df or len(self.df)<2 or self.df[target].isna().any():raise ValueError('Target missing or invalid')
        self.target=target;self.task=task;self.design=design;self.seed=random_state
    def analyze(self):
        x=self.df.drop(columns=[self.target]);y=self.df[self.target];n,d=x.shape
        return dict(n=n,features=d,numeric_features=int(x.select_dtypes(include='number').shape[1]),missing_by_feature={str(k):int(v) for k,v in x.isna().sum().items()},duplicate_rows=int(self.df.duplicated().sum()),target_counts={str(k):int(v) for k,v in y.value_counts().items()} if self.task=='classification' else None,design=self.design,feature_sample_ratio=d/n,notes=['Rows supplied here must be development data, not a final test set.','Sample/feature ratio is descriptive, not a deep-learning adequacy criterion.','Confirm feature availability at prediction time and group/time structure.'])
    def recommend_models(self):
        return {'candidates':['dummy','linear','forest','mlp'],'loss':'cross-entropy (classification probabilities)' if self.task=='classification' else 'squared or absolute error according to the scientific objective','optimizer':'Adam is a candidate for MLP; compare alternatives on development data','architecture':'Begin with one small hidden layer, compare widths/depths on development folds only. No optimal architecture guarantee.'}
    def design_experiment(self,*,accuracy_half_width=.05,alpha=.05):
        return dict(design=self.design,split={'iid':'stratified random for classification; independent final test','grouped':'split by independent group; group-aware final inference needed','temporal':'chronological splits; consider gap for overlapping windows','unknown':'identify independent sampling units before choosing splits'}[self.design],approx_test_n_accuracy=accuracy_precision_n(accuracy_half_width,alpha) if self.task=='classification' else None,notes=['Use development data to choose model and preprocessing. Freeze candidate family and thresholds before independent test.','Test size is approximate precision planning, not training sample size.'])
    def _cv(self,folds,groups):
        if not isinstance(folds,int) or folds<2:raise ValueError('folds must be at least 2')
        if self.design=='unknown':raise ValueError('Declare study design before cross-validation')
        if self.design=='grouped':
            if groups is None or len(groups)!=len(self.df) or pd.isna(groups).any():raise ValueError('Aligned nonmissing groups required')
            return GroupKFold(folds)
        if self.design=='temporal':return TimeSeriesSplit(folds)
        return StratifiedKFold(folds,shuffle=True,random_state=self.seed) if self.task=='classification' else KFold(folds,shuffle=True,random_state=self.seed)
    def _xy(self,groups=None,exclude=()):
        x=self.df.drop(columns=[self.target,*exclude]);y=self.df[self.target].to_numpy()
        if x.shape[1]==0 or x.select_dtypes(include='number').shape[1]!=x.shape[1] or np.isinf(x.to_numpy(dtype=float)).any():raise ValueError('Numeric features only; encode categoricals in a fold-local pipeline or exclude them; infinities invalid')
        return x,y
    def compare_models(self,*,folds=5,groups=None,exclude=(),models=None):
        x,y=self._xy(groups,exclude);cv=self._cv(folds,groups)
        if models is None:
            if self.task=='classification':models={'dummy':DummyClassifier(strategy='prior'),'linear':LogisticRegression(max_iter=1000),'forest':RandomForestClassifier(n_estimators=100,random_state=self.seed),'mlp':MLPClassifier(hidden_layer_sizes=(32,),max_iter=300,random_state=self.seed)}
            else:models={'dummy':DummyRegressor(),'linear':Ridge(),'forest':RandomForestRegressor(n_estimators=100,random_state=self.seed),'mlp':MLPRegressor(hidden_layer_sizes=(32,),max_iter=300,random_state=self.seed)}
        scoring='balanced_accuracy' if self.task=='classification' else 'neg_mean_absolute_error';rows=[]
        for name,m in models.items():
            pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clone(m));res=cross_validate(pipe,x,y,groups=groups,cv=cv,scoring=scoring,error_score='raise');scores=res['test_score'];rows.append(dict(model=str(name),score_name=scoring,mean_score=float(scores.mean()),fold_sd=float(scores.std(ddof=1)),fold_scores=scores.tolist()))
        return dict(models=sorted(rows,key=lambda a:-a['mean_score']),note='Development-fold scores only; folds overlap in training and are not independent replicates. No significance claim. Temporal rows must be sorted before calling; group identifiers and time predictors should be excluded if inappropriate.')
    def learning_curve(self,estimator,*,folds=5,groups=None,exclude=(),train_sizes=(.3,.6,1.)):
        x,y=self._xy(groups,exclude);cv=self._cv(folds,groups);pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clone(estimator));scoring='accuracy' if self.task=='classification' else 'neg_mean_absolute_error';sizes,tr,va=learning_curve(pipe,x,y,groups=groups,cv=cv,scoring=scoring,train_sizes=train_sizes,error_score='raise',shuffle=self.design=='iid',random_state=self.seed);return dict(train_sizes=sizes.tolist(),train_mean=tr.mean(1).tolist(),validation_mean=va.mean(1).tolist(),validation_sd=va.std(1,ddof=1).tolist(),scoring=scoring,note='Descriptive development learning curve. No extrapolation or guaranteed training sample size; grouped subset sizes may truncate groups.')
