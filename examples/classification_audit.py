"""Independent synthetic binary test observations: MLP vs fixed baselines."""
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from deepstatguard import Auditor
rng=np.random.default_rng(2026)
def sample(n):
    x=rng.normal(size=(n,4)); p=expit(2*x[:,0]*x[:,1]+1.5*x[:,2]);return x,rng.binomial(1,p)
a,c=sample(1500);b,d=sample(600)
models=[make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(24,12),max_iter=400,random_state=i)).fit(a,c) for i in [3,7,11]]
base=make_pipeline(StandardScaler(),LogisticRegression()).fit(a,c);dummy=DummyClassifier(strategy='most_frequent').fit(a,c)
r=Auditor(model=models[0],X_train=a,X_test=b,y_train=c,y_test=d,baselines={'logistic regression':base.predict(b),'majority':dummy.predict(b)},seed_predictions=[m.predict(b) for m in models],design='iid',test_untouched=True).run()
Path('outputs').mkdir(exist_ok=True);r.report('outputs/classification_audit.html');r.report('outputs/classification_audit.json',format='json');print('Synthetic classification accuracy:',r.data['metrics']['accuracy'])
