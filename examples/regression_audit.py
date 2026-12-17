"""Simulated IID regression; conditional inference on a separately drawn test set."""
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from deepstatguard import Auditor
rng=np.random.default_rng(42)
def sample(n):
    x=rng.normal(size=(n,3)); return x,np.sin(x[:,0])+x[:,1]**2+.25*rng.normal(size=n)
a,c=sample(800);b,d=sample(400)
net=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),max_iter=600,random_state=42)).fit(a,c)
base=LinearRegression().fit(a,c)
r=Auditor(model=net,X_train=a,X_test=b,y_train=c,y_test=d,task='regression',baselines={'linear':base.predict(b)},design='iid',test_untouched=True).run()
Path('outputs').mkdir(exist_ok=True);r.report('outputs/regression_audit.html');r.report('outputs/regression_audit.json',format='json'); print('Simulation MAE:',r.data['metrics']['mae'])
