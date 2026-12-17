"""A fixed MLP vs simpler models on an untouched, random Iris test split."""
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from deepstatguard import Auditor

X,y=load_iris(return_X_y=True)
# Iris is an educational example; stratification and data provenance are noted.
# Inference is descriptive here because sampling from this fixed dataset with a
# stratified split does not establish independent identically distributed units.
a,b,c,d=train_test_split(X,y,test_size=.4,random_state=42,stratify=y)
net=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,8),solver='lbfgs',max_iter=1000,random_state=42)).fit(a,c)
base=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(a,c)
dummy=DummyClassifier(strategy='most_frequent').fit(a,c)
result=Auditor(model=net,X_train=a,X_test=b,y_train=c,y_test=d,baselines={'logistic regression':base.predict(b),'majority':dummy.predict(b)},design='unknown',test_untouched=True).run()
Path('outputs').mkdir(exist_ok=True)
result.report('outputs/iris_audit.html');result.report('outputs/iris_audit.json',format='json')
print('Iris accuracy:',result.data['metrics']['accuracy'])
