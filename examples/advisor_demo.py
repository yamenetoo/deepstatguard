from pathlib import Path
import json
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from deepstatguard import ResearchAdvisor,environment
x,y=load_iris(return_X_y=True);d=pd.DataFrame(x,columns=['sepal_length','sepal_width','petal_length','petal_width']);d['target']=y
advisor=ResearchAdvisor(d,'target',task='classification',design='iid')
result=dict(data=advisor.analyze(),recommendations=advisor.recommend_models(),design=advisor.design_experiment(),development_cv=advisor.compare_models(folds=5,models={'linear':LogisticRegression(max_iter=1000),'dummy':DummyClassifier()}),learning_curve=advisor.learning_curve(LogisticRegression(max_iter=1000)),environment=environment())
Path('outputs').mkdir(exist_ok=True);Path('outputs/advisor.json').write_text(json.dumps(result,indent=2));print(result['development_cv'])
