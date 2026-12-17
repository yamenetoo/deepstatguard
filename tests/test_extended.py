import json
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from deepstatguard import (Auditor,risk_envelope,selective_risk,classification_metrics,regression_metrics,probability_metrics,matrix_geometry,embedding_geometry,linear_cka,numeric_drift,SplitConformalRegressor,SplitConformalClassifier,binomial_bounds,risk_certification_power,paired_bounded_loss_interval,ResearchAdvisor,KerasAdapter,test_size_for_risk as size_for_risk)

@pytest.mark.parametrize('bad',["False",1,None,[],"true"])
def test_boolean_gate(bad):
    with pytest.raises(ValueError):Auditor(y_test=[0,1],y_pred=[0,1],test_untouched=bad)

def test_numeric_overlap():
    x=np.arange(8).reshape(4,2);r=Auditor(y_test=[0,1,1,0],y_pred=[0,1,1,0],X_train=x,X_test=x.astype(float),design='iid',test_untouched=True).run().data
    assert r['data']['exact_feature_overlap_rows']==4 and not r['inference_enabled']

def test_no_rounding_large_ints():
    x=np.array([[2**53+1],[2**53+3]],dtype=np.int64);y=np.array([[float(2**53)],[float(2**53+2)]]);r=Auditor(y_test=[0,1],y_pred=[0,1],X_train=x,X_test=y).run().data;assert r['data']['exact_feature_overlap_rows']==0

def test_predictions_agree():
    with pytest.raises(ValueError):Auditor(y_test=[0,1],y_pred=[0,1],probabilities=[[.1,.9],[.9,.1]],classes=[0,1]).run()

def test_envelope():
    r=risk_envelope({'good':(np.zeros(200),.05),'bad':(np.ones(200),.2),'empty':([], .2)},design='iid',test_untouched=True)
    assert [x['status'] for x in r['endpoints']]==['within_limit','above_limit','not_assessed']
    assert r['per_tail_alpha']==pytest.approx(.05/6)

def test_envelope_gate():
    r=risk_envelope({'error':([0,0],.1)});assert r['endpoints'][0]['upper'] is None

def test_envelope_integration():
    y=np.tile([0,1],100);p=np.eye(2)[y];r=Auditor(y_test=y,y_pred=y,probabilities=p,classes=[0,1],risk_limits={'error':.1},confidence_thresholds=[0,.9],design='iid',test_untouched=True).run()
    assert r.data['risk_envelope']['family_size']==3;assert all(a['status']=='within_limit' for a in r.data['risk_envelope']['endpoints']);assert 'Simultaneous risk envelope' in r.report()

def test_selective_empty():
    r=selective_risk([0,1],[0,1],[.5,.5],[.5,.9],design='iid',test_untouched=True);assert r['endpoints'][1]['status']=='not_assessed' and r['endpoints'][1]['coverage']==0

def test_metrics():
    x=classification_metrics([0,0,1,1],[0,1,1,1]);assert x['per_class'][0]['specificity']==1;assert x['error_rate']==.25
    y=regression_metrics([0,1,2],[0,1,3]);assert y['mse']==pytest.approx(1/3) and y['mape_n']==2
    p=probability_metrics([0,1],[[1,0],[0,1]],[0,1]);assert p['macro_ovr_auc']==1 and p['mean_predictive_entropy']==0

def test_geometry():
    x=np.eye(4);assert matrix_geometry(x)['stable_rank']==4;assert matrix_geometry(np.zeros((2,2)))['condition_number'] is None;assert linear_cka(x,x)==pytest.approx(1);assert embedding_geometry(x)['participation_ratio']==pytest.approx(3)

def test_drift():
    x=np.arange(100);assert numeric_drift(x,x)[0]['wasserstein']==0;assert numeric_drift(x,x+10)[0]['wasserstein']==10

def test_conformal_regression():
    m=SplitConformalRegressor().fit(np.arange(19),np.arange(19)+2,alpha=.1);assert np.allclose(m.predict([3]),[[1,5]])
    m=SplitConformalRegressor().fit([0,1],[0,1],alpha=.01);assert np.isinf(m.predict([0])).all()

def test_conformal_classifier():
    m=SplitConformalClassifier().fit(np.tile([0,1],10),np.tile([[.9,.1],[.1,.9]],(10,1)),[0,1]);assert m.predict([[.9,.1]]).tolist()==[[True,False]]

def test_planning():
    n=size_for_risk(.05,family_size=4);assert binomial_bounds(0,n,.05/8)[1]<=.05 and binomial_bounds(0,n-1,.05/8)[1]>.05
    assert risk_certification_power(100,.01,.1)>risk_certification_power(100,.08,.1)
    assert paired_bounded_loss_interval(np.zeros(100),np.ones(100))['lower']>0

def test_advisor():
    x,y=load_iris(return_X_y=True);d=pd.DataFrame(x);d['target']=y;a=ResearchAdvisor(d,'target',task='classification',design='iid');assert a.analyze()['n']==150
    r=a.compare_models(folds=3,models={'linear':LogisticRegression(max_iter=1000),'dummy':DummyClassifier()});assert r['models'][0]['model']=='linear';assert len(a.learning_curve(LogisticRegression(max_iter=1000),folds=3)['train_sizes'])==3

def test_keras_adapter_protocol():
    class Mock:
        def predict(self,x,**kw):return np.zeros((len(x),1))
    m=KerasAdapter(Mock(),classes=[0,1],output='logits');assert np.allclose(m.predict_proba(np.ones((4,2))),.5)

def test_keras_real():
    tf=pytest.importorskip('tensorflow');m=tf.keras.Sequential([tf.keras.Input(shape=(2,)),tf.keras.layers.Dense(1)]);a=KerasAdapter(m,classes=[0,1],output='logits');assert a.predict_proba(np.zeros((4,2))).shape==(4,2)

def test_environment(tmp_path):
    from deepstatguard import environment,file_sha256
    import hashlib
    p=tmp_path/'a';p.write_bytes(b'abc');assert file_sha256(p)==hashlib.sha256(b'abc').hexdigest();assert 'python' in environment()
