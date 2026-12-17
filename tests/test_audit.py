import json
import numpy as np
import pytest
from deepstatguard import Auditor,holm,wilson,accuracy_precision_n,TorchAdapter
from deepstatguard.statistics import paired_comparison,bootstrap_mean
from deepstatguard.metrics import calibration
from deepstatguard.diagnostics import training_history

@pytest.fixture
def dataset():
    y=np.array([0,1,1,0,1,0,0,1]); p=np.array([0,1,0,0,1,1,0,1]);return y,p

def test_holm():
    assert np.allclose(holm([.04,.01,.03]),[.06,.03,.06])
    assert len(holm([]))==0
    with pytest.raises(ValueError):holm([np.nan])

def test_wilson():
    assert wilson(0,10)[0]==pytest.approx(0)
    assert wilson(10,10)[1]==pytest.approx(1)
    assert accuracy_precision_n()==385
    with pytest.raises(ValueError):wilson(2,1)

def test_bootstrap():
    assert bootstrap_mean([1,1,1],n_resamples=100)==[1,1]
    assert bootstrap_mean([1,2,3],n_resamples=100)==bootstrap_mean([1,2,3],n_resamples=100)

def test_defaults(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p).run().data
    assert not r['inference_enabled']; assert 'accuracy_ci' not in r['metrics']; assert r['metrics']['accuracy']==.75

def test_iid(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p,design='iid',test_untouched=True,baselines={'bad':1-y,'same':p},n_resamples=100).run().data
    assert r['inference_enabled'];assert len(r['comparisons'])==2;assert r['comparisons'][1]['p_value']==1;assert r['comparisons'][0]['p_holm']>=r['comparisons'][0]['p_value'];assert 'accuracy_ci' in r['metrics']

def test_id_overlap(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p,y_train=y,train_ids=np.arange(8),test_ids=np.arange(8),design='iid',test_untouched=True).run().data
    assert not r['inference_enabled']

def test_exact_overlap(dataset):
    y,p=dataset;x=np.arange(16).reshape(8,2);r=Auditor(y_test=y,y_pred=p,X_train=x,X_test=x,design='iid',test_untouched=True).run().data
    assert r['data']['exact_feature_overlap_rows']==8 and not r['inference_enabled']

def test_groups(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p,y_train=y,train_groups=np.arange(8),test_groups=np.repeat([10,11,12,13],2),design='iid',test_untouched=True).run().data
    assert not r['inference_enabled']

def test_time(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p,y_train=y,train_times=['2020-01-01']*8,test_times=['2021-01-01']*8,design='iid',test_untouched=True).run().data
    assert not r['inference_enabled']

def test_regression():
    y=np.arange(10,dtype=float);r=Auditor(y_test=y,y_pred=y+.1,task='regression',design='iid',test_untouched=True,baselines={'other':y+1},n_resamples=100).run().data
    assert r['metrics']['mae']==pytest.approx(.1);assert r['comparisons'][0]['p_value']==pytest.approx(2/1024);assert 'rmse_ci' in r['metrics']

def test_calibration(dataset):
    y,p=dataset;prob=np.eye(2)[y];c=calibration(y,prob,[0,1]);assert c['top_label_ece']==0 and c['multiclass_brier']==0
    with pytest.raises(ValueError):calibration(y,prob*2,[0,1])

def test_reports(dataset,tmp_path):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p,baselines={'<script>alert(1)</script>':p},probabilities=np.eye(2)[p],classes=[0,1]).run();out=r.report(tmp_path/'a.html');assert '<script>' not in out;assert 'Reliability diagram' in out;assert json.loads(r.report(format='json'))['task']=='classification';assert '# DeepStatGuard' in r.report(format='markdown')

def test_invalid(dataset):
    y,p=dataset
    with pytest.raises(ValueError):Auditor(y_test=y,y_pred=p[:-1])
    with pytest.raises(ValueError):Auditor(y_test=y,y_pred=p,design='invalid')
    with pytest.raises(ValueError):Auditor(y_test=y,y_pred=p,X_test=np.ones((4,2))).run()

def test_history_seed(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p,seed_predictions=[y,p],history=([1,.5,.1],[1,.3,.4])).run().data
    assert r['training_history']['best_validation_epoch']==2;assert r['seed_stability']['n_runs']==2

def test_torch():
    torch=pytest.importorskip('torch');m=torch.nn.Linear(2,1);m.train();a=TorchAdapter(m,classes=['no','yes']);x=np.zeros((4,2));p=a.predict_proba(x);assert p.shape==(4,2);assert np.allclose(p.sum(1),1);assert m.training

def test_cli(tmp_path):
    from deepstatguard.cli import main
    f=tmp_path/'data.csv';f.write_text('y_true,y_pred,baseline\n0,0,1\n1,0,1\n');o=tmp_path/'audit.json';assert main([str(f),'--baseline','baseline','--output',str(o),'--format','json'])==0;assert json.loads(o.read_text())['metrics']['accuracy']==.5

def test_recommendations(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p).run().data
    assert any(x['priority']=='high' for x in r['recommendations'])
    assert any(x['topic']=='Baselines' for x in r['recommendations'])

def test_class_labels():
    y=np.array(['a','b','c','c']);p=np.array(['a','a','c','b']);r=Auditor(y_test=y,y_pred=p).run().data
    assert r['metrics']['accuracy']==.5
    assert len(r['metrics']['confusion_matrix'])==3

def test_duplicate_test_blocks(dataset):
    y,p=dataset;r=Auditor(y_test=y,y_pred=p,X_test=np.ones((8,2)),design='iid',test_untouched=True).run().data
    assert not r['inference_enabled']
    assert r['data']['test_duplicates']==7

def test_single_class():
    y=np.zeros(4,dtype=int);r=Auditor(y_test=y,y_pred=y,probabilities=np.column_stack([np.ones(4),np.zeros(4)]),classes=[0,1]).run().data
    assert 'roc_auc' not in r['metrics']['calibration']
    assert r['metrics']['accuracy']==1
