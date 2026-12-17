import numpy as np
import pandas as pd
import pytest
from deepstatguard import ProductionMonitor


def data(n=100):
    return pd.DataFrame({'x': np.arange(n,dtype=float), 'group':['A']*n})


def test_drift_and_missing():
    ref=data(); cur=ref.copy(); cur['x']+=1000; cur.loc[:9,'x']=np.nan; cur['group']='B'
    with ProductionMonitor(ref,model_id='v1') as m:
        r=m.update('a',cur)
        assert r['drift']['x']['distance']==1
        assert r['drift']['group']['unseen_rate']==1
        assert {a['code'] for a in r['alerts']}=={'feature_drift','missingness_increase'}
        assert not r['labeled'] and not r['performance']


def test_journal_resume_and_duplicate(tmp_path):
    db=tmp_path/'monitor.sqlite'; ref=data()
    with ProductionMonitor(ref,model_id='v1',database=db) as m:
        m.update('a',ref)
    with ProductionMonitor(ref,model_id='v1',database=db) as m:
        with pytest.raises(ValueError,match='Duplicate'): m.update('a',ref)
        assert m.update('b',ref)['look']==2
        assert len(m.history())==2
    with pytest.raises(ValueError,match='differs'):
        ProductionMonitor(ref,model_id='v2',database=db)


def test_inference_gate_and_alpha():
    ref=data(1000); y=np.zeros(1000,dtype=int)
    with ProductionMonitor(ref,model_id='v',risk_limits={'error':.1,'service':.05},enable_inference=True) as m:
        r=m.update('a',ref,y_true=y,y_pred=y,risk_events={'service':y})
        assert all(x['status']=='not_assessed' for x in r['risks'])
        r=m.update('b',ref,y_true=y,y_pred=y,risk_events={'service':y},iid_untouched=True)
        assert all(x['status']=='within_limit' for x in r['risks'])
        assert r['alpha_allocated']==pytest.approx(.05/6)
        assert r['alpha_allocated_to_date']==pytest.approx(.05*2/3)
        r=m.update('c',ref,y_true=y,y_pred=1-y,iid_untouched=True)
        assert r['risks'][0]['status']=='above_limit'
        assert r['risks'][1]['status']=='not_assessed'
        assert any(a['code']=='statistical_risk_exceeded' for a in r['alerts'])


def test_failed_batch_does_not_spend():
    ref=data(); y=np.zeros(100,dtype=int)
    with ProductionMonitor(ref,model_id='v') as m:
        with pytest.raises(ValueError): m.update('x',ref,y_true=y,y_pred=y,classes=[0,1],probabilities=np.tile([.1,.9],(100,1)))
        with pytest.raises(ValueError): m.update('x',ref,iid_untouched='False')
        with pytest.raises(ValueError,match='Schema'): m.update('x',ref.drop(columns='group'))
        assert m.update('x',ref)['look']==1


def test_calibration_latency_and_limits(tmp_path):
    ref=data(); y=np.tile([0,1],50); p=np.tile([[.9,.1],[.1,.9]],(50,1))
    with ProductionMonitor(ref,model_id='<model>',metric_limits={'latency_p95_ms':('max',20),'accuracy':('min',.8)}) as m:
        r=m.update('<batch>',ref,y_true=y,y_pred=y,probabilities=p,classes=[0,1],latency_ms=np.full(100,30),service_errors=np.zeros(100))
        assert r['performance']['accuracy']==1
        assert r['performance']['top_label_ece']==pytest.approx(.1)
        assert r['operations']['latency_p95_ms']==30
        assert [x['subject'] for x in r['alerts']]==['latency_p95_ms']
        html=m.report(tmp_path/'a.html').read_text(); assert '&lt;batch&gt;' in html and '<batch>' not in html
        assert m.report(tmp_path/'a.json').exists()


def test_regression_and_custom_risk():
    ref=data(); y=np.arange(100.)
    with ProductionMonitor(ref,model_id='v',task='regression',risk_limits={'large_error':.1},error_tolerance=.2,enable_inference=True) as m:
        r=m.update('a',ref,y_true=y,y_pred=y+1,iid_untouched=True)
        assert r['performance']['mae']==1
        assert r['risks'][0]['status']=='above_limit'


def test_unlabeled_predictions():
    ref=data(); p=np.tile([.8,.2],(100,1))
    with ProductionMonitor(ref,model_id='v',risk_limits={'error':.1},enable_inference=True) as m:
        r=m.update('a',ref,y_pred=np.zeros(100),classes=[0,1],probabilities=p,iid_untouched=True)
        assert r['operations']['mean_confidence']==pytest.approx(.8)
        assert r['risks'][0]['status']=='not_assessed'
        assert not r['performance']


def test_invalid_config_and_reference(tmp_path):
    ref=data()
    with pytest.raises(ValueError): ProductionMonitor(ref,model_id='v',enable_inference='False')
    with pytest.raises(ValueError): ProductionMonitor(ref,model_id='v',task='regression',risk_limits={'large_error':.1})
    with pytest.raises(ValueError): ProductionMonitor(ref,model_id='v',metric_limits={'fake':('min',1)})
    db=tmp_path/'x.db'
    with ProductionMonitor(ref,model_id='v',database=db): pass
    ref.loc[0,'x']=99
    with pytest.raises(ValueError,match='differs'): ProductionMonitor(ref,model_id='v',database=db)
