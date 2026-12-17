import json, sys, types
import numpy as np
import pytest
from deepstatguard import AnytimeMonitor, mixture_cs, multivariate_shift, slo_summary, vertex_predictions, prometheus_text, write_prometheus, bigquery_frame


def test_cs_formula():
    lo,hi=mixture_cs(1000,200,.05,10)
    assert 0<lo<.2<hi<1
    assert mixture_cs(1,0)==(0,1)
    with pytest.raises(ValueError): mixture_cs(10,11)


def test_persistent_equivalence(tmp_path):
    x=np.random.default_rng(42).binomial(1,.15,3000)
    kw=dict(limits={'error':.1},stream_id='v1')
    with AnytimeMonitor(**kw,database=tmp_path/'a.db') as a:
        a.update('first',{'error':x[:1000]},assumptions_confirmed=True)
    with AnytimeMonitor(**kw,database=tmp_path/'a.db') as a:
        r=a.update('second',{'error':x[1000:]},assumptions_confirmed=True)['endpoints']['error']
        assert len(a.history())==2
        with pytest.raises(ValueError): a.update('second',{'error':x},assumptions_confirmed=True)
        assert len(a.history())==2
    with AnytimeMonitor(**kw,database=':memory:') as a:
        s=a.update('all',{'error':x},assumptions_confirmed=True)['endpoints']['error']
        for k in ('mean','lower','upper','log_e_up','log_e_down','max_log_e_up','max_log_e_down'): assert r[k]==pytest.approx(s[k])
    with pytest.raises(ValueError): AnytimeMonitor({'error':.2},stream_id='v1',database=tmp_path/'a.db')


def test_anytime_direction_and_within_batch_peak():
    with AnytimeMonitor({'risk':.1},stream_id='s',database=':memory:') as m:
        r=m.update('a',{'risk':np.r_[np.ones(100),np.zeros(3000)]},assumptions_confirmed=True)['endpoints']['risk']
        assert r['ever_rejected_all_means_le_limit']
        assert r['max_log_e_up']>r['log_e_up']
        assert r['ever_rejected_all_means_ge_limit'] # historical opposing evidence is possible
        assert r['average_status']=='within_limit'


@pytest.mark.parametrize('bad',[False,'False',1,None])
def test_opt_in(bad):
    with AnytimeMonitor({'x':.2},stream_id='s',database=':memory:') as m:
        with pytest.raises(ValueError): m.update('a',{'x':[0]},assumptions_confirmed=bad)
        assert not m.history()


@pytest.mark.parametrize('bad',[[1.1],[float('nan')],[],[[0]],[-1]])
def test_bad_events(bad):
    with AnytimeMonitor({'x':.2},stream_id='s',database=':memory:') as m:
        with pytest.raises(ValueError): m.update('a',{'x':bad},assumptions_confirmed=True)
        assert not m.history()


def test_family_allocation():
    with AnytimeMonitor({'x':.2,'y':.3},stream_id='s',database=':memory:') as m:
        with pytest.raises(ValueError): m.update('a',{'x':[0]},assumptions_confirmed=True)
        r=m.update('a',{'x':[.2,.3],'y':[.5,.4]},assumptions_confirmed=True)
        assert 2*r['cs_alpha_per_endpoint']+4*r['e_alpha_per_direction']==pytest.approx(.05)


def test_multivariate_shift():
    rng=np.random.default_rng(3); a=rng.normal(size=(200,3)); r=multivariate_shift(a,a)
    assert r['mmd_squared_biased']<1e-12 and r['sliced_wasserstein']<1e-12
    b=multivariate_shift(a,a+2); assert b['sliced_wasserstein']>0.5 and b['mmd_squared_biased']>.1
    assert b==multivariate_shift(a,a+2)
    with pytest.raises(ValueError): multivariate_shift(a,a[:,:2])


def test_joint_shift():
    rng=np.random.default_rng(2); x=rng.normal(size=300); a=np.column_stack([x,x]); b=np.column_stack([x,-x]); r=multivariate_shift(a,b)
    assert r['correlation_frobenius']>2 and r['mmd_squared_biased']>.01


def test_slo():
    r=slo_summary([10,20,30,40],limit_ms=25,service_errors=[0,0,0,1]); assert r['exceedance_rate']==.5 and r['service_error_rate']==.25
    with pytest.raises(ValueError): slo_summary([1,-1],limit_ms=10)


def test_vertex():
    assert vertex_predictions({'predictions':[{'score':.3}]},extract=lambda x:x['score'])==[.3]
    assert vertex_predictions(types.SimpleNamespace(predictions=[1,2]))==[1,2]
    with pytest.raises(ValueError): vertex_predictions({})


def test_prometheus(tmp_path):
    batch=dict(model_id='a"b\n',n=3,look=1,alerts=[],performance={'accuracy':.9},operations={},drift={'x':{'distance':.1}},risks=[{'endpoint':'e','risk':.1,'lower':None,'upper':None}])
    text=prometheus_text(batch); assert 'model="a\\"b\\n"' in text and 'dsg_risk_lower' not in text
    assert write_prometheus(batch,tmp_path/'a.prom').read_text()==text
    try: from prometheus_client.parser import text_string_to_metric_families
    except ImportError: return
    assert list(text_string_to_metric_families(text))


def test_bigquery_mock(monkeypatch):
    class Config:
        def __init__(self,**kw): self.kw=kw
    class Client:
        def query(self,sql,job_config):
            assert job_config.kw==dict(maximum_bytes_billed=100,use_legacy_sql=False)
            return types.SimpleNamespace(result=lambda **kw:[{'x':1},{'x':2}])
    cloud=types.ModuleType('google.cloud'); cloud.bigquery=types.SimpleNamespace(QueryJobConfig=Config)
    monkeypatch.setitem(sys.modules,'google.cloud',cloud); monkeypatch.setitem(sys.modules,'google.cloud.bigquery',cloud.bigquery)
    assert bigquery_frame(Client(),'SELECT x',maximum_bytes_billed=100).x.tolist()==[1,2]
    with pytest.raises(ValueError): bigquery_frame(Client(),'SELECT x',maximum_bytes_billed=100,max_rows=1)


def test_subgroup_risk():
    from deepstatguard import subgroup_risk
    r=subgroup_risk([0,1,1,0],[0,0,1,0],['a','a','b','b'],{'a':.2,'b':.2,'c':.2},design='iid',test_untouched=True)
    assert r['observed_error_gap']==.5 and r['endpoints'][2]['status']=='not_assessed' and r['family_size']==3
    with pytest.raises(ValueError): subgroup_risk([0],[0],['b'],{'a':.2})
