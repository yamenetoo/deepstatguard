import math
import numpy as np
import pytest
from deepstatguard import (ChangeMonitor,e_bh,cluster_mean_interval,mmd_permutation_test,
                           empirical_ntk,empirical_fisher,hessian_spectrum,torch_scalar_jacobian,jax_scalar_jacobian)

@pytest.mark.parametrize('direction,values,lam',[('up',[0,1,1,0],.2/.3),('down',[0,0,1,0],-.2/.7)])
def test_change_matches_explicit_mixture(tmp_path,direction,values,lam):
    with ChangeMonitor(.3,database=tmp_path/'c.db',stream_id='x',direction=direction,fractions=[.2]) as m:
        for n in range(1,len(values)+1):
            r=m.update(str(n),[values[n-1]],assumptions_confirmed=True)
            expected=1/(n+1)+sum(np.prod([1+lam*(v-.3) for v in values[s-1:n]])/(s*(s+1)) for s in range(1,n+1))
            assert math.exp(r['log_e'])==pytest.approx(expected)

def test_change_resume(tmp_path):
    cfg=dict(limit=.1,database=tmp_path/'a.db',stream_id='test')
    with ChangeMonitor(**cfg) as m:
        m.update('a',[0]*100,assumptions_confirmed=True)
    with ChangeMonitor(**cfg) as m:
        r=m.update('b',[1]*100,assumptions_confirmed=True)
        assert r['ever_alarm'] and r['first_alarm']>100
        assert len(m.history())==2
        with pytest.raises(ValueError): m.update('b',[1],assumptions_confirmed=True)
    with ChangeMonitor(.1,database=tmp_path/'b.db',stream_id='test') as m:
        full=m.update('a',[0]*100+[1]*100,assumptions_confirmed=True)
        assert full['log_e']==pytest.approx(r['log_e']) and full['first_alarm']==r['first_alarm']
    with pytest.raises(ValueError): ChangeMonitor(**{**cfg,'alpha':.1})

@pytest.mark.parametrize('x,confirm',[([1],False),([1],'True'),([float('nan')],True),([2],True),([],True)])
def test_change_invalid(tmp_path,x,confirm):
    with ChangeMonitor(.2,database=tmp_path/'c.db',stream_id='x') as m:
        with pytest.raises(ValueError): m.update('a',x,assumptions_confirmed=confirm)
        assert m.history()==[]

def test_ebh():
    assert e_bh([1,100,45,0],.05).tolist()==[False,True,True,False]
    assert not e_bh([1,1]).any()
    with pytest.raises(ValueError): e_bh([-1,1])

def test_clusters():
    x=cluster_mean_interval([[0]*100,[1]],independent_clusters=True)
    assert x['mean']==.5 and x['n_clusters']==2
    with pytest.raises(ValueError): cluster_mean_interval([[0]])

def test_mmd():
    a=np.zeros((20,2)); b=np.ones((20,2))
    r=mmd_permutation_test(a,b,permutations=99,exchangeable=True)
    assert r['p_value']==.01 and r['mmd_squared']>0
    assert mmd_permutation_test(a,a,permutations=19,exchangeable=True)['p_value']==1
    with pytest.raises(ValueError): mmd_permutation_test(a,b)

def test_geometry():
    j=np.array([[1.,2.],[3.,4.]])
    assert np.allclose(empirical_ntk(j),j@j.T)
    assert empirical_fisher(j)['trace']==pytest.approx(np.sum(j*j)/2)
    r=hessian_spectrum([[2,0],[0,-1]])
    assert r['negative_fraction']==.5 and r['trace']==1
    with pytest.raises(ValueError): hessian_spectrum([[1,2],[0,1]])

def test_torch_jacobian():
    torch=pytest.importorskip('torch')
    m=torch.nn.Linear(2,1).eval(); x=torch.tensor([[1.,2.],[3.,4.]])
    j=torch_scalar_jacobian(m,x)
    assert np.allclose(j,[[1,2,1],[3,4,1]])
    assert all(p.grad is None for p in m.parameters())
    with pytest.raises(ValueError): torch_scalar_jacobian(m.train(),x)

def test_jax_jacobian():
    pytest.importorskip('jax'); import jax.numpy as jnp
    j=jax_scalar_jacobian(lambda p,x:jnp.dot(p,x),jnp.ones(2),jnp.array([[1.,2.],[3.,4.]]))
    assert np.allclose(j,[[1,2],[3,4]])
