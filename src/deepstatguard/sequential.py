"""Anytime-valid bounded-risk monitoring; conditional-mean assumptions are explicit."""
from __future__ import annotations
import json, math, sqlite3
import numpy as np
from scipy.special import logsumexp


def mixture_cs(n, total, alpha=.05, rho=10.):
    """Two-sided normal-mixture Hoeffding CS for average conditional mean in [0,1]."""
    if type(n) is not int or n<1 or not 0<=total<=n or not 0<alpha<1 or not math.isfinite(rho) or rho<=0:
        raise ValueError('Invalid n, total, alpha or rho')
    v=n/4
    radius=math.sqrt((v+rho)*(math.log1p(v/rho)-2*math.log(alpha)))/n
    return max(0.,total/n-radius),min(1.,total/n+radius)


class AnytimeMonitor:
    """Persistent joint CS and two directional e-processes for fixed bounded endpoints.

    Each input row is one new observation in a predeclared stream. For each endpoint,
    X is in [0,1]. CS targets the running average of conditional means; upward e-process
    tests the null that every conditional mean <= limit, downward tests >= limit.
    Rejection is historical evidence, NOT proof about current or future risk.
    Half of alpha is allocated to CSs, half to directional e-processes. No resets.
    """
    def __init__(self, limits, *, database, stream_id, alpha=.05, rho=10., fractions=(.02,.05,.1,.2,.4,.7,.95)):
        if not isinstance(stream_id,str) or not stream_id.strip() or not limits or not all(isinstance(k,str) and k and not isinstance(v,bool) and 0<v<1 for k,v in limits.items()) or not 0<alpha<1 or not math.isfinite(rho) or rho<=0:
            raise ValueError('Invalid stream configuration')
        f=np.asarray(fractions,float)
        if f.ndim!=1 or not len(f) or not np.isfinite(f).all() or np.any((f<=0)|(f>=1)): raise ValueError('Fractions must be in (0,1)')
        self.f=f; self.limits={k:float(v) for k,v in sorted(limits.items())}; self.alpha=float(alpha); self.rho=float(rho)
        self.stream_id=stream_id; self.cs_alpha=alpha/(2*len(limits)); self.e_alpha=alpha/(4*len(limits))
        cfg=json.dumps(dict(protocol=1,stream_id=stream_id,limits=self.limits,alpha=alpha,rho=rho,fractions=f.tolist()),sort_keys=True,allow_nan=False)
        self.db=sqlite3.connect(str(database),timeout=30,isolation_level=None)
        try:
            self.db.execute('PRAGMA journal_mode=WAL'); self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('CREATE TABLE IF NOT EXISTS anytime_config (id INTEGER PRIMARY KEY CHECK(id=1), cfg TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS anytime_batches (seq INTEGER PRIMARY KEY, batch_id TEXT UNIQUE NOT NULL, state TEXT NOT NULL, result TEXT NOT NULL)')
            prev=self.db.execute('SELECT cfg FROM anytime_config WHERE id=1').fetchone()
            if prev and prev[0]!=cfg: raise ValueError('Journal configuration differs; do not reset error budget')
            if not prev: self.db.execute('INSERT INTO anytime_config VALUES (1,?)',(cfg,))
            self.db.commit()
        except Exception:
            self.db.rollback(); self.db.close(); raise
    def close(self): self.db.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
    def history(self): return [json.loads(r[0]) for r in self.db.execute('SELECT result FROM anytime_batches ORDER BY seq')]
    def update(self,batch_id,events,*,assumptions_confirmed=False):
        if type(assumptions_confirmed) is not bool or not assumptions_confirmed: raise ValueError('Explicit confirmation of sequential sampling assumptions required')
        if not isinstance(batch_id,str) or not batch_id.strip() or set(events)!=set(self.limits): raise ValueError('Unique batch ID and all predeclared endpoints required')
        arrays={k:np.asarray(v,float) for k,v in events.items()}
        if any(a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any((a<0)|(a>1)) for a in arrays.values()) or len({len(a) for a in arrays.values()})!=1: raise ValueError('Aligned, nonempty bounded vectors required')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            if self.db.execute('SELECT 1 FROM anytime_batches WHERE batch_id=?',(batch_id,)).fetchone(): raise ValueError('Duplicate batch ID')
            last=self.db.execute('SELECT seq,state FROM anytime_batches ORDER BY seq DESC LIMIT 1').fetchone()
            seq=last[0]+1 if last else 1
            state=json.loads(last[1]) if last else {k:dict(n=0,total=0.,up=[0.]*len(self.f),down=[0.]*len(self.f),max_up=0.,max_down=0.) for k in self.limits}
            rows={}; threshold=-math.log(self.e_alpha)
            for k,tau in self.limits.items():
                x=arrays[k]; s=state[k]
                # Strictly positive betting factors for bounded observations.
                for name,lam in [('up',self.f/tau),('down',-self.f/(1-tau))]:
                    # Chunk to limit temporary matrix memory; preserve every within-batch crossing.
                    running=np.asarray(s[name]); peak=s['max_'+name]
                    for i in range(0,len(x),4096):
                        increments=np.log1p((x[i:i+4096,None]-tau)*lam)
                        path=running+np.cumsum(increments,axis=0)
                        peak=max(peak,float(np.max(logsumexp(path,axis=1)-math.log(len(self.f)))))
                        running=path[-1]
                    s[name]=running.tolist(); s['max_'+name]=peak
                s['n']+=len(x); s['total']+=float(x.sum()); lo,hi=mixture_cs(s['n'],s['total'],self.cs_alpha,self.rho)
                rows[k]=dict(n=s['n'],mean=s['total']/s['n'],limit=tau,lower=lo,upper=hi,average_status='above_limit' if lo>tau else 'within_limit' if hi<=tau else 'inconclusive',log_e_up=float(logsumexp(s['up'])-math.log(len(self.f))),log_e_down=float(logsumexp(s['down'])-math.log(len(self.f))),max_log_e_up=s['max_up'],max_log_e_down=s['max_down'],ever_rejected_all_means_le_limit=s['max_up']>=threshold,ever_rejected_all_means_ge_limit=s['max_down']>=threshold)
            result=dict(stream_id=self.stream_id,batch_id=batch_id,look=seq,alpha=self.alpha,cs_alpha_per_endpoint=self.cs_alpha,e_alpha_per_direction=self.e_alpha,endpoints=rows)
            self.db.execute('INSERT INTO anytime_batches VALUES (?,?,?,?)',(seq,batch_id,json.dumps(state,allow_nan=False),json.dumps(result,allow_nan=False))); self.db.commit(); return result
        except Exception:
            self.db.rollback(); raise
