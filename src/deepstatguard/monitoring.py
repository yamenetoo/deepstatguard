"""Local batch monitoring with a fixed reference and optional lifetime risk control.
Operational drift alerts are descriptive, not hypothesis tests. No network calls.
"""
from __future__ import annotations
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from .evidence import binomial_bounds
from .metrics import validate, evaluate, calibration
from .extended import classification_metrics, regression_metrics


def _json(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _frame(x):
    if not isinstance(x, pd.DataFrame):
        x = pd.DataFrame(x)
        x.columns = [f'f{i}' for i in range(x.shape[1])]
    if not len(x) or not len(x.columns) or not x.columns.is_unique or not all(isinstance(c,str) and c for c in x.columns):
        raise ValueError('Nonempty DataFrame with unique nonempty string columns required')
    return x.copy(deep=True)


def _kind(s):
    if pd.api.types.is_complex_dtype(s):
        raise ValueError('Complex features are not supported')
    return 'numeric' if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) else 'categorical'


def _values(s, kind):
    if kind == 'numeric':
        a = s.to_numpy(dtype=float, na_value=np.nan)
        return a[np.isfinite(a)], float(np.mean(~np.isfinite(a)))
    a = s.dropna().tolist()
    if not all(isinstance(v, (str, bool, np.bool_)) for v in a):
        raise ValueError('Categorical features must contain strings or booleans; encode other types explicitly')
    return [str(v) for v in a], float(s.isna().mean())


def _drift(a, b, kind):
    x, ma = _values(a, kind); y, mb = _values(b, kind)
    row = dict(kind=kind, reference_missing=ma, current_missing=mb, missing_increase=mb-ma,
               reference_valid=len(x), current_valid=len(y))
    if not len(x) or not len(y):
        row['distance'] = None
        return row
    if kind == 'numeric':
        row.update(distance=float(ks_2samp(x,y).statistic), wasserstein=float(wasserstein_distance(x,y)),
                   reference_mean=float(np.mean(x)), current_mean=float(np.mean(y)))
    else:
        from collections import Counter
        u,v=Counter(x),Counter(y); keys=sorted(u.keys()|v.keys())
        p=np.array([u[k]/len(x) for k in keys]); q=np.array([v[k]/len(y) for k in keys])
        row.update(distance=float(jensenshannon(p,q,base=2)), total_variation=float(np.abs(p-q).sum()/2),
                   unseen_rate=float(sum(v[k] for k in v.keys()-u.keys())/len(y)))
    return row


def _utc(value):
    if value is None: return datetime.now(timezone.utc).isoformat()
    d = datetime.fromisoformat(value.replace('Z','+00:00')) if isinstance(value,str) else value
    if not isinstance(d,datetime) or d.tzinfo is None or d.utcoffset() is None:
        raise ValueError('Timestamp must be timezone aware')
    return d.astimezone(timezone.utc).isoformat()


class ProductionMonitor:
    """Append-only local batch journal. Supply the same reference/config on reopen.

    risk_limits: fixed name->maximum Bernoulli event probability. Built-in names
    'error' (classification) and 'large_error' (regression, requires error_tolerance).
    Other names are supplied as binary arrays via risk_events. Lifetime inference is
    opt-in and requires independently sampled, untouched, fixed-size looks within
    each endpoint, with the family/limits and sampling rules declared in advance.
    Repeated/overlapping rows, informative missing labels or adaptive within-look
    stopping invalidate that guarantee; these cannot be detected automatically.
    """
    def __init__(self, reference, *, model_id, task='classification', database=':memory:',
                 risk_limits=None, error_tolerance=None, alpha=.05, enable_inference=False,
                 ks_threshold=.2, js_threshold=.2, missing_threshold=.05, min_valid=30,
                 metric_limits=None):
        if not isinstance(model_id,str) or not model_id.strip(): raise ValueError('model_id required')
        if task not in ('classification','regression'): raise ValueError('Invalid task')
        if type(enable_inference) is not bool: raise ValueError('enable_inference must be bool')
        if not 0<alpha<1 or not all(0<=v<=1 for v in (ks_threshold,js_threshold,missing_threshold)) or type(min_valid) is not int or min_valid<2:
            raise ValueError('Invalid monitor thresholds')
        risks=dict(risk_limits or {}); metrics=dict(metric_limits or {})
        if not all(isinstance(k,str) and k and 0<v<1 for k,v in risks.items()): raise ValueError('Invalid risk limits')
        if ('error' in risks and task!='classification') or ('large_error' in risks and task!='regression'):
            raise ValueError('Built-in risk incompatible with task')
        if 'large_error' in risks and (error_tolerance is None or not math.isfinite(error_tolerance) or error_tolerance<0): raise ValueError('Provide nonnegative error_tolerance')
        allowed={'accuracy','balanced_accuracy','macro_f1','top_label_ece','multiclass_brier','log_loss'} if task=='classification' else {'mae','rmse','r2'}
        allowed |= {'latency_p95_ms','service_error_rate'}
        if not all(k in allowed and isinstance(v,(tuple,list)) and len(v)==2 and v[0] in ('min','max') and math.isfinite(v[1]) for k,v in metrics.items()):
            raise ValueError('Metric limits are name -> (min|max, finite threshold)')
        self._reference=_frame(reference); self._schema={c:_kind(self._reference[c]) for c in self._reference}
        for c,k in self._schema.items(): _values(self._reference[c],k)
        digest=hashlib.sha256(pd.util.hash_pandas_object(self._reference,index=False).to_numpy().tobytes()).hexdigest()
        self._config=dict(model_id=model_id,task=task,reference_sha256=digest,reference_n=len(self._reference),schema=self._schema,
            alpha=float(alpha),enable_inference=enable_inference,risk_limits=risks,error_tolerance=error_tolerance,
            ks_threshold=ks_threshold,js_threshold=js_threshold,missing_threshold=missing_threshold,min_valid=min_valid,metric_limits=metrics,protocol=1)
        self._db=sqlite3.connect(str(database),timeout=30,isolation_level=None)
        try:
            self._db.execute('PRAGMA journal_mode=WAL')
            self._db.execute('BEGIN IMMEDIATE')
            self._db.execute('CREATE TABLE IF NOT EXISTS monitor_config (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)')
            self._db.execute('CREATE TABLE IF NOT EXISTS monitor_batches (look INTEGER PRIMARY KEY, batch_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)')
            old=self._db.execute('SELECT payload FROM monitor_config WHERE id=1').fetchone()
            if old and old[0]!=_json(self._config): raise ValueError('Stored monitor reference/config differs; use the original configuration or a separate journal (no automatic alpha reset)')
            if not old: self._db.execute('INSERT INTO monitor_config VALUES (1,?)',(_json(self._config),))
            self._db.commit()
        except Exception:
            self._db.rollback(); self._db.close(); raise

    def close(self): self._db.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def history(self):
        return [json.loads(r[0]) for r in self._db.execute('SELECT payload FROM monitor_batches ORDER BY look')]

    def update(self, batch_id, current, *, y_true=None, y_pred=None, probabilities=None, classes=None,
               latency_ms=None, service_errors=None, risk_events=None, iid_untouched=False, timestamp=None):
        """Commit a unique batch once. Unlabeled batches have no performance estimate.
        For delayed labels, submit a separate predefined labeled look, not a replay.
        No raw records or identifiers are persisted (batch_id is an aggregate window ID).
        """
        if not isinstance(batch_id,str) or not batch_id.strip(): raise ValueError('batch_id required')
        if type(iid_untouched) is not bool: raise ValueError('iid_untouched must be bool')
        cfg=self._config; x=_frame(current); n=len(x); task=cfg['task']; now=_utc(timestamp)
        if set(x.columns)!=set(self._schema) or any(_kind(x[c])!=k for c,k in self._schema.items()):
            raise ValueError('Schema mismatch: expected identical names and numeric/categorical kinds')
        alerts=[]; drift={}; perf={}; operations={}; events={}
        def alert(code,subject,value,threshold): alerts.append(dict(code=code,subject=subject,value=value,threshold=threshold))
        for c,k in self._schema.items():
            d=_drift(self._reference[c],x[c],k); drift[c]=d; threshold=cfg['ks_threshold' if k=='numeric' else 'js_threshold']
            if min(d['reference_valid'],d['current_valid'])<cfg['min_valid']: alert('insufficient_valid_data',c,d['current_valid'],cfg['min_valid'])
            elif d['distance']>threshold: alert('feature_drift',c,d['distance'],threshold)
            if d['missing_increase']>cfg['missing_threshold']: alert('missingness_increase',c,d['missing_increase'],cfg['missing_threshold'])
        if y_true is not None and y_pred is None: raise ValueError('y_pred required with y_true')
        if y_pred is not None:
            pred=np.asarray(y_pred)
            if pred.shape!=(n,) or pd.isna(pred).any(): raise ValueError('Invalid prediction vector')
            if task=='regression':
                pred=pred.astype(float)
                if not np.isfinite(pred).all(): raise ValueError('Predictions must be finite')
                operations['prediction_mean']=float(pred.mean())
            else: operations['prediction_distribution']={str(k):float(v) for k,v in pd.Series(pred).value_counts(normalize=True).items()}
        if probabilities is not None:
            if task!='classification' or y_pred is None or classes is None: raise ValueError('Classification probabilities require classes and y_pred')
            p=np.asarray(probabilities,float); c=np.asarray(classes)
            if c.ndim!=1 or len(c)<2 or pd.isna(c).any() or len(set(c.tolist()))!=len(c) or p.shape!=(n,len(c)) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.allclose(p.sum(1),1,atol=1e-6,rtol=0) or not np.array_equal(c[p.argmax(1)],pred): raise ValueError('Invalid probabilities/classes or predictions do not match argmax')
            operations.update(mean_confidence=float(p.max(1).mean()),mean_entropy=float(np.mean(-np.sum(p*np.log(np.clip(p,1e-15,1)),axis=1))))
        if y_true is not None:
            y,pred=validate(y_true,y_pred,task)
            if len(y)!=n: raise ValueError('Labels must align with feature rows')
            perf=evaluate(y,pred,task)
            perf.update(classification_metrics(y,pred) if task=='classification' else regression_metrics(y,pred))
            if probabilities is not None: perf.update(calibration(y,probabilities,classes))
            if 'error' in cfg['risk_limits']: events['error']=(y!=pred)
            if 'large_error' in cfg['risk_limits']: events['large_error']=(np.abs(y-pred)>cfg['error_tolerance'])
        if latency_ms is not None:
            a=np.asarray(latency_ms,float)
            if a.shape!=(n,) or not np.isfinite(a).all() or (a<0).any(): raise ValueError('Invalid latency_ms')
            operations.update(latency_mean_ms=float(a.mean()),latency_p50_ms=float(np.quantile(a,.5)),latency_p95_ms=float(np.quantile(a,.95)),latency_p99_ms=float(np.quantile(a,.99)))
        if service_errors is not None:
            a=np.asarray(service_errors)
            if a.shape!=(n,) or not np.isin(a,[0,1]).all(): raise ValueError('Invalid service_errors')
            operations['service_error_rate']=float(a.mean())
        for k,v in (risk_events or {}).items():
            if k not in cfg['risk_limits'] or k in ('error','large_error'): raise ValueError('Unknown or reserved risk endpoint')
            a=np.asarray(v)
            if a.shape!=(n,) or not np.isin(a,[0,1]).all(): raise ValueError('Risk events must be aligned binary vectors')
            events[k]=a
        for k,(direction,threshold) in cfg['metric_limits'].items():
            value=perf.get(k,operations.get(k))
            if value is not None and ((direction=='min' and value<threshold) or (direction=='max' and value>threshold)): alert('operational_limit',k,value,threshold)
        self._db.execute('BEGIN IMMEDIATE')
        try:
            if self._db.execute('SELECT 1 FROM monitor_batches WHERE batch_id=?',(batch_id,)).fetchone(): raise ValueError('Duplicate batch_id; no new look committed')
            look=self._db.execute('SELECT COALESCE(MAX(look),0)+1 FROM monitor_batches').fetchone()[0]
            eligible=cfg['enable_inference'] and iid_untouched
            budget=cfg['alpha']/(look*(look+1)); family=len(cfg['risk_limits']); risks=[]
            for k,limit in cfg['risk_limits'].items():
                a=events.get(k); count=int(a.sum()) if a is not None else None; lo=hi=None; status='not_assessed'
                if eligible and a is not None:
                    lo,hi=binomial_bounds(count,n,budget/(2*family))
                    status='within_limit' if hi<=limit else 'above_limit' if lo>limit else 'inconclusive'
                    if status=='above_limit': alert('statistical_risk_exceeded',k,count/n,limit)
                risks.append(dict(endpoint=k,n=n if a is not None else 0,events=count,risk=count/n if count is not None else None,limit=limit,lower=lo,upper=hi,status=status))
            result=dict(model_id=cfg['model_id'],batch_id=batch_id,look=look,timestamp=now,n=n,labeled=y_true is not None,
                drift=drift,performance=perf,operations=operations,alerts=alerts,risks=risks,inference_enabled=eligible and bool(family),
                alpha_allocated=budget,alpha_allocated_to_date=cfg['alpha']*look/(look+1),alpha_lifetime=cfg['alpha'])
            self._db.execute('INSERT INTO monitor_batches VALUES (?,?,?)',(look,batch_id,_json(result))); self._db.commit()
        except Exception:
            self._db.rollback(); raise
        return result

    def report(self, path):
        """Write self-contained HTML or JSON aggregate monitoring history."""
        path=Path(path); history=self.history()
        if path.suffix=='.json': path.write_text(json.dumps(dict(config=self._config,history=history),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8'); return path
        if path.suffix!='.html': raise ValueError('Use .html or .json')
        rows=[]
        for r in history:
            p=r['performance']; op=r['operations']; risk=', '.join(f"{v['endpoint']}: {v['status']}" for v in r['risks'])
            values=[r['look'],r['batch_id'],r['timestamp'],r['n'],p.get('accuracy',p.get('mae','—')),op.get('latency_p95_ms','—'),len(r['alerts']),risk or '—']
            rows.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in values)+'</tr>')
        details=''.join('<details><summary>Look '+str(r['look'])+' · '+escape(r['batch_id'])+'</summary><pre>'+escape(json.dumps(r,indent=2,ensure_ascii=False))+'</pre></details>' for r in history)
        path.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>DeepStatGuard monitor</title><style>body{font:15px/1.5 system-ui;color:#17283b;background:#f4f7fa;margin:2rem auto;max-width:1100px;padding:0 1rem}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce5eb}th{background:#dcebed}pre{overflow:auto;background:white;padding:1rem}details{padding:.75rem;background:white;margin:.5rem 0}.scroll{overflow:auto}</style><h1>DeepStatGuard · Production monitoring</h1><p>Model: '+escape(self._config['model_id'])+' · '+str(len(history))+' committed looks</p><p>Operational alerts are descriptive. Lifetime risk bounds are conditional on declared sampling assumptions; not a model certificate.</p><div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in ['Look','Batch','Timestamp UTC','Rows','Accuracy / MAE','P95 latency (ms)','Alerts','Risk decisions'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div><h2>Window details</h2>'+details+'</html>',encoding='utf-8'); return path
