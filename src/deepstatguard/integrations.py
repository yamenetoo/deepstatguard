"""Explicit, opt-in integration helpers. No credentials or automatic network requests."""
import math, os, tempfile, re
from pathlib import Path
from collections.abc import Mapping
import pandas as pd


def bigquery_frame(client, sql, *, maximum_bytes_billed, max_rows=100000):
    """Execute a caller-supplied read-only query via BigQuery client with billing cap.
    Requires google-cloud-bigquery, caller-managed read-only IAM and credentials.
    The SQL is trusted caller input; this helper does not sandbox or parse SQL.
    """
    if not isinstance(sql,str) or not sql.strip() or type(maximum_bytes_billed) is not int or maximum_bytes_billed<=0 or type(max_rows) is not int or max_rows<1: raise ValueError('Query and positive resource caps required')
    from google.cloud.bigquery import QueryJobConfig
    job=client.query(sql,job_config=QueryJobConfig(maximum_bytes_billed=maximum_bytes_billed,use_legacy_sql=False))
    rows=job.result(max_results=max_rows+1)
    records=[dict(row) for row in rows]
    if len(records)>max_rows: raise ValueError('Query result exceeds row cap; use a narrower query')
    return pd.DataFrame(records)


def vertex_predictions(response, *, extract=lambda x:x):
    """Extract predictions from Vertex SDK prediction response or REST dict.
    Supply an extractor for model-specific records; no network calls.
    """
    values=response.get('predictions') if isinstance(response,Mapping) else getattr(response,'predictions',None)
    if values is None or isinstance(values,(str,bytes,Mapping)): raise ValueError('Expected prediction sequence')
    return [extract(x) for x in values]


def prometheus_text(batch):
    """Prometheus text 0.0.4 snapshot; no identifiers beyond model/metric/endpoint labels."""
    def esc(s): return str(s).replace('\\','\\\\').replace('\n','\\n').replace('"','\\"')
    model=esc(batch['model_id']); out=[]
    def add(name,value,labels=''):
        if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
            out.append((name,f'{name}{{model="{model}"{labels}}} {value:.17g}'))
    add('dsg_batch_rows',batch['n']); add('dsg_monitor_look',batch['look']); add('dsg_alert_count',len(batch['alerts']))
    for group in ('performance','operations'):
        for k,v in batch[group].items(): add('dsg_'+group,v,',metric="'+esc(k)+'"')
    for k,v in batch['drift'].items(): add('dsg_feature_drift',v.get('distance'),',feature="'+esc(k)+'"')
    for v in batch['risks']:
        for field in ('risk','lower','upper'): add('dsg_risk_'+field,v.get(field),',endpoint="'+esc(v['endpoint'])+'"')
    lines=[]
    for name in sorted({k for k,_ in out}): lines.extend([f'# TYPE {name} gauge',*(v for k,v in out if k==name)])
    return '\n'.join(lines)+'\n'


def write_prometheus(batch,path):
    """Atomically replace a node-exporter textfile snapshot in a trusted directory."""
    p=Path(path)
    if p.suffix!='.prom': raise ValueError('Expected .prom path')
    fd,tmp=tempfile.mkstemp(prefix='.dsg-',dir=p.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f: f.write(prometheus_text(batch))
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return p
