"""Self-contained, escaped HTML and machine-readable reports."""
import json
from html import escape


def render(d,format='html'):
    payload=json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)
    if format=='json': return payload+'\n'
    sections=[]
    def fmt(x):
        if isinstance(x,float): return f'{x:.5g}'
        if x is None: return 'Not available'
        if isinstance(x,(list,dict)): return json.dumps(x,ensure_ascii=False,allow_nan=False)
        return str(x)
    def table(rows):
        if not rows:return '<p>No entries.</p>'
        keys=list(dict.fromkeys(k for row in rows for k in row));return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(k.replace('_',' '))+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(fmt(row.get(k)))+'</td>' for k in keys)+'</tr>' for row in rows)+'</tbody></table></div>'
    status='Enabled — conditional on declared assumptions' if d['inference_enabled'] else 'Disabled — descriptive results only'
    if format in {'md','markdown'}:
        lines=['# DeepStatGuard audit','',f'**Inference:** {status}','', '## Findings','']+[f"- **{f['code']} ({f['status']})**: {f['message']}" for f in d['findings']]+['','## Full audit data','','```json',payload.replace('```','\\u0060\\u0060\\u0060'),'```'];return '\n'.join(lines)+'\n'
    if format!='html': raise ValueError('format must be html, json or markdown')
    for title,key in [('Data overview','data'),('Predictive performance','metrics'),('Paired comparisons','comparisons'),('Simultaneous risk envelope','risk_envelope'),('Diagnostics','findings'),('Training-run stability','seed_stability'),('Training history','training_history'),('Recommended next steps','recommendations')]:
        if key not in d:continue
        value=d[key]; rows=value if isinstance(value,list) else [dict(metric=k,value=v) for k,v in value.items() if k!='calibration']
        sections.append('<section><h2>'+title+'</h2>'+table(rows))
        if key=='metrics' and 'calibration' in value:
            c=value['calibration'];sections.append('<h3>Probability calibration</h3>'+table([dict(metric=k,value=v) for k,v in c.items() if k!='bins'])+table(c['bins']))
            bars=[]
            for b in c['bins']:
                x=45+300*b['confidence'];y=235-200*b['accuracy'];bars.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#007c83"><title>n={b["n"]}</title></circle>')
            sections.append('<svg role="img" aria-label="Reliability diagram" viewBox="0 0 385 270" width="385" style="max-width:100%"><path d="M45 35 V235 H345" stroke="#64748b" fill="none"/><path d="M45 235 L345 35" stroke="#94a3b8" stroke-dasharray="5 5"/>'+''.join(bars)+'<text x="195" y="260" text-anchor="middle">Mean confidence</text><text x="18" y="135" transform="rotate(-90 18 135)" text-anchor="middle">Observed accuracy</text><text x="36" y="239">0</text><text x="36" y="39">1</text><text x="345" y="249">1</text></svg>')
        sections.append('</section>')
    blockers=''.join('<li>'+escape(x)+'</li>' for x in d['inference_blockers']);limits=''.join('<li>'+escape(x)+'</li>' for x in d['limitations'])
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepStatGuard audit</title><style>body{font:15px/1.6 system-ui,sans-serif;background:#f4f7fa;color:#17283b;margin:0}main{max-width:1040px;margin:auto;padding:32px 18px}header{border-bottom:4px solid #007c83;padding-bottom:18px}section{background:white;border:1px solid #dce5eb;border-radius:10px;padding:18px;margin:18px 0}h1{font-size:32px;margin:0}h2{font-size:21px;margin:0 0 12px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;vertical-align:top;padding:9px;border-bottom:1px solid #dce5eb;overflow-wrap:anywhere}th{background:#e8f1f5}li{margin:5px 0}.note{border-left:4px solid #007c83;padding:10px;background:#e8f1f5}</style></head><body><main><header><h1>DeepStatGuard</h1><p>Statistical model audit · '+escape(d['task'])+' · v'+escape(d['version'])+'</p><p class="note"><strong>Inference:</strong> '+escape(status)+'</p><ul>'+blockers+'</ul></header>'+''.join(sections)+'<section><h2>Interpretation and limitations</h2><ul>'+limits+'</ul></section></main></body></html>'
