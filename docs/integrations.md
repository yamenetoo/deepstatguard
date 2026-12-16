# Production integration recipes

These are opt-in client-side helpers, not managed cloud services. No cloud account was used in validation. Never include credentials or patient-level identifiers in the journal, exported metric labels or examples. Apply IAM, retention policies, encryption, quotas, backup and access control externally. Use a single durable journal per protocol; local container disks may disappear on restart. Do not expose a monitoring endpoint publicly by default.

## Google BigQuery / Vertex AI
```bash
python -m pip install '.[cloud]'
```
Configure Application Default Credentials and a least-privilege read-only service account outside the package. Query only approved data. BigQuery charges may apply; the helper sets maximum_bytes_billed and a returned-row cap, not an absolute cost cap across other services. It executes trusted caller SQL, does not enforce read-only SQL by parsing it, and does not guarantee consistent snapshots. Ensure a deterministic order, deduplication and one-time evaluation upstream.
```python
from google.cloud import bigquery
from deepstatguard import bigquery_frame, vertex_predictions
client = bigquery.Client(project='YOUR_PROJECT')
frame = bigquery_frame(client, 'SELECT score FROM `YOUR_PROJECT.DATASET.TABLE` LIMIT 1000', maximum_bytes_billed=10_000_000, max_rows=1000)
# Actual Vertex SDK prediction response or REST JSON:
# scores = vertex_predictions(response, extract=lambda record: record['score'])
```
BigQuery and Vertex helpers tested with simulated client/response objects only. Model-specific Vertex prediction schemas require a caller-supplied extractor. No automated provisioning, serving, authentication, deployment or streaming pipeline is provided.

## Prometheus and Grafana
```python
from deepstatguard import write_prometheus
# batch = monitor.update(...)
write_prometheus(batch, '/your/node_exporter/textfile_directory/deepstatguard.prom')
```
The file is atomically replaced and contains latest-batch gauges (not cumulative counters). Configure node_exporter with its textfile collector and scrape it using Prometheus. Configure Grafana's Prometheus data source. Example queries:
- `dsg_performance{metric="accuracy"}`
- `dsg_operations{metric="latency_p95_ms"}`
- `dsg_feature_drift`
- `dsg_risk_upper`
- `dsg_alert_count`
Missing values are omitted, not encoded as zero. Don't use batch IDs or user identifiers as metric labels. Export only non-sensitive aggregate feature and endpoint names. A stale snapshot needs external freshness monitoring. No live Prometheus/Grafana instance was run; format parser test is included. See https://prometheus.io/docs/instrumenting/exposition_formats/ and https://docs.cloud.google.com/bigquery/docs/python-libraries.
