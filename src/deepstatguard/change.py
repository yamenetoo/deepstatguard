"""Persistent weighted-start e-process for bounded-risk change surveillance."""
import json
import math
import sqlite3
import numpy as np
from scipy.special import logsumexp


class ChangeMonitor:
    """Test a stream-wide conditional mean bound, with new bets starting at each row.

    One endpoint and one direction per journal; allocate alpha externally across
    streams/directions. No reset, no estimate of the exact change point.
    """
    def __init__(self, limit, *, database, stream_id, direction='up', alpha=.05,
                 fractions=(.05, .1, .2, .4, .7, .95)):
        f = np.asarray(fractions, float)
        if (isinstance(limit, bool) or not 0 < limit < 1 or not 0 < alpha < 1
                or direction not in ('up', 'down') or not isinstance(stream_id, str)
                or not stream_id.strip() or f.ndim != 1 or not 1 <= len(f) <= 128
                or not np.isfinite(f).all() or np.any((f <= 0) | (f >= 1))):
            raise ValueError('Invalid stream configuration')
        self.limit, self.alpha, self.direction = float(limit), float(alpha), direction
        self.lam = f / limit if direction == 'up' else -f / (1-limit)
        if not np.isfinite(self.lam).all(): raise ValueError("Betting factors overflow")
        self.stream_id = stream_id
        cfg = json.dumps(dict(protocol=1, limit=self.limit, alpha=self.alpha,
                              direction=direction, stream_id=stream_id, fractions=f.tolist()), sort_keys=True)
        self.db = sqlite3.connect(str(database), timeout=30, isolation_level=None)
        try:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('CREATE TABLE IF NOT EXISTS change_config (id INTEGER PRIMARY KEY CHECK(id=1), cfg TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS change_batches (seq INTEGER PRIMARY KEY, batch_id TEXT UNIQUE NOT NULL, state TEXT NOT NULL, result TEXT NOT NULL)')
            prev = self.db.execute('SELECT cfg FROM change_config WHERE id=1').fetchone()
            if prev and prev[0] != cfg:
                raise ValueError('Journal configuration differs; do not reset error budget')
            if not prev:
                self.db.execute('INSERT INTO change_config VALUES (1,?)', (cfg,))
            self.db.commit()
        except Exception:
            self.db.rollback(); self.db.close(); raise

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
    def close(self): self.db.close()
    def history(self):
        return [json.loads(r[0]) for r in self.db.execute('SELECT result FROM change_batches ORDER BY seq')]

    def update(self, batch_id, events, *, assumptions_confirmed=False):
        if assumptions_confirmed is not True:
            raise ValueError('Explicit confirmation of sequential assumptions required')
        x = np.asarray(events, float)
        if (not isinstance(batch_id, str) or not batch_id.strip() or x.ndim != 1
                or not len(x) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1))):
            raise ValueError('Unique batch ID and nonempty bounded observations required')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            if self.db.execute('SELECT 1 FROM change_batches WHERE batch_id=?', (batch_id,)).fetchone():
                raise ValueError('Duplicate batch ID')
            prev = self.db.execute('SELECT seq,state FROM change_batches ORDER BY seq DESC LIMIT 1').fetchone()
            seq = prev[0]+1 if prev else 1
            state = json.loads(prev[1]) if prev else dict(n=0, log_r=None, peak=0., first_alarm=None)
            n = state['n']; r = np.asarray(state['log_r']) if n else np.full(len(self.lam), -np.inf)
            peak, first = state['peak'], state['first_alarm']
            for value in x:
                n += 1
                log_w = -math.log(n)-math.log(n+1)
                r = np.logaddexp(r, log_w) + np.log1p(self.lam*(value-self.limit))
                log_e = float(np.logaddexp(logsumexp(r)-math.log(len(r)), -math.log(n+1)))
                peak = max(peak, log_e)
                if first is None and log_e >= -math.log(self.alpha):
                    first = n
            state = dict(n=n, log_r=r.tolist(), peak=peak, first_alarm=first)
            result = dict(stream_id=self.stream_id, batch_id=batch_id, look=seq, n=n,
                          direction=self.direction, limit=self.limit, alpha=self.alpha,
                          log_e=log_e, max_log_e=peak, first_alarm=first, ever_alarm=first is not None)
            self.db.execute('INSERT INTO change_batches VALUES (?,?,?,?)', (seq,batch_id,json.dumps(state,allow_nan=False),json.dumps(result,allow_nan=False)))
            self.db.commit(); return result
        except Exception:
            self.db.rollback(); raise
