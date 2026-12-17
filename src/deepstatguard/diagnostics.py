"""Descriptive diagnostics, deliberately separate from hypothesis tests."""
import numpy as np


def seed_stability(y, runs, task):
    if len(runs)<2: raise ValueError('Provide at least two independent training runs')
    y=np.asarray(y); a=np.asarray(runs)
    if a.ndim!=2 or a.shape[1]!=len(y): raise ValueError('Seed predictions must have shape (runs, test observations)')
    if task=='classification':
        import pandas as pd
        if pd.isna(a).any(): raise ValueError('Seed predictions contain missing labels')
        vals=(a==y).mean(axis=1); name='accuracy'
    else:
        a=a.astype(float)
        if not np.isfinite(a).all(): raise ValueError('Nonfinite seed predictions')
        vals=np.abs(a-y).mean(axis=1);name='mae'
    return dict(metric=name,n_runs=len(vals),values=vals.tolist(),mean=float(vals.mean()),sd=float(vals.std(ddof=1)),minimum=float(vals.min()),maximum=float(vals.max()),note='Descriptive across supplied runs on the same test set; not an independent test-set confidence interval.')


def training_history(train_loss,validation_loss):
    a=np.asarray(train_loss,dtype=float); b=np.asarray(validation_loss,dtype=float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)==0 or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Aligned finite loss vectors required')
    best=int(np.argmin(b));return dict(epochs=len(a),best_validation_epoch=best+1,best_validation_loss=float(b[best]),last_validation_loss=float(b[-1]),validation_loss_increase=float(b[-1]-b[best]),last_train_loss=float(a[-1]),note='Descriptive retrospective minimum, not a statistically calibrated stopping rule. Do not select epochs using test data.')
