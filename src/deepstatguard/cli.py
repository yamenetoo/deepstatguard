"""Audit predictions in a CSV without loading executable model files."""
import argparse
import pandas as pd
from .audit import Auditor

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv');p.add_argument('--target',default='y_true');p.add_argument('--prediction',default='y_pred');p.add_argument('--baseline',action='append',default=[],help='Baseline column; repeat for multiple models');p.add_argument('--task',choices=['classification','regression'],default='classification');p.add_argument('--design',choices=['unknown','iid','grouped','temporal'],default='unknown');p.add_argument('--untouched-test',action='store_true');p.add_argument('--alpha',type=float,default=.05);p.add_argument('--resamples',type=int,default=1000);p.add_argument('--seed',type=int,default=42);p.add_argument('--output',default='audit.html');p.add_argument('--format',choices=['html','json','markdown'],default='html');a=p.parse_args(argv)
    df=pd.read_csv(a.csv);result=Auditor(y_test=df[a.target],y_pred=df[a.prediction],baselines={c:df[c] for c in a.baseline},task=a.task,design=a.design,test_untouched=a.untouched_test,alpha=a.alpha,n_resamples=a.resamples,random_state=a.seed).run();result.report(a.output,format=a.format);print(f'Report written to {a.output}; inference enabled: {result.data["inference_enabled"]}')
    return 0
