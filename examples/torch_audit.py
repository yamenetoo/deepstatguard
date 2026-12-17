"""Reproducible CPU/GPU demonstration: train an MLP, freeze, evaluate once."""
from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from deepstatguard import Auditor,TorchAdapter,matrix_geometry

def main():
    torch.manual_seed(42);torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
    x,y=load_breast_cancer(return_X_y=True)
    a,b,c,d=train_test_split(x,y,test_size=.3,random_state=42) # no label stratification in final split
    scale=StandardScaler().fit(a);a1=scale.transform(a);b1=scale.transform(b)
    model=torch.nn.Sequential(torch.nn.Linear(a.shape[1],32),torch.nn.ReLU(),torch.nn.Linear(32,2)).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.005);xx=torch.tensor(a1,dtype=torch.float32,device=device);yy=torch.tensor(c,dtype=torch.long,device=device)
    for _ in range(100):
        optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(model(xx),yy);loss.backward();optimizer.step()
    model.eval();adapter=TorchAdapter(model,classes=[0,1]);base=LogisticRegression(max_iter=1000).fit(a1,c)
    result=Auditor(model=adapter,X_train=a1,X_test=b1,y_train=c,y_test=d,baselines={'logistic':base.predict(b1)},design='iid',test_untouched=True,risk_limits={'error':.1},confidence_thresholds=[.5,.7,.9],selective_max_risk=.1,n_resamples=500).run();result.data['limitations'].append('Educational dataset: IID assumption declared for demonstration, not independently established; not clinical validation.')
    Path('outputs').mkdir(exist_ok=True);result.report('outputs/torch_audit.html');result.report('outputs/torch_audit.json',format='json');print('Device:',device,'accuracy:',result.data['metrics']['accuracy']);print(matrix_geometry(model[0].weight.detach().cpu().numpy())['stable_rank']);return result
if __name__=='__main__':main()
