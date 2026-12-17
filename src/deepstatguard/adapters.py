"""Explicit adapter for PyTorch modules (single tensor input/output)."""
import numpy as np

class TorchAdapter:
    def __init__(self,model,*,task='classification',classes=None,output='logits',batch_size=256,device=None):
        import torch
        if task not in {'classification','regression'} or output not in {'logits','probabilities'} or batch_size<1: raise ValueError('Invalid adapter settings')
        self.model=model;self.task=task;self.output=output;self.batch_size=batch_size;self.classes_=None if classes is None else np.asarray(classes)
        if task=='classification' and (self.classes_ is None or self.classes_.ndim!=1 or len(self.classes_)<2): raise ValueError('Explicit class order required')
        if device is None:
            parameter=next(model.parameters(),None); buffer=next(model.buffers(),None);device=parameter.device if parameter is not None else buffer.device if buffer is not None else 'cpu'
        self.device=torch.device(device)
    def _raw(self,X):
        import torch
        if len(X)==0:raise ValueError('Empty inputs')
        # Restore each module mode, including deliberately frozen BN layers.
        modes=[(m,m.training) for m in self.model.modules()]; self.model.eval(); outputs=[]
        try:
            with torch.inference_mode():
                for i in range(0,len(X),self.batch_size):
                    a=torch.as_tensor(np.asarray(X[i:i+self.batch_size]),dtype=torch.float32,device=self.device); o=self.model(a)
                    outputs.append(o.detach().cpu().numpy())
        finally:
            for m,mode in modes:m.training=mode
        return np.concatenate(outputs,axis=0)
    def predict_proba(self,X):
        if self.task!='classification': raise AttributeError('No regression probabilities')
        from scipy.special import expit,softmax
        z=self._raw(X)
        if z.ndim==1 or (z.ndim==2 and z.shape[1]==1):
            if len(self.classes_)!=2: raise ValueError('One output requires two classes')
            p=expit(z.reshape(-1)) if self.output=='logits' else z.reshape(-1);return np.column_stack([1-p,p])
        if z.ndim!=2 or z.shape[1]!=len(self.classes_):raise ValueError('Output shape does not match classes')
        return softmax(z,axis=1) if self.output=='logits' else z
    def predict(self,X):
        if self.task=='classification':return self.classes_[self.predict_proba(X).argmax(1)]
        z=self._raw(X)
        if z.ndim==1 or (z.ndim==2 and z.shape[1]==1):return z.reshape(-1)
        raise ValueError('Only single-output regression supported')

class KerasAdapter:
    """Keras single-input/single-output adapter; explicit logits/probabilities."""
    def __init__(self,model,*,task='classification',classes=None,output='probabilities',batch_size=256):
        if task not in ('classification','regression') or output not in ('logits','probabilities') or batch_size<1:raise ValueError('Invalid adapter settings')
        self.model=model;self.task=task;self.output=output;self.batch_size=batch_size;self.classes_=None if classes is None else np.asarray(classes)
        if task=='classification' and (self.classes_ is None or self.classes_.ndim!=1 or len(self.classes_)<2 or len(set(self.classes_.tolist()))!=len(self.classes_)):raise ValueError('Explicit unique class order required')
    def _raw(self,X):
        z=np.asarray(self.model.predict(X,batch_size=self.batch_size,verbose=0))
        if not np.isfinite(z).all() or len(z)!=len(X):raise ValueError('Invalid model output')
        return z
    def predict_proba(self,X):
        return TorchAdapter.predict_proba(self,X)
    def predict(self,X):
        return TorchAdapter.predict(self,X)
