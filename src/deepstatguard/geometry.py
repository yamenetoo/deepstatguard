"""Linear-algebra diagnostics for learned embeddings and weight matrices."""
import numpy as np

def matrix_geometry(matrix):
    x=np.asarray(matrix,float)
    if x.ndim!=2 or not x.size or not np.isfinite(x).all():raise ValueError('Finite nonempty 2D matrix required')
    s=np.linalg.svd(x,compute_uv=False);top=s[0];sq=s*s;total=s.sum();p=s/total if total else s;positive=p[p>0];rank=int(np.linalg.matrix_rank(x));return dict(shape=list(x.shape),numerical_rank=rank,spectral_norm=float(top),frobenius_norm=float(np.linalg.norm(x)),stable_rank=float(sq.sum()/sq[0]) if top else 0.,effective_rank=float(np.exp(-np.sum(positive*np.log(positive)))) if top else 0.,condition_number=float(top/s[-1]) if rank==min(x.shape) and s[-1]>0 else None,singular_values=s.tolist())

def embedding_geometry(embeddings):
    x=np.asarray(embeddings,float)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():raise ValueError('Expected finite 2D embeddings')
    x=x-x.mean(0);out=matrix_geometry(x);s=np.asarray(out['singular_values']);v=s*s;out['explained_variance_ratio']=(v/v.sum()).tolist() if v.sum() else [0.]*len(v);out['participation_ratio']=float(v.sum()**2/np.sum(v*v)) if v.sum() else 0.;return out

def linear_cka(a,b):
    x=np.asarray(a,float);y=np.asarray(b,float)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Aligned finite embedding matrices required')
    x=x-x.mean(0);y=y-y.mean(0);den=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y);return float(np.clip(np.linalg.norm(x.T@y)**2/den,0,1)) if den else None
