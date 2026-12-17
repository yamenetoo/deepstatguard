"""Local neural geometry; diagnostics are not generalization guarantees."""
import numpy as np


def _rows(matrix):
    j=np.asarray(matrix,float)
    if j.ndim!=2 or not j.size or j.size>2_000_000 or not np.isfinite(j).all():
        raise ValueError('Finite nonempty 2D Jacobian, at most 2M entries')
    return j


def empirical_ntk(jacobian):
    """Scalar-output empirical neural tangent kernel J J^T, at fixed parameters."""
    j=_rows(jacobian)
    if len(j)>1000: raise ValueError('At most 1000 observations for dense NTK')
    k=j@j.T
    if not np.isfinite(k).all(): raise ValueError('Kernel overflow')
    return k


def empirical_fisher(score_gradients):
    """Spectrum of observed score outer-product mean; not the expected Fisher."""
    j=_rows(score_gradients); s=np.linalg.svd(j,compute_uv=False); eig=s**2/len(j)
    if not np.isfinite(eig).all(): raise ValueError('Spectrum overflow')
    return dict(n=len(j),parameters=j.shape[1],trace=float(eig.sum()),largest_eigenvalue=float(eig[0]),leading_spectrum=eig.tolist(),rank=int(np.linalg.matrix_rank(j)))


def hessian_spectrum(hessian):
    """Dense symmetric Hessian eigenvalues, trace, negative-curvature fraction."""
    h=_rows(hessian)
    if h.shape[0]!=h.shape[1] or len(h)>1000 or not np.allclose(h,h.T,rtol=1e-8,atol=1e-10):
        raise ValueError('Symmetric square Hessian of size at most 1000 required')
    eig=np.linalg.eigvalsh(h/2+h.T/2); tol=np.finfo(float).eps*len(h)*max(1.,float(np.max(np.abs(eig))))
    return dict(eigenvalues=eig.tolist(),trace=float(eig.sum()),minimum=float(eig[0]),maximum=float(eig[-1]),negative_fraction=float(np.mean(eig < -tol)),tolerance=float(tol))


def torch_scalar_jacobian(model, inputs):
    """Per-observation scalar-output Jacobian w.r.t. trainable parameters (eval mode)."""
    import torch
    params=tuple(p for p in model.parameters() if p.requires_grad)
    if any(m.training for m in model.modules()) or not params or not isinstance(inputs,torch.Tensor) or inputs.ndim<2 or not len(inputs) or len(inputs)*sum(p.numel() for p in params)>2_000_000:
        raise ValueError('Eval-mode model, nonempty tensor batch and <=2M Jacobian entries required')
    rows=[]
    with torch.enable_grad():
        for x in inputs:
            y=model(x.unsqueeze(0))
            if not isinstance(y,torch.Tensor) or y.numel()!=1: raise ValueError('One scalar output per observation required')
            gs=torch.autograd.grad(y.reshape(()),params,allow_unused=True) if y.requires_grad else (None,)*len(params)
            rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1).cpu().double() for p,g in zip(params,gs)]).numpy())
    return _rows(np.stack(rows))


def jax_scalar_jacobian(function, params, inputs):
    """Per-observation scalar-output Jacobian of pure function(params, sample)."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    x=jnp.asarray(inputs); flat,unravel=ravel_pytree(params)
    if x.ndim<1 or not len(x) or not flat.size or len(x)*flat.size>2_000_000:
        raise ValueError('Nonempty batch and <=2M Jacobian entries required')
    def scalar(p,z):
        y=jnp.asarray(function(unravel(p),z))
        if y.ndim!=0: raise ValueError('Scalar output required')
        return y
    return _rows(np.asarray(jax.vmap(jax.grad(scalar),in_axes=(None,0))(flat,x)))
