"""Conventional POD and stable discrete-time square-root balanced truncation."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

def pod(X, rank):
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    V = vt[:rank].T
    # deterministic orientation, with index ties resolved by NumPy argmax
    for j in range(rank):
        if V[np.argmax(np.abs(V[:,j])),j] < 0:
            V[:,j] *= -1
    return V,s

def finite_gramians(A,B,Q,horizon):
    Wc,Wo=np.zeros_like(A),np.zeros_like(A)
    power=np.eye(len(A))
    for _ in range(horizon):
        Wc+=power@B@B.T@power.T
        Wo+=power.T@Q@power
        power=A@power
    return Wc,Wo

def psd_factor(M, rtol):
    vals, vecs = np.linalg.eigh((M+M.T)/2)
    scale=max(float(vals[-1]),np.finfo(float).tiny)
    if vals[0] < -1e-11*scale:
        raise ValueError('materially indefinite Gramian')
    keep=vals>rtol*scale
    return vecs[:,keep]*np.sqrt(vals[keep]),vals

def balanced(A,B,Q,rank,rtol=1e-13):
    rho=float(np.max(np.abs(np.linalg.eigvals(A))))
    if rho>=1:
        raise ValueError('infinite-horizon balanced truncation requires stable fitted A')
    Wc=solve_discrete_lyapunov(A,B@B.T)
    Wo=solve_discrete_lyapunov(A.T,Q)
    Lc,ec=psd_factor(Wc,rtol)
    Lo,eo=psd_factor(Wo,rtol)
    U,s,Vh=np.linalg.svd(Lo.T@Lc,full_matrices=False)
    if len(s)<rank or s[rank-1]<=s[0]*rtol:
        raise ValueError('insufficient numerically reachable/observable rank')
    T=(Lc@Vh[:rank].T)/np.sqrt(s[:rank])
    S=(U[:,:rank].T@Lo.T)/np.sqrt(s[:rank,None])
    Ar,Br=S@A@T,S@B
    info=dict(spectral_radius=rho,hankel_singular_values=s.tolist(),
              reachable_numerical_rank=Lc.shape[1],gramian_eigenvalues=ec.tolist(),
              biorthogonal_residual=float(np.linalg.norm(S@T-np.eye(rank))),
              reachability_residual=float(np.linalg.norm(A@Wc@A.T-Wc+B@B.T)/max(np.linalg.norm(Wc),1e-30)),
              observability_residual=float(np.linalg.norm(A.T@Wo@A-Wo+Q)/max(np.linalg.norm(Wo),1e-30)),
              reduced_spectral_radius=float(max(abs(np.linalg.eigvals(Ar)))))
    return Ar,Br,T,S,info
