"""Learners accept only observed transitions and public structural priors."""
import numpy as np
from scipy.optimize import least_squares
from .fourier import operators

def ols(X, U, Y, rcond=1e-12):
    design = np.column_stack((X, U))
    theta, _, rank, sv = np.linalg.lstsq(design, Y, rcond=rcond)
    n = X.shape[1]
    return theta[:n].T, theta[n:].T, dict(rank=int(rank), design_columns=design.shape[1],
                                        singular_values=sv.tolist(),
                                        residual_sq=float(np.sum((design@theta-Y)**2)))

def block_fit(X, U, Y, rcond=1e-12):
    n = X.shape[1]
    A, B, info = np.zeros((n,n)), np.zeros((n,U.shape[1])), []
    for k in range(0,n,2):
        aa, bb, report = ols(X[:,k:k+2],U,Y[:,k:k+2],rcond)
        A[k:k+2,k:k+2], B[k:k+2] = aa, bb
        info.append(report)
    return A,B,info

def physics_fit(X,U,Y,dt,b,bounds,start,max_calls=100):
    calls = []
    def residual(theta):
        if len(calls) >= max_calls:
            raise RuntimeError('physical residual-call cap reached')
        A,B = operators(*theta, X.shape[1]//2, dt, b)
        res = X@A.T+U@B.T-Y
        calls.append(dict(theta=theta.tolist(), sse=float(np.sum(res*res))))
        return res.ravel()
    result = least_squares(residual, start, bounds=bounds, max_nfev=max_calls//3,
                           xtol=1e-12,ftol=1e-12,gtol=1e-12,method='trf')
    A,B=operators(*result.x,X.shape[1]//2,dt,b)
    return A,B,dict(parameters=result.x.tolist(),success=bool(result.success),
                    message=result.message,nfev=result.nfev,actual_residual_calls=len(calls),
                    cost=float(result.cost),optimality=float(result.optimality),trace=calls)
