"""Independent central-difference method-of-lines with adaptive integration."""
import numpy as np
from scipy.integrate import solve_ivp
from .fourier import basis

def evolve(c,nu,q,b,u,duration,grid,rtol=1e-10,atol=1e-12):
    E=basis(len(q)//2,grid)
    h=2*np.pi/grid
    forcing=E@b.reshape(-1)*u
    def rhs(_,y):
        yp,ym=np.roll(y,-1),np.roll(y,1)
        return -c*(yp-ym)/(2*h)+nu*(yp-2*y+ym)/h**2+forcing
    result=solve_ivp(rhs,(0,duration),E@q,method='DOP853',rtol=rtol,atol=atol)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[:,-1],result.nfev
