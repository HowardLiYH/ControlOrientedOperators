"""Real orthonormal periodic Fourier coordinates, ordered cosine then sine."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import block_diag

def actuator(pairs):
    b = np.zeros(2*pairs)
    j = np.arange(1, 9, dtype=float)
    values = 1/(1+j*j)
    values /= np.linalg.norm(values)  # normalize physical profile once, never per truncation
    b[0:2*min(pairs, 8):2] = values[:min(pairs, 8)]
    return b[:, None]

def basis(pairs, grid):
    xi = 2*np.pi*np.arange(grid)/grid
    out = np.empty((grid, 2*pairs))
    j = np.arange(1, pairs+1)
    out[:, 0::2] = np.cos(xi[:, None]*j)/np.sqrt(np.pi)
    out[:, 1::2] = np.sin(xi[:, None]*j)/np.sqrt(np.pi)
    return out

def complex_coefficients(q):
    return (q[0::2]-1j*q[1::2])/(2*np.sqrt(np.pi))

def from_complex(a):
    q = np.empty(2*len(a))
    q[0::2] = 2*np.sqrt(np.pi)*a.real
    q[1::2] = -2*np.sqrt(np.pi)*a.imag
    return q

def zoh_factor(alpha, dt):
    alpha = np.asarray(alpha, dtype=complex)
    out = np.full(alpha.shape, dt, dtype=complex)
    np.divide(np.expm1(alpha*dt), alpha, out=out, where=alpha != 0)
    return out

def operators(c, nu, pairs, dt, b=None):
    if nu < 0 or dt <= 0:
        raise ValueError('nu must be nonnegative and dt positive')
    b = actuator(pairs) if b is None else np.asarray(b).reshape(-1, 1)
    j = np.arange(1, pairs+1)
    alpha = -nu*j*j-1j*c*j
    v = np.exp(alpha*dt)
    A = block_diag(*[np.array([[a.real, a.imag], [-a.imag, a.real]]) for a in v])
    bc = complex_coefficients(b[:, 0])
    B = from_complex(zoh_factor(alpha, dt)*bc)[:, None]
    return A, B

def initial_covariance(pairs):
    return np.diag(np.repeat(1/(1+np.arange(1, pairs+1, dtype=float)**2), 2))

def costs(pairs, dt, name):
    Qf = np.eye(2*pairs)
    if name == 'spatial':
        b = actuator(pairs)
        Qf += 4*b@b.T
    elif name != 'energy':
        raise ValueError(name)
    return dt*Qf, np.array([[.1*dt]]), Qf

@dataclass(frozen=True)
class ReferencePlant:
    A: np.ndarray
    B: np.ndarray

    @classmethod
    def build(cls, c, nu, pairs, dt):
        A, B = operators(c, nu, pairs, dt)
        A.setflags(write=False)
        B.setflags(write=False)
        return cls(A, B)

    def step(self, modes, u):
        return self.A@np.asarray(modes) + self.B[:, 0]*float(u)
