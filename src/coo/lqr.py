"""Signed-gain finite-horizon LQR and true-plant evaluation."""
import numpy as np

def solve_lqr(A, B, Q, R, Qf, horizon):
    n, m = B.shape
    P = np.empty((horizon+1, n, n))
    K = np.empty((horizon, m, n))
    M = np.empty((horizon, m, m))
    P[-1] = Qf
    for t in range(horizon-1, -1, -1):
        M[t] = R+B.T@P[t+1]@B
        K[t] = -np.linalg.solve(M[t], B.T@P[t+1]@A)
        F = A+B@K[t]
        Pt = Q + K[t].T@R@K[t] + F.T@P[t+1]@F
        P[t] = (Pt+Pt.T)/2
    return K, P, M

def moment_cost(A, B, K, Q, R, Qf, X0, W=None):
    X = X0.copy()
    W = np.zeros_like(X) if W is None else W
    cost, effort = 0., 0.
    moments = [X.copy()]
    for gain in K:
        effort += float(np.trace(gain@X@gain.T))
        cost += float(np.trace((Q+gain.T@R@gain)@X))
        F = A+B@gain
        X = F@X@F.T+W
        X = (X+X.T)/2
        moments.append(X.copy())
    cost += float(np.trace(Qf@X))
    if not np.isfinite(cost):
        raise FloatingPointError('nonfinite true-plant cost')
    return cost, effort, np.array(moments)

def rollout(A, B, K, Q, R, Qf, starts):
    x = np.asarray(starts).copy()  # rows are paired initial conditions
    values = np.zeros(len(x))
    effort = np.zeros(len(x))
    states, actions = [x.copy()], []
    for gain in K:
        u = x@gain.T
        values += np.einsum('bi,ij,bj->b', x,Q,x)+np.einsum('bi,ij,bj->b',u,R,u)
        effort += np.sum(u*u, axis=1)
        x = x@A.T+u@B.T
        states.append(x.copy())
        actions.append(u.copy())
    values += np.einsum('bi,ij,bj->b',x,Qf,x)
    return values, effort, np.array(states), np.array(actions)
