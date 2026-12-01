# Mathematics and assumptions

These are established identities and project derivations, not originality
claims. This note makes explicit the gap between an approximation criterion
and actual closed-loop cost. The intuition is that spatial energy describes
the field, whereas control relevance also depends on the actuator, cost and
future feedback. A representation can lose field energy with almost no
additional controllable cost.

## 1. Exact PDE evolution and conventions

The nondimensional real field y(xi,t) on [0,2pi] satisfies

\[
 y_t=-c y_\xi+\nu y_{\xi\xi}+b(\xi)u(t),\qquad \nu>0.
\]

Coefficients c and nu are fixed unknown parameters for each plant; resets are
random. u is one real scalar, constant within each interval of length Delta.
Periodicity eliminates boundary terms. Integrating over the domain gives

\[
 \frac{d}{dt}\int y\,d\xi=u(t)\int b\,d\xi.
\]

The two integrals are zero initially/for the actuator, so the mean stays zero.
If that assumption were removed the zero mode would need explicit treatment.

Write y=sum_j a_j exp(i j xi), with a_-j=conj(a_j). Differentiation gives
y_xi=sum_j i j a_j exp(i j xi) and y_xixi=sum_j -j²a_j exp(i j xi).
Equating coefficients,

\[
 \dot a_j=\alpha_j a_j+b_j u,\quad \alpha_j=-\nu j^2-i c j.
\]

Multiply the ODE by exp(-alpha_j t), integrate, then multiply back:

\[
 a_j(t+\Delta)=e^{\alpha_j\Delta}a_j(t)
   +b_j u\int_0^\Delta e^{\alpha_j s}\,ds
 =e^{\alpha_j\Delta}a_j(t)+b_j u\frac{\operatorname{expm1}(\alpha_j\Delta)}{\alpha_j}.
\]

At alpha=0 the integral is Delta by continuity. Damping is exp(-nu j² Delta)
and phase is -c j Delta. The code independently checks the forcing integral
against an augmented matrix exponential, including zero and small arguments.

Real coordinates q_j=(q_j^c,q_j^s) use cos(j xi)/sqrt(pi), sin(j xi)/sqrt(pi).
Euler's formula gives a_j=(q_j^c-i q_j^s)/(2 sqrt(pi)). Thus

\[
 \dot q_j=\begin{pmatrix}-\nu j^2&-cj\\cj&-\nu j^2\end{pmatrix}q_j+\beta_j u.
\]

In particular cos(xi) advects to cos(xi-c t)=cos(xi)cos(c t)+sin(xi)sin(c t):
the real sine coefficient is positive for positive c t. Stack M pairs into
x in R^(2M), A block diagonal in R^(2M x 2M), B in R^(2M x 1).
For grid N>2M, E is the N x 2M basis-evaluation matrix and

\[
 E^\top E\,(2\pi/N)=I,\quad
 \|y\|_{L^2}^2=x^\top x=2\pi\sum_{j\in\mathbb Z}|a_j|^2,
 \quad a_j=\mathrm{FFT}(y)_j/N.
\]

These are different normalizations; complex coefficient energy is not directly
the Euclidean energy of the real state without the 2pi factor.

## 2. Finite-horizon LQR by completing the square

Let x_(t+1)=A x_t+B u_t+w_t, horizon H=30, and

\[
 J=E\left[\sum_{t=0}^{H-1}(x_t^\top Qx_t+u_t^\top Ru_t)+x_H^\top Q_f x_H\right].
\]

Q,Qf are symmetric PSD n x n; R is positive scalar here (the implementation
also accepts m x m). Q=Delta I, Qf=I, R=.1 Delta; the declared spatial cost adds
4bbᵀ to both state metrics before the stage Delta factor. This is a discrete
objective. Exact continuous-time running-cost integration would introduce other
discrete weights and potentially cross terms; we do not claim that objective.

Assume V_(t+1)(x)=xᵀP_(t+1)x+d_(t+1). Independent zero-mean noise has covariance W.
For fixed x,u,

\[
 E[(Ax+Bu+w)^\top P(Ax+Bu+w)]
 =(Ax+Bu)^\top P(Ax+Bu)+\operatorname{tr}(PW).
\]

The cross terms vanish because E[w|x,u]=0. Expanding the remaining expression
in the Bellman minimization yields

\[
 x^\top(Q+A^\top PA)x+2u^\top B^\top PAx+u^\top M u
   +d_{t+1}+\operatorname{tr}(PW),\quad M=R+B^\top PB\succ0.
\]

The derivative in u is 2Mu+2BᵀPAx. Setting it to zero gives the **signed** gain

\[
 K_t=-M_t^{-1}B^\top P_{t+1}A,\qquad u_t=K_t x_t.
\]

The implementation solves the system rather than forming an inverse. Starting
at P_H=Qf and substituting u=Kx gives

\[
 P_t=Q+K_t^\top RK_t+(A+BK_t)^\top P_{t+1}(A+BK_t),
 \quad d_t=d_{t+1}+\operatorname{tr}(P_{t+1}W).
\]

Finite H and R>0 suffice for these recursions; no infinite-horizon stability
claim is needed. The pilot has W=0. A stacked batch optimization independently
verifies the gains and cost.

## 3. Full-order evaluation and the performance identity

For any evaluated gains L_t define the second moment X_t^L=E[x_t x_tᵀ].
It equals covariance only for zero mean. Fixed matrices can be taken outside
expectation without changing their order:

\[
 E[F x_tx_t^\top F^\top]=F E[x_tx_t^\top]F^\top.
\]

Independence/zero mean of w remove cross terms, so X_(t+1)^L=F_t X_t^L F_tᵀ+W,
F_t=A+B L_t. Consequently

\[
 J(L)=\sum_t\operatorname{tr}[(Q+L_t^\top RL_t)X_t^L]
             +\operatorname{tr}(Q_fX_H^L).
\]

Complete the square in the **true** Bellman equation:

\[
 \ell(x,u)+E[V_{t+1}^*(x_+)|x,u]-V_t^*(x)
 =(u-K_t^*x)^\top M_t^*(u-K_t^*x).
\]

Take expectations along L and sum. Intermediate value functions cancel; the
terminal value equals the terminal cost. The common initial value is J(K*).
Therefore

\[
 J(L)-J(K^*)=\sum_t\operatorname{tr}[(L_t-K_t^*)^\top M_t^*(L_t-K_t^*)X_t^L].
\]

The occupancy is that of L, not K*. Replacing it by optimal occupancy is a
surrogate, not this identity. Reduced resynthesis also differs from projecting
the full gain. No D3 surrogate optimization was implemented. Exact sigma-point
quadrature, Monte Carlo fixture, and every study gain verify cost consistency.

## 4. Orthogonal reduction versus classical balancing

For orthonormal V in R^(n x r), z=Vᵀx, Qr=VᵀQV and Qfr=VᵀQfV.
The fitted model has Ar in R^(r x r), Br in R^(r x 1). Reduced LQR produces
Kr in R^(1 x r), hence u=Kr Vᵀx. The true system remains n-dimensional;
the reduced nominal cost omits discarded dynamics and is not reported as truth.

For balancing, trial T and test S instead satisfy ST=I_r. Generally S != Tᵀ.
Use z=Sx, Ar=SAT, Br=SB, Qr=TᵀQT and u=Kr Sx. We use discrete stable LTI
Gramians, not an asserted finite-horizon optimal-control bound:

\[
 W_c=AW_cA^\top+BB^\top,\quad W_o=A^\top W_oA+Q.
\]

Factor Wc=Lc Lcᵀ and Wo=Lo Loᵀ on their positive numerical ranges.
If LoᵀLc=U Sigma Vᵀ, choose T=Lc V_r Sigma_r^(-1/2) and
S=Sigma_r^(-1/2) U_rᵀ Loᵀ. Multiplication gives ST=I_r.
Thresholds and stability rejection were frozen before fitting. The fitted
model supplies every Gramian; true coefficients never supply the reducer.

Modes above 8 are unactuated. Exact full controllability is therefore absent.
Numerical Gramian rank additionally depends on scale/tolerance. Balanced
truncation's familiar input/output error results concern stable minimal
realizations and zero initial state; they do not directly certify this
random-initial-state feedback objective. We evaluate that cost explicitly.
See [Rowley (2005)](https://cwrowley.princeton.edu/papers/bt_ijbc3.pdf).

## 5. Why errors do not simply add

For identical planned actions and linear dynamics, an additive local residual
e_(s+1) gives exactly delta x_H=sum_s A^(H-1-s)e_(s+1). Its terminal quadratic
error is

\[
 \delta x_H^\top Q_f\delta x_H
 =\sum_{s,t}e_{s+1}^\top(A^{H-1-s})^\top Q_f A^{H-1-t}e_{t+1}.
\]

Terms with s != t are cross-time terms. They disappear in expectation only
under additional conditions such as appropriate zero cross-covariances.
For A=Qf=1 and two residuals equal to 1, final squared error is 4 while the sum
of separate squares is 2. The actual cost change also contains the linear
term 2 x_Hᵀ Qf delta x_H. With feedback, changes in actions must be propagated.
Likewise, shared scalar feedback can create off-diagonal state moments even
from diagonal X0; their norms are retained in summary.json.

Finite-horizon reachability/cost Gramians are sums of A^k BBᵀ(A^k)ᵀ and
(A^k)ᵀ Q A^k. These describe open-loop input/output geometry, not the exact
closed-loop cost sensitivity. High-energy uncontrollable coordinates may
contribute irreducible cost while offering no control improvement.

## 6. Identifiability and the honest resolution limit

The physical estimator minimizes exact transition residuals including B(c,nu),
with 0<=c<=2 and .005<=nu<=.2. A deterministic [1,.06] start and at most
100 actual residual calls were declared. It does not extract wrapped phase.
At Delta=.05, the j=1 phase ranges over [0,.1], so the prior excludes aliases
c+2pi/Delta; diffusion magnitude is strictly monotone in nu. Nonzero excitation
is still necessary. Independent reset observations and actions give full-rank
local regression designs in the observed tapes (see fit manifests).

The initial variance 1/(1+j²) is summable, but does not define an infinitely
smooth random field at t=0. Finite-truncation smoothness must not be confused
with infinite-series regularity. Modes j>16 have no actuation and no spatial
cost coupling, so their expected omitted cost is exactly

\[
 \sum_{j>16}\frac{2}{1+j^2}\left[
 \Delta\frac{1-r_j^H}{1-r_j}+r_j^H\right],\quad
 r_j=e^{-2\nu j^2\Delta}.
\]

We sum through 100000 and bound the remaining tail by the integral comparison
2 Delta/[100000 (1-r_100000)] plus its negligible terminal tail (below float64
underflow for these nu,H). Shared low-mode dynamics are identical at all M.
This tail is controller-independent for the true optimum here; it is not a
guarantee for arbitrary actuator profiles or learned feedback on unseen modes.

The finite reference and MOL checks verify implementation and resolution within
this contract. They do not turn four design points into population evidence.
The key conclusion is that a valid control distinction can exist without a
practically useful research gap after strong classical baselines.
