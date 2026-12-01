import copy
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm, block_diag
from coo.fourier import (operators, actuator, basis, complex_coefficients, from_complex,
                         zoh_factor, initial_covariance, costs, ReferencePlant)
from coo.lqr import solve_lqr, moment_cost, rollout
from coo.identification import ols, block_fit, physics_fit
from coo.reduction import balanced, finite_gramians

class NumericalTests(unittest.TestCase):
    def test_modal_sign_phase_damping_and_forcing(self):
        for c in [-1.5,0.,1.5]:
            for nu in [0.,1e-13,.02,.1]:
                A,B=operators(c,nu,4,.05)
                q=np.arange(1.,9.)/8
                alpha=-nu*np.arange(1,5)**2-1j*c*np.arange(1,5)
                a=complex_coefficients(q)
                target=from_complex(np.exp(alpha*.05)*a+zoh_factor(alpha,.05)*complex_coefficients(actuator(4)[:,0])*.7)
                assert_allclose(A@q+B[:,0]*.7,target,rtol=1e-12,atol=1e-12)
                for k in range(4):
                    j=k+1
                    C=np.array([[-nu*j*j,-c*j],[c*j,-nu*j*j]])
                    aug=np.zeros((3,3)); aug[:2,:2]=C; aug[:2,2]=actuator(4)[2*k:2*k+2,0]
                    exact=expm(.05*aug)
                    assert_allclose(A[2*k:2*k+2,2*k:2*k+2],exact[:2,:2],atol=1e-12)
                    assert_allclose(B[2*k:2*k+2,0],exact[:2,2],atol=1e-12)
                    self.assertAlmostEqual(np.linalg.norm(A[2*k:2*k+2,2*k:2*k+2]@np.array([1.,0.])),np.exp(-nu*j*j*.05))
        # Pure advection moves cos(x) to cos(x-c t), giving positive sine.
        A,_=operators(1.,0.,1,.1)
        assert_allclose(A@np.array([1.,0.]),[np.cos(.1),np.sin(.1)],atol=1e-14)

    def test_parseval_fft_mean_and_actuator(self):
        q=np.linspace(-1,1,32); E=basis(16,128); y=E@q
        assert_allclose(E.T@E*(2*np.pi/128),np.eye(32),atol=1e-13)
        self.assertAlmostEqual(np.sum(y*y)*2*np.pi/128,q@q,places=12)
        assert_allclose(np.fft.fft(y)[1:17]/128,complex_coefficients(q),atol=1e-14)
        self.assertAlmostEqual(float(y.mean()),0.,places=14)
        self.assertAlmostEqual(float(np.linalg.norm(actuator(16))),1.)
        self.assertEqual(zoh_factor([0.],.05)[0],.05)
        assert_allclose(actuator(32)[:32],actuator(16))

    def test_lqr_stacked_optimization(self):
        A=np.array([[.9,.2],[0.,.8]]); B=np.array([[.2],[.4]])
        Q=np.diag([1.,2.]); Qf=np.eye(2); R=np.array([[.3]]); H=4
        K,P,_=solve_lqr(A,B,Q,R,Qf,H); x0=np.array([.6,-.8])
        # Independently condense all actions into one batch quadratic problem.
        F=np.vstack([np.linalg.matrix_power(A,t) for t in range(H+1)])
        G=np.zeros((2*(H+1),H))
        for t in range(1,H+1):
            for s in range(t): G[2*t:2*t+2,s:s+1]=np.linalg.matrix_power(A,t-1-s)@B
        QQ=block_diag(*([Q]*H+[Qf])); RR=np.eye(H)*R[0,0]
        U=-np.linalg.solve(RR+G.T@QQ@G,G.T@QQ@F@x0)
        vals,_,_,actions=rollout(A,B,K,Q,R,Qf,x0[None,:])
        assert_allclose(actions[:,0,0],U,atol=1e-12)
        self.assertAlmostEqual(vals[0],x0@P[0]@x0,places=12)

    def test_performance_identity_and_exact_quadrature(self):
        A,B=operators(.5,.02,3,.05); Q,R,Qf=costs(3,.05,'spatial')
        K,P,M=solve_lqr(A,B,Q,R,Qf,8); L=.6*K; X0=initial_covariance(3)
        J,_,X=moment_cost(A,B,L,Q,R,Qf,X0)
        Jstar=moment_cost(A,B,K,Q,R,Qf,X0)[0]
        gap=sum(float(np.trace((L[t]-K[t]).T@M[t]@(L[t]-K[t])@X[t])) for t in range(8))
        self.assertAlmostEqual(J-Jstar,gap,places=12)
        # 2n deterministic sigma points exactly integrate every quadratic cost.
        n=len(A); root=np.linalg.cholesky(X0)*np.sqrt(n)
        starts=np.vstack((root.T,-root.T))
        observed=rollout(A,B,L,Q,R,Qf,starts)[0].mean()
        self.assertAlmostEqual(J,observed,places=12)
        # Monte Carlo is additional approximate validation, never exact equality.
        rng=np.random.default_rng(410101)
        mc=rollout(A,B,L,Q,R,Qf,rng.normal(size=(4000,n))@np.linalg.cholesky(X0).T)[0]
        self.assertLess(abs(mc.mean()-J),5*mc.std(ddof=1)/np.sqrt(len(mc)))

    def test_reduction_coordinates_gramians_and_unstable_rejection(self):
        A,B=operators(.5,.02,8,.05); Q,R,Qf=costs(8,.05,'energy')
        Ar,Br,T,S,info=balanced(A,B,Q,8)
        assert_allclose(S@T,np.eye(8),atol=1e-9)
        self.assertLess(info['reachability_residual'],1e-9)
        K,_,_=solve_lqr(Ar,Br,T.T@Q@T,R,T.T@Qf@T,8)
        x=np.arange(16)/16
        assert_allclose(K[0]@(S@x),(K[0]@S)@x,atol=1e-12)
        Wc,Wo=finite_gramians(A,B,Q,10)
        assert_allclose(A@Wc@A.T-Wc+B@B.T-np.linalg.matrix_power(A,10)@B@B.T@np.linalg.matrix_power(A,10).T,0,atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(Wo).min(),-1e-12)
        with self.assertRaises(ValueError): balanced(np.eye(2),np.ones((2,1)),np.eye(2),1)

    def test_ols_singular_and_noisy(self):
        rng=np.random.default_rng(410102); X=rng.normal(size=(40,4)); U=rng.normal(size=(40,1))
        A,B=operators(.5,.1,2,.05); Y=X@A.T+U@B.T
        aa,bb,_=ols(X,U,Y); assert_allclose(aa,A,atol=1e-12); assert_allclose(bb,B,atol=1e-12)
        aa,bb,_=ols(np.zeros_like(X),U,Y)
        self.assertTrue(np.isfinite(aa).all() and np.isfinite(bb).all())
        aa,bb,info=ols(X,U,Y+rng.normal(size=Y.shape)*1e-4)
        self.assertLess(np.linalg.norm(aa-A),1e-3)

    def test_no_mutation_eval_isolation_and_continuation(self):
        rng=np.random.default_rng(410103); X=rng.normal(size=(25,4)); U=rng.normal(size=(25,1))
        A,B=operators(1.5,.1,2,.05); Y=X@A.T+U@B.T
        copies=[a.copy() for a in [X,U,Y]]
        for a in [X,U,Y]: a.setflags(write=False)
        first=block_fit(X,U,Y)
        # Change an evaluator-only target and future random stream; no learner argument changes.
        future=rng.normal(size=(100,4))*1000
        second=block_fit(X,U,Y)
        assert_allclose(first[0],second[0],atol=0,rtol=0)
        for a,b in zip([X,U,Y],copies): assert_allclose(a,b,atol=0,rtol=0)
        state=copy.deepcopy(rng.bit_generator.state)
        expected=rng.normal(size=5)
        restored=np.random.default_rng(); restored.bit_generator.state=state
        assert_allclose(restored.normal(size=5),expected,atol=0,rtol=0)
        plant=ReferencePlant(A,B); x=plant.step(np.ones(4),.2)
        saved=json.loads(json.dumps({'x':x.tolist(),'A':A.tolist(),'B':B.tolist()}))
        assert_allclose(ReferencePlant(np.array(saved['A']),np.array(saved['B'])).step(saved['x'],.3),plant.step(x,.3))

    def test_cross_time_terms_and_budget(self):
        # A=1, two unit residuals: final squared error 4, diagonal sum 2.
        residuals=np.ones(2)
        self.assertEqual(float(residuals.sum()**2),4.)
        self.assertEqual(float(np.sum(residuals**2)),2.)
        path=Path(__file__).resolve().parents[1]/'scripts/charged.py'
        spec=importlib.util.spec_from_file_location('charged',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        self.assertTrue(mod.gate(120,690)); self.assertFalse(mod.gate(120,691))
        self.assertGreaterEqual(mod.charged(),120)

if __name__=='__main__': unittest.main()
