"""Evaluator-only true full-order controller assessment, after all fitting."""
import csv,hashlib,json,time
from pathlib import Path
import numpy as np
from coo.fourier import operators,initial_covariance,costs
from coo.lqr import solve_lqr,moment_cost,rollout

root=Path(__file__).resolve().parents[1]; out=root/'results/D2'; fits=out/'fits'
cfg=json.loads((root/'configs/development.json').read_text())
if (out/'summary.json').exists(): raise SystemExit('Refusing to overwrite evaluation')
rows=[]; raw=[]; trajectories={}; diagnostics=[]
fitmanifest=json.loads((fits/'manifest.json').read_text()); mm={x['name']:x for x in fitmanifest}
for i,((c,nu),seed) in enumerate(zip(cfg['plants'],cfg['development_seeds'])):
    A,B=operators(c,nu,cfg['pairs'],cfg['dt']); n=len(A); H=cfg['horizon']; X0=initial_covariance(n//2)
    rng=np.random.default_rng(np.random.SeedSequence([seed,3]))
    starts=rng.normal(size=(cfg['heldout_starts'],n))*np.sqrt(np.diag(X0))
    np.save(out/f'heldout_starts_plant{i}.npy',starts)
    tape=np.load(out/f'training/plant{i}.npz'); X,U,Y=tape['X'],tape['U'],tape['Y']
    for costname in cfg['costs']:
        Q,R,Qf=costs(n//2,cfg['dt'],costname)
        t=time.process_time(); Kstar,Pstar,Mstar=solve_lqr(A,B,Q,R,Qf,H); oraclecpu=time.process_time()-t
        Jstar=moment_cost(A,B,Kstar,Q,R,Qf,X0)[0]
        for method in cfg['methods']:
            fitmethod='D-LowFreq' if method=='D-ReducedPrediction' else method
            meta={}
            if method=='D-FullTrue':
                K=Kstar; Ap,Bp,T,S=A,B,None,None; dim=n; plan=oraclecpu
            elif method=='D-Zero':
                K=np.zeros_like(Kstar); Ap,Bp,T,S=A,B,None,None; dim=0; plan=0.
            else:
                name=f'plant{i}_{costname}_{fitmethod}'; model=np.load(fits/f'{name}.npz'); meta=mm[name]
                Ap,Bp=model['A'],model['B']; T=model['T'] if 'T' in model else None
                S=model['S'] if 'S' in model else (T.T if T is not None else None)
                K=model['K'] if S is None else model['K']@S; dim=len(Ap); plan=meta['planning_cpu']
            t=time.process_time(); J,effort,moments=moment_cost(A,B,K,Q,R,Qf,X0); evalcpu=time.process_time()-t
            per,ue,states,actions=rollout(A,B,K,Q,R,Qf,starts)
            gap=sum(float(np.trace((K[h]-Kstar[h]).T@Mstar[h]@(K[h]-Kstar[h])@moments[h])) for h in range(H))
            assert abs((J-Jstar)-gap)<1e-9*max(J,1)
            # Prediction assessment uses held-out starts and a separate zero-action rollout.
            if method=='D-Zero': one, multi, train_error=None,None,None
            else:
                z=starts if S is None else starts@S.T
                yp=z@Ap.T; pred=yp if T is None else yp@T.T
                one=float(np.sum((pred-starts@A.T)**2)/np.sum((starts@A.T)**2))
                zt=X if S is None else X@S.T; pp=zt@Ap.T+U@Bp.T; pp=pp if T is None else pp@T.T
                train_error=float(np.sum((pp-Y)**2)/np.sum(Y**2))
                full=starts.copy(); num=0.;den=0.
                for _ in range(10):
                    z=z@Ap.T;full=full@A.T;pred=z if T is None else z@T.T
                    num+=np.sum((pred-full)**2);den+=np.sum(full**2)
                multi=float(num/den)
            # Full observation and optional projection; benchmark actual retained reduced feedback path.
            Ksmall=K if S is None else model['K']; xx=starts[0]
            t=time.process_time()
            for _ in range(1000):
                u=Ksmall[0]@(xx if S is None else S@xx)
            latency=(time.process_time()-t)/1000
            row=dict(plant=i,c=c,nu=nu,cost=costname,method=method,dimension=dim,
                     expected_cost=J,oracle_cost=Jstar,absolute_excess=J-Jstar,
                     normalized_excess=(J-Jstar)/max(Jstar,1e-8),expected_effort=cfg['dt']*effort,
                     heldout_mean_cost=float(np.mean(per)),heldout_max_cost=float(np.max(per)),
                     heldout_max_abs_action=float(np.max(np.abs(actions))),
                     one_step_relative_squared_error=one,rollout_relative_squared_error=multi,training_relative_squared_error=train_error,
                     planning_cpu=plan,evaluation_cpu=evalcpu,controller_action_cpu=latency,
                     persistent_numeric_bytes=meta.get('persistent_numeric_bytes',A.nbytes+B.nbytes+K.nbytes if dim else 0),
                     alias_of='D-LowFreq' if method=='D-ReducedPrediction' else None,
                     performance_identity_residual=abs(J-Jstar-gap),status='FINITE')
            rows.append(row)
            for h,(v,e) in enumerate(zip(per,ue)):
                raw.append(dict(plant=i,seed=seed,cost=costname,method=method,start=h,cost_value=float(v),effort=cfg['dt']*float(e)))
            # Preserve every trajectory/action, not just a favorable example.
            trajectories[f'p{i}_{costname}_{method}_states']=states
            trajectories[f'p{i}_{costname}_{method}_actions']=actions
            if method=='D-FullTrue':
                off=moments[1]-np.diag(np.diag(moments[1]))
                diagnostics.append(dict(plant=i,cost=costname,offdiagonal_second_moment_norm=float(np.linalg.norm(off)),
                                        full_spectral_radius=float(max(abs(np.linalg.eigvals(A))))))
np.savez_compressed(out/'trajectories.npz',**trajectories)
with (out/'raw.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
with (out/'baseline_summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(out/'summary.json').write_text(json.dumps(dict(status='COMPLETE_INTERNAL_DEVELOPMENT',rows=rows,diagnostics=diagnostics,
                  reporting_runs_executed=0,independent_population_replicates=0,fixed_design_points=4),indent=2)+'\n')
print(json.dumps([dict(plant=r['plant'],cost=r['cost'],method=r['method'],J=r['expected_cost'],excess=r['normalized_excess']) for r in rows],indent=2))
