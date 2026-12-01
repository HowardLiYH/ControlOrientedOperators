"""Training process: consumes observed tapes and public learner config only."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from coo.fourier import actuator,costs
from coo.identification import block_fit,ols,physics_fit
from coo.reduction import pod,balanced,finite_gramians
from coo.lqr import solve_lqr

root=Path(__file__).resolve().parents[1]; train=root/'results/D2/training'; out=root/'results/D2/fits'; out.mkdir(exist_ok=True)
cfg=json.loads((train/'learner_config.json').read_text()); records=[]
if list(out.glob('*.npz')): raise SystemExit('Refusing to overwrite fits')
for file in sorted(train.glob('plant*.npz')):
    data=np.load(file); X,U,Y=data['X'],data['U'],data['Y']; n=X.shape[1]; r=cfg['rank']
    for a in [X,U,Y]: a.setflags(write=False)
    common_bytes=X.nbytes+U.nbytes+Y.nbytes
    base={}
    t=time.process_time()
    A,B,info=physics_fit(X,U,Y,cfg['dt'],actuator(n//2),cfg['physics_bounds'],cfg['physics_start'],cfg['physics_max_residual_calls'])
    base['D-PhysicsID']=(A,B,None,None,time.process_time()-t,info,2)
    t=time.process_time(); A,B,info=block_fit(X,U,Y,cfg['ols_rcond'])
    teacher_cpu=time.process_time()-t; teacherA,teacherB=A,B
    base['D-FullID']=(A,B,None,None,teacher_cpu,dict(block_fits=info),3*n)
    t=time.process_time(); V=np.eye(n)[:,:r]
    A,B,info=ols(X@V,U,Y@V,cfg['ols_rcond'])
    base['D-LowFreq']=(A,B,V,V.T,time.process_time()-t,info,r*(r+1))
    t=time.process_time(); V,sv=pod(X,r); A,B,info=ols(X@V,U,Y@V,cfg['ols_rcond'])
    info['snapshot_singular_values']=sv.tolist()
    base['D-POD']=(A,B,V,V.T,time.process_time()-t,info,r*(r+1))
    for costname in cfg['costs']:
        Q,R,Qf=costs(n//2,cfg['dt'],costname)
        t=time.process_time(); A,B,T,S,info=balanced(teacherA,teacherB,Q,r,cfg['balanced_gramian_rtol'])
        models=dict(base)
        models['D-Balanced']=(A,B,T,S,time.process_time()-t,info,0)
        Wc,Wo=finite_gramians(teacherA,teacherB,Q,cfg['horizon'])
        for method,(A,B,T,S,fitcpu,info,parameters) in models.items():
            Qr=Q if T is None else T.T@Q@T; Qfr=Qf if T is None else T.T@Qf@T
            start=time.process_time(); K,P,M=solve_lqr(A,B,Qr,R,Qfr,cfg['horizon']); plan=time.process_time()-start
            tensors=dict(A=A,B=B,K=K)
            if T is not None:
                tensors['T']=T
                if method=='D-Balanced': tensors['S']=S
            if method=='D-PhysicsID': tensors['theta']=np.array(info['parameters'])
            if method=='D-FullID': tensors.update(Wc_diagnostic=Wc,Wo_diagnostic=Wo)
            name=f'{file.stem}_{costname}_{method}'
            np.savez_compressed(out/f'{name}.npz',**tensors)
            modelbytes=A.nbytes+B.nbytes+(16 if method=='D-PhysicsID' else 0)
            basisbytes=0 if T is None else T.nbytes+(S.nbytes if method=='D-Balanced' else 0)
            metadata=dict(name=name,plant=file.stem,cost=costname,method=method,dimension=len(A),
                          fitted_scalar_parameters=parameters,full_teacher_parameters=3*n if method=='D-Balanced' else 0,
                          fit_cpu=fitcpu,fit_reused_across_costs=method!='D-Balanced',planning_cpu=plan,
                          teacher_fit_cpu=teacher_cpu if method=='D-Balanced' else 0,
                          model_array_bytes=modelbytes,basis_array_bytes=basisbytes,gain_bytes=K.nbytes,
                          persistent_numeric_bytes=modelbytes+basisbytes+K.nbytes,
                          teacher_dense_bytes=teacherA.nbytes+teacherB.nbytes if method=='D-Balanced' else 0,
                          shared_training_array_bytes=common_bytes,observed_transitions=len(X),
                          lqr_solves=cfg['horizon'],fit_linear_solves=n//2 if method=='D-FullID' else (1 if method in ['D-LowFreq','D-POD'] else 0),
                          projection_multiply_adds_per_action=0 if S is None else int(S.size),
                          fit_details=info,source_tape_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                          artifact_sha256=hashlib.sha256((out/f'{name}.npz').read_bytes()).hexdigest())
            records.append(metadata)
    print(file.stem,'fits complete')
(out/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps({'model_cost_artifacts':len(records),'alias':'D-ReducedPrediction = D-LowFreq; no extra fit','truth_access':'not a learner argument'},indent=2))
