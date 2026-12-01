"""Pinned native ControlGym development-only interface/baseline check."""
import csv,hashlib,json,sys,time,traceback
from pathlib import Path
import numpy as np
from coo.identification import ols
from coo.reduction import pod
from coo.lqr import solve_lqr

root=Path(__file__).resolve().parents[1]; out=root/'results/D2/external'; out.mkdir(exist_ok=True)
cfg=json.loads((root/'configs/development.json').read_text())['external']
if (out/'summary.json').exists(): raise SystemExit('Refusing to overwrite external pilot')
sys.path.insert(0,str(root/'.cache/controlgym'))
try:
    import controlgym
except Exception as exc:
    (out/'summary.json').write_text(json.dumps(dict(status='BLOCKED',reason=str(exc),traceback=traceback.format_exc()),indent=2))
    raise

def make():
    return controlgym.make('convection_diffusion_reaction',n_steps=cfg['horizon'],
               n_state=cfg['n_state'],n_observation=cfg['n_observation'],n_action=cfg['n_action'],
               sample_time=cfg['sample_time'],process_noise_cov=0.,sensor_noise_cov=0.,seed=cfg['seed'])

# All setup/verification occurs before external baseline fitting.
t=time.process_time(); env=make(); obs,info=env.reset(seed=410191); x=info['state'].copy()
u=np.linspace(-.2,.2,env.n_action); obs2,reward,terminated,truncated,info2=env.step(u)
transition_error=float(np.linalg.norm(info2['state']-(env.A@x+env.B2@u)))
reward_error=abs(reward+float(x@env.Q@x+u@env.R@u))
lag_error=float(np.linalg.norm(obs2-env.C@x))
Qf=np.zeros((env.n_state,env.n_state)); H=cfg['horizon']
Ktrue,_,_=solve_lqr(env.A,env.B2,env.Q,env.R,Qf,H)
profile_cpu=time.process_time()-t
charged=sum(json.loads(s)['cpu_seconds'] for s in (root/'results/D2/resource_ledger.jsonl').read_text().splitlines())
projected=max(30.,profile_cpu*500)
if charged+time.process_time()+2*projected+300>1800:
    raise RuntimeError('external preflight CPU gate failed')
assert transition_error<1e-10 and reward_error<1e-10 and lag_error<1e-10
assert np.allclose(env.C,np.eye(env.n_state))
obsA,infA=env.reset(seed=410191); obsB,infB=env.reset(seed=410191)
assert np.array_equal(obsA,obsB)
# Modal check includes growing mean and a resolved sine/cosine pair.
xi=env.domain_coordinates
mode=np.cos(2*np.pi*xi/env.domain_length)
expected=np.exp((env.reaction_constant-env.diffusivity_constant*(2*np.pi/env.domain_length)**2)*env.sample_time)*np.cos(2*np.pi*xi/env.domain_length-env.convective_velocity*(2*np.pi/env.domain_length)*env.sample_time)
mode_error=float(np.linalg.norm(env.A@mode-expected)/np.linalg.norm(expected))
assert mode_error<1e-9

rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],2]))
X,U,Y=[],[],[]
for s in range(cfg['train_segments']):
    _,info=env.reset(seed=cfg['seed']+s); state=info['state'].copy()
    for _ in range(cfg['train_steps']):
        action=rng.uniform(-1,1,env.n_action)
        _,_,term,trunc,info=env.step(action)
        if trunc: raise RuntimeError('native training truncated')
        nxt=info['state'].copy();X.append(state);U.append(action.copy());Y.append(nxt);state=nxt
X,U,Y=map(np.asarray,(X,U,Y))
np.savez_compressed(out/'training.npz',X=X,U=U,Y=Y)
# Learners take only the tapes. No env object / A / B is passed.
t=time.process_time(); Aid,Bid,full_info=ols(X,U,Y); full_fit=time.process_time()-t
t=time.process_time(); V,sv=pod(X,8); Ar,Br,red_info=ols(X@V,U,Y@V);pod_fit=time.process_time()-t
t=time.process_time(); Kfull,_,_=solve_lqr(Aid,Bid,env.Q,env.R,Qf,H);full_plan=time.process_time()-t
t=time.process_time(); Ksmall,_,_=solve_lqr(Ar,Br,V.T@env.Q@V,env.R,V.T@Qf@V,H);pod_plan=time.process_time()-t
gains={'FullTrue':Ktrue,'FullID':Kfull,'POD8':Ksmall@V.T,'Zero':np.zeros_like(Ktrue)}
raw=[];traces={}
for e in range(cfg['eval_resets']):
    eval_seed=410291+e  # development-only, never the reserved 412xxx domain
    for method,gain in gains.items():
        _,info=env.reset(seed=eval_seed);state=info['state'].copy();total=0.;effort=0.;states=[state.copy()];actions=[]
        for h in range(H):
            u=gain[h]@state
            _,reward,term,trunc,info=env.step(u);total-=reward;effort+=float(u@u)
            if trunc: raise RuntimeError('native evaluation truncated')
            if term != (h==H-1): raise RuntimeError('termination contract mismatch')
            state=info['state'].copy();states.append(state);actions.append(u)
        raw.append(dict(reset=e,seed=eval_seed,method=method,cost=total,effort=effort))
        traces[f'{e}_{method}_states']=np.array(states);traces[f'{e}_{method}_actions']=np.array(actions)
np.savez_compressed(out/'models.npz',Aid=Aid,Bid=Bid,V=V,Ar=Ar,Br=Br,Kfull=Kfull,Ksmall=Ksmall)
np.savez_compressed(out/'traces.npz',**traces)
with (out/'raw.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
result=dict(status='COMPLETE_DEVELOPMENT_INTERFACE_CHECK',source_commit=cfg['commit'],rows=raw,
            environment=dict(n_state=env.n_state,n_action=env.n_action,n_observation=env.n_observation,
              c=env.convective_velocity,nu=env.diffusivity_constant,reaction=env.reaction_constant,dt=env.sample_time,
              state_spectral_radius=float(max(abs(np.linalg.eigvals(env.A)))),input_type='native discrete additive kick, B2=control_sup',
              observations='step returns old observation; new full state in info[state]',Q='I',R='I',Qf='zero',
              boundary='periodic FFT',cost_units='native grid sum, no dx or dt multiplier'),
            verification=dict(transition_residual=transition_error,reward_residual=reward_error,
              old_observation_residual=lag_error,modal_relative_error=mode_error,reset_determinism=True),
            profile_cpu=profile_cpu,projected_remaining=projected,
            full_model_fit=full_info,pod_fit=red_info,
            full_A_relative_error=float(np.linalg.norm(Aid-env.A)/np.linalg.norm(env.A)),
            full_B_relative_error=float(np.linalg.norm(Bid-env.B2)/np.linalg.norm(env.B2)),
            full_fit_cpu=full_fit,pod_fit_cpu=pod_fit,full_planning_cpu=full_plan,pod_planning_cpu=pod_plan,
            full_model_parameters=Aid.size+Bid.size,full_model_and_gain_bytes=Aid.nbytes+Bid.nbytes+Kfull.nbytes,
            pod_model_basis_gain_bytes=Ar.nbytes+Br.nbytes+V.nbytes+Ksmall.nbytes,
            data_bytes=X.nbytes+U.nbytes+Y.nbytes,training_steps=len(X),evaluation_steps=H*len(raw),
            note='Custom noise-free full-state development check, not official benchmark scoring or independent confirmation.')
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
