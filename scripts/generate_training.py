"""Evaluator-only generation of the frozen training tapes; no reporting data."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from coo.fourier import ReferencePlant,initial_covariance

root=Path(__file__).resolve().parents[1]; out=root/'results/D2/training'; out.mkdir(exist_ok=True)
cfg=json.loads((root/'configs/development.json').read_text())
verification=json.loads((root/'results/D2/reference_verification.json').read_text())
preflight=json.loads((root/'results/D2/preflight.json').read_text())
if verification['status']!='PASS' or preflight['status']!='PASS': raise SystemExit('Gate not passed')
if list(out.glob('*.npz')): raise SystemExit('Refusing to overwrite tapes')
manifest=[]
for i,((c,nu),seed) in enumerate(zip(cfg['plants'],cfg['development_seeds'])):
    plant=ReferencePlant.build(c,nu,cfg['pairs'],cfg['dt'])
    reset_rng=np.random.default_rng(np.random.SeedSequence([seed,1]))
    action_rng=np.random.default_rng(np.random.SeedSequence([seed,2]))
    sd=np.sqrt(np.diag(initial_covariance(cfg['pairs'])))
    xs,us,ys,segments=[],[],[],[]
    for s in range(cfg['segments']):
        x=reset_rng.normal(size=2*cfg['pairs'])*sd
        for t in range(cfg['segment_steps']):
            u=action_rng.uniform(-1,1); y=plant.step(x,u)
            xs.append(x.copy()); us.append([u]); ys.append(y.copy()); segments.append(s); x=y
    path=out/f'plant{i}.npz'
    np.savez_compressed(path,X=np.array(xs),U=np.array(us),Y=np.array(ys),segment=np.array(segments))
    manifest.append(dict(plant=i,seed=seed,transitions=len(xs),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         numeric_data_bytes=np.array(xs).nbytes+np.array(us).nbytes+np.array(ys).nbytes,
                         segment_metadata_bytes=np.array(segments).nbytes,full_reference_steps=len(xs)))
# This separate config deliberately omits true coefficients and evaluation starts.
learner={k:v for k,v in cfg.items() if k in ['dt','horizon','rank','costs','physics_bounds','physics_start','physics_max_residual_calls','ols_rcond','balanced_gramian_rtol']}
(out/'learner_config.json').write_text(json.dumps(learner,indent=2)+'\n')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
