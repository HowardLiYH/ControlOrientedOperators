"""Prospective solver convergence gate, with every attempted value retained."""
import json
from pathlib import Path
import time
import numpy as np
from coo.fourier import operators,actuator,basis,initial_covariance,costs
from coo.fd_reference import evolve
from coo.lqr import solve_lqr,moment_cost

root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'configs/development.json').read_text())
out=root/'results/D2/reference_verification.json'
if out.exists(): raise SystemExit('Refusing to overwrite a previous verification; archive explicitly')
start=time.process_time(); rows=[]; failures=[]
q=np.array([.8,-.2,.3,.1,-.15,.05,.1,-.03])
for c,nu in [(.5,.02),(-1.5,.1)]:
    A,B=operators(c,nu,4,.2); target=A@q+B[:,0]*.7; errors=[]
    for grid in cfg['fd_grids']:
        y,nfev=evolve(c,nu,q,actuator(4),.7,.2,grid)
        expected=basis(4,grid)@target
        err=float(np.linalg.norm(y-expected)/np.linalg.norm(expected)); errors.append(err)
        rows.append(dict(kind='finite_difference',c=c,nu=nu,grid=grid,relative_error=err,nfev=nfev))
    y2,_=evolve(c,nu,q,actuator(4),.7,.2,grid,rtol=1e-12,atol=1e-14)
    time_error=float(np.linalg.norm(y2-y)/np.linalg.norm(y2))
    rows.append(dict(kind='time_refinement',c=c,nu=nu,grid=grid,relative_error=time_error))
    if errors[-2]/errors[-1]<3 or errors[-1]>.002 or time_error>1e-8:
        failures.append(f'MOL convergence c={c},nu={nu}')
    np.savez_compressed(root/f'results/D2/fd_field_{c}_{nu}.npz',xi=2*np.pi*np.arange(grid)/grid,reference=expected,mol=y,initial=basis(4,grid)@q)
for c,nu in cfg['plants']:
    for name in cfg['costs']:
        cc=[]
        for pairs in [16,32,64]:
            A,B=operators(c,nu,pairs,cfg['dt']); Q,R,Qf=costs(pairs,cfg['dt'],name)
            t=time.process_time(); K,P,_=solve_lqr(A,B,Q,R,Qf,cfg['horizon'])
            elapsed=time.process_time()-t
            value=float(np.trace(P[0]@initial_covariance(pairs))); cc.append(value)
            rows.append(dict(kind='spectral_cost',c=c,nu=nu,cost=name,pairs=pairs,value=value,planning_cpu=elapsed))
        err=(cc[-1]-cc[0])/cc[-1]
        # Exact omitted-tail expectation, j>16, because actuator and ell stop at 8.
        j=np.arange(17,100001,dtype=float)
        r=np.exp(-2*nu*j*j*cfg['dt'])
        tail=float(np.sum(2/(1+j*j)*(cfg['dt']*(1-r**cfg['horizon'])/(1-r)+r**cfg['horizon'])))
        # remaining j>100000 initial-stage tail bounded by integral 2*dt/100000
        tail_upper=tail+2*cfg['dt']/100000/(1-np.exp(-2*nu*100000**2*cfg['dt']))
        rows.append(dict(kind='tail',c=c,nu=nu,cost=name,relative_M16_M64=float(err),
                         expected_infinite_cost_tail_lower=tail,expected_infinite_cost_tail_upper=tail_upper,
                         relative_infinite_tail_bound=tail_upper/cc[0],
                         initial_L2_energy_tail_16_to_32=float(2*np.sum(1/(1+np.arange(17,33)**2)))))
        if err>cfg['tolerances']['reference_cost_relative'] or tail_upper/cc[0]>.01:
            failures.append(f'full cost tail c={c},nu={nu},cost={name}')
result=dict(status='PASS' if not failures else 'FAIL',failures=failures,rows=rows,cpu_seconds=time.process_time()-start,
            note='Numerical verification, not independent validation; four fixed design points; no fitting performed')
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
if failures: raise SystemExit(1)
