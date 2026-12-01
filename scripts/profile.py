"""Representative pre-fit workload; fixed engineering fixture, not a study plant."""
import json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info
from coo.fourier import operators,costs
from coo.lqr import solve_lqr
from coo.reduction import balanced

root=Path(__file__).resolve().parents[1]
A,B=operators(1.,.06,16,.05); Q,R,Qf=costs(16,.05,'energy')
rng=np.random.default_rng(410100); X=rng.normal(size=(200,33)); Y=rng.normal(size=(200,32))
start=time.process_time()
for _ in range(20):
    solve_lqr(A,B,Q,R,Qf,30)
    np.linalg.lstsq(X,Y,rcond=1e-12)
    balanced(A,B,Q,8)
elapsed=time.process_time()-start
used=sum(json.loads(s)['cpu_seconds'] for s in (root/'results/D2/resource_ledger.jsonl').read_text().splitlines())
# 1000 equivalent units, at least 120 s for all remaining science. Includes
# optimizer residual calls, fit/eval/analysis, independent tests and rerun allowance.
projected=max(120.,elapsed/20*1000)
record=dict(fixture_cpu=elapsed,repetitions=20,unit_cpu=elapsed/20,projected_remaining_cpu=projected,
            prior_charged_cpu=used,gate_lhs=used+elapsed+2*projected+300,cap=1800,
            threadpools=threadpool_info(),scratch_conservative_bytes=32*1024**2,
            status='PASS' if used+elapsed+2*projected+300<=1800 else 'BLOCKED')
(root/'results/D2/preflight.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
if record['status']!='PASS' or any(t['num_threads']!=1 for t in record['threadpools']): raise SystemExit(1)
