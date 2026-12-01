"""Build figures/tables from saved artifacts only. No method selection or fitting."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1];out=root/'results/D2';fig=out/'figures';fig.mkdir(exist_ok=True)
rows=json.loads((out/'summary.json').read_text())['rows']
fits=json.loads((out/'fits/manifest.json').read_text())
verification=json.loads((out/'reference_verification.json').read_text())['rows']
external=json.loads((out/'external/summary.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
methods=['D-PhysicsID','D-FullID','D-LowFreq','D-POD','D-Balanced']
colors=dict(zip(methods,['#24726d','#9b7a32','#3f77ab','#c56e45','#8854a0']))
def save(name,f):
    f.savefig(fig/f'{name}.png',bbox_inches='tight');f.savefig(fig/f'{name}.pdf',bbox_inches='tight');plt.close(f)

f,ax=plt.subplots(1,2,figsize=(11,4))
j=np.arange(1,17)
for nu in [.02,.1]: ax[0].plot(j,np.exp(-nu*j*j*.05),'o-',label=f'nu={nu}')
for c in [.5,1.5]:ax[1].plot(j,-c*j*.05,'o-',label=f'c={c}')
ax[0].set(xlabel='Fourier pair j',ylabel='Amplitude factor',title='Analytic one-step damping')
ax[1].set(xlabel='Fourier pair j',ylabel='Phase shift (radians)',title='Analytic one-step complex phase')
for a in ax:a.legend();a.grid(alpha=.2)
save('01_modal_damping_phase',f)

f,ax=plt.subplots(1,2,figsize=(11,4))
for c in [.5,-1.5]:
    v=[r for r in verification if r['kind']=='finite_difference' and r['c']==c]
    ax[0].loglog([r['grid'] for r in v],[r['relative_error'] for r in v],'o-',label=f'c={c}, nu={v[0]["nu"]}')
data=np.load(out/'fd_field_-1.5_0.1.npz')
ax[1].plot(data['xi'],data['initial'],label='initial field',alpha=.5)
ax[1].plot(data['xi'],data['reference'],label='spectral t=0.2')
ax[1].plot(data['xi'][::16],data['mol'][::16],'.',label='MOL, grid 512')
ax[0].set(xlabel='Periodic grid size',ylabel='Relative L2 field error',title='Independent MOL convergence')
ax[1].set(xlabel='xi',ylabel='Field amplitude',title='Verification field; not external validation')
for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
save('02_reference_convergence_fields',f)

f,ax=plt.subplots(1,2,figsize=(12,4))
labels=[f'{p}/{cost}' for p in range(4) for cost in ['energy','spatial']]
x=np.arange(8)
for k,m in enumerate(methods):
    rr=[r for r in rows if r['method']==m]
    ax[0].plot(x,[100*r['normalized_excess'] for r in rr],'o-',label=m,color=colors[m])
    ax[1].scatter([r['dimension']+(k-2)*.15 for r in rr],[r['expected_cost'] for r in rr],label=m,color=colors[m],s=28)
ax[0].set(xticks=x,xticklabels=labels,ylabel='Excess over oracle (%)',title='All eight fixed plant/cost cases')
ax[0].tick_params(axis='x',rotation=35)
ax[1].set(xlabel='State dimension (jitter for visibility)',ylabel='True expected cost',title='One reduced rank; not a rank frontier',xticks=[8,32])
ax[0].legend(fontsize=8);ax[1].legend(fontsize=8)
f.suptitle('Development evidence: no population inference; 5% headroom preference exceeds plotted range')
save('03_true_cost_and_dimension',f)

f,ax=plt.subplots(1,2,figsize=(11,4))
for m in methods:
    rr=[r for r in rows if r['method']==m]
    ax[0].scatter([1e3*r['planning_cpu'] for r in rr],[100*r['normalized_excess'] for r in rr],label=m,color=colors[m])
    ax[1].scatter([r['dimension'] for r in rr],[r['expected_effort'] for r in rr],label=m,color=colors[m])
ax[0].set(xlabel='Measured synthesis CPU (milliseconds)',ylabel='Excess over oracle (%)',title='Small absolute planning costs')
ax[1].set(xlabel='State dimension',ylabel='Expected effort, dt * sum(u^2)',title='Actual full-plant control effort',xticks=[8,32])
ax[0].legend(fontsize=8);ax[1].legend(fontsize=8)
save('04_compute_and_effort',f)

f,ax=plt.subplots(1,2,figsize=(11,4))
model=np.load(out/'fits/plant0_energy_D-FullID.npz')
X=np.load(out/'training/plant0.npz')['X']
for name,values in [('training energy',np.mean(X*X,axis=0)),('reachability diagonal',np.diag(model['Wc_diagnostic'])),('cost Gramian diagonal',np.diag(model['Wo_diagnostic']))]:
    pair=values.reshape(-1,2).sum(axis=1)
    ax[0].semilogy(j,np.maximum(pair,1e-18),'o-',label=name)
ax[0].set(xlabel='Fourier pair j',ylabel='Unnormalized diagnostic value',title='Fitted-model diagnostics, plant 0 / energy')
ax[0].legend(fontsize=8)
for m in ['D-LowFreq','D-POD','D-Balanced']:
    rr=[r for r in rows if r['method']==m]
    ax[1].scatter([r['one_step_relative_squared_error'] for r in rr],[100*r['normalized_excess'] for r in rr],label=m,color=colors[m])
ax[1].set(xlabel='Held-out field one-step squared relative error',ylabel='Excess over oracle (%)',title='Prediction error is not control cost')
ax[1].legend(fontsize=8)
save('05_geometry_prediction_diagnostics',f)

if external['status']=='COMPLETE_DEVELOPMENT_INTERFACE_CHECK':
    traces=np.load(out/'external/traces.npz');f,ax=plt.subplots(1,2,figsize=(11,4))
    for m in ['FullTrue','FullID','POD8','Zero']:
        ax[0].plot(np.arange(31)*.1,np.linalg.norm(traces[f'0_{m}_states'],axis=1),label=m)
        vals=[r['cost'] for r in external['rows'] if r['method']==m]
        ax[1].plot(np.arange(4),vals,'o-',label=m)
    ax[0].set(xlabel='Time',ylabel='Grid-state Euclidean norm',title='Native ControlGym: development reset 0')
    ax[1].set(xlabel='Development reset',ylabel='Native stage-cost sum',title='All external development resets',yscale='log')
    for a in ax:a.legend(fontsize=8)
    save('06_external_development',f)

lines=['# Baseline feasibility — development only','',
'All costs below are evaluated on the true full 32-state plant. Four fixed design',
'points and two fixed costs are not independent random population replications.',
'No candidate, tuning sweep or confirmatory experiment was run.','',
'| Plant (c,nu) | Cost | Oracle / PhysicsID | FullID | LowFreq | POD | Balanced | Zero |',
'|---|---|---:|---:|---:|---:|---:|---:|']
for p in range(4):
 for cost in ['energy','spatial']:
    rr={r['method']:r for r in rows if r['plant']==p and r['cost']==cost}; r=rr['D-FullTrue']
    vals=[rr[m]['expected_cost'] for m in ['D-FullTrue','D-FullID','D-LowFreq','D-POD','D-Balanced','D-Zero']]
    lines.append(f"| ({r['c']},{r['nu']}) | {cost} | "+' | '.join(f'{v:.12f}' for v in vals)+' |')
lines+=['','PhysicsID matches the displayed oracle values to numerical precision; all',
'unrounded values, including negative roundoff excesses, remain in summary.json.',
'D-ReducedPrediction is exactly D-LowFreq, so it is not independent evidence.','',
'| Method | Worst normalized excess | Fit CPU range (ms) | Planning CPU range (ms) | Actual model+basis+gains (bytes) |',
'|---|---:|---:|---:|---:|']
for m in methods:
 rr=[r for r in rows if r['method']==m];ff=[r for r in fits if r['method']==m]
 lines.append(f"| {m} | {max(r['normalized_excess'] for r in rr):.10g} | {min(r['fit_cpu'] for r in ff)*1e3:.3f}–{max(r['fit_cpu'] for r in ff)*1e3:.3f} | {min(r['planning_cpu'] for r in rr)*1e3:.3f}–{max(r['planning_cpu'] for r in rr)*1e3:.3f} | {ff[0]['persistent_numeric_bytes']} |")
lines+=['','Balanced fit CPU excludes its separately counted FullID teacher; see the fit',
'manifest for per-case teacher CPU and storage. Fit work shared across the two',
'costs is charged once in the process ledger, not twice from duplicated metadata.',
'Synthesis timings are single small solves on this machine, with substantial',
'interpreter/measurement overhead; they are not a portable speedup benchmark.','',
'## Interpretation','',
'Positive: exact dynamics, identification, reduction and lifted evaluation are',
'numerically feasible. Control helps substantially relative to zero input.',
'Mixed: POD has optimal training energy projection but slightly worse control',
'than spectral/balanced methods here; prediction and cost rankings differ.',
'Negative for the research premise: PhysicsID and FullID are effectively oracle,',
'all classical reduced methods fall well inside .05 excess, and full planning',
'is below one millisecond. No application-specific reduction necessity survives.','',
'No D3/D4 proposal is prepared because the specified prerequisite did not survive.',
'The broad claim that control relevance can differ from energy is not disproved;',
'the need for a new method on this contract is not supported.','',
'## Numerical resolution','',
'Central-difference MOL uses an independent DOP853 integration. Finest errors:',
str([r['relative_error'] for r in verification if r['kind']=='finite_difference' and r['grid']==512])+'.',
'Maximum M16-to-M64 expected-cost change: '+f"{max(r['relative_M16_M64'] for r in verification if r['kind']=='tail'):.8g}"+'.',
'Maximum infinite omitted-tail bound relative to J16: '+f"{max(r['relative_infinite_tail_bound'] for r in verification if r['kind']=='tail'):.8g}"+'.',
'The initial field tail is nonzero; the report makes a cost-resolution claim',
'under the declared law, not uniform field accuracy or an arbitrary-PDE theorem.','',
'## External development','',
'Native ControlGym CDR: different domain, mean/reaction, eight discrete kick',
'actuators and native grid-sum stage costs; no terminal cost. FullID matches',
'FullTrue across four native resets. POD8 has a modest remaining gap, but',
'full identification/planning are still cheap. No new method has been tested.','',
'| Reset | FullTrue | FullID | POD8 | Zero | POD normalized excess |',
'|---|---:|---:|---:|---:|---:|']
for e in range(4):
 rr={r['method']:r['cost'] for r in external['rows'] if r['reset']==e}
 lines.append(f"| {e} | "+' | '.join(f"{rr[m]:.12f}" for m in ['FullTrue','FullID','POD8','Zero'])+f" | {(rr['POD8']-rr['FullTrue'])/rr['FullTrue']:.8g} |")
lines+=['','This checks an independently maintained implementation, not generalization',
'of a candidate or official leaderboard performance. Noise-free full-state',
'access and one external parameter setting limit the conclusion.','',
'## Artifacts','',
'Raw units: results/D2/raw.csv; full trajectories/actions: trajectories.npz;',
'exact expected outcomes: baseline_summary.csv and summary.json; fitted models',
'and their parameter-call traces: fits/; external raw/native traces: external/.',
'All figures are generated by scripts/analyze.py from these artifacts or',
'explicitly labeled analytic formulas. No favorable run was selected.']
(root/'research/baseline_feasibility.md').write_text('\n'.join(lines)+'\n')
print('Wrote six PNG/PDF figure pairs and complete baseline feasibility tables.')
