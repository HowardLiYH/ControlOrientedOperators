"""Inventory saved numeric arrays and provenance without refitting."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1];out=root/'results/D2'
fits=json.loads((out/'fits/manifest.json').read_text());records=[]
for path in sorted(out.rglob('*.npz')):
    with np.load(path) as d:
        arrays={k:dict(shape=list(d[k].shape),dtype=str(d[k].dtype),bytes=d[k].nbytes) for k in d.files}
    records.append(dict(path=str(path.relative_to(root)),archive_bytes=path.stat().st_size,
                        numeric_uncompressed_bytes=sum(a['bytes'] for a in arrays.values()),arrays=arrays))
inventory=dict(artifacts=records,
 model_deployment=[{k:r[k] for k in ['name','dimension','fitted_scalar_parameters','full_teacher_parameters','model_array_bytes','basis_array_bytes','gain_bytes','persistent_numeric_bytes','teacher_dense_bytes','shared_training_array_bytes','projection_multiply_adds_per_action']} for r in fits],
 shared_synthesis_prior_bytes=dict(actuator=32*8,Q=32*32*8,Qf=32*32*8,R=8,total=16648),
 one_plant_training_bytes=104000,one_plant_segment_metadata_bytes=1600,
 full_block_compact_parameter_bytes=96*8,physical_coefficient_bytes=2*8,
 actual_physics_expanded_model_plus_gain_bytes=16144,
 research_state_note='Saved tapes/diagnostics/trajectories are research evidence, not free online learner memory. Offline fits load complete tapes, counted separately; no online adaptation is implemented.',
 scratch_note='Internal numerical processes including evaluation/figures had measured RSS below 128 MiB, so their numeric scratch necessarily fits that bound. External process includes Torch/Matplotlib imports; array inventory bounds planned scientific scratch below 16 MiB, but allocator-level external scratch was not separately instrumented. Process RSS remains below 2 GiB.',
 planning_calls=dict(internal_fitted=40,internal_oracle=8,reference_refinement=24,external_preflight_oracle=1,external_fitted=2,
                    horizon=30,fixture_calls='see tests and profile source; all CPU is charged'),
 transition_counts=dict(internal_training=800,internal_rollout_evaluation=4096*30,
                        internal_rollout_prediction=64*4*2*7*10,
                        external_training=200,external_evaluation=480,external_interface_steps=1),
 no_gpu_or_cloud_spending=True)
(out/'resource_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
print(json.dumps({'artifacts':len(records),'archive_bytes':sum(x['archive_bytes'] for x in records),
                  'numeric_bytes_in_archives':sum(x['numeric_uncompressed_bytes'] for x in records)},indent=2))
