"""Independent reconstruction of recorded development outcomes and resources."""
import csv,hashlib,json
from pathlib import Path
import unittest
import numpy as np
from numpy.testing import assert_allclose
from coo.fourier import operators,costs,initial_covariance
from coo.lqr import moment_cost

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/D2'

@unittest.skipUnless((OUT/'summary.json').exists(),'Post-run artifact audit')
class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary=json.loads((OUT/'summary.json').read_text())['rows']
        cls.cfg=json.loads((ROOT/'configs/development.json').read_text())

    def test_complete_matrix_and_alias(self):
        self.assertEqual(len(self.summary),64)
        for p in range(4):
            for name in ['energy','spatial']:
                rows={r['method']:r for r in self.summary if r['plant']==p and r['cost']==name}
                self.assertEqual(set(rows),set(self.cfg['methods']))
                self.assertEqual(rows['D-LowFreq']['expected_cost'],rows['D-ReducedPrediction']['expected_cost'])

    def test_every_raw_trajectory_and_cost(self):
        traces=np.load(OUT/'trajectories.npz')
        with (OUT/'raw.csv').open() as f:
            raw=list(csv.DictReader(f))
        self.assertEqual(len(raw),4096)
        for row in self.summary:
            p,name,method=row['plant'],row['cost'],row['method']
            A,B=operators(*self.cfg['plants'][p],16,.05);Q,R,Qf=costs(16,.05,name)
            states=traces[f'p{p}_{name}_{method}_states'];actions=traces[f'p{p}_{name}_{method}_actions']
            assert_allclose(states[1:],states[:-1]@A.T+actions@B.T,rtol=1e-12,atol=1e-12)
            assert_allclose(states[0],np.load(OUT/f'heldout_starts_plant{p}.npy'),atol=0,rtol=0)
            values=np.einsum('tbi,ij,tbj->b',states[:-1],Q,states[:-1])+np.einsum('tbi,ij,tbj->b',actions,R,actions)+np.einsum('bi,ij,bj->b',states[-1],Qf,states[-1])
            relevant=[float(r['cost_value']) for r in raw if int(r['plant'])==p and r['cost']==name and r['method']==method]
            assert_allclose(values,relevant,rtol=1e-12,atol=1e-12)

    def test_actual_parameter_and_model_recovery(self):
        manifest=json.loads((OUT/'fits/manifest.json').read_text())
        for r in manifest:
            if r['method'] not in ['D-PhysicsID','D-FullID']: continue
            p=int(r['plant'].replace('plant',''));A,B=operators(*self.cfg['plants'][p],16,.05)
            model=np.load(OUT/f"fits/{r['name']}.npz")
            assert_allclose(model['A'],A,atol=1e-10,rtol=1e-10)
            assert_allclose(model['B'],B,atol=1e-10,rtol=1e-10)
            if r['method']=='D-PhysicsID':
                assert_allclose(model['theta'],self.cfg['plants'][p],atol=1e-10)
                self.assertLessEqual(r['fit_details']['actual_residual_calls'],100)

    def test_bytes_hashes_rank_and_controller_lifts(self):
        manifest=json.loads((OUT/'fits/manifest.json').read_text())
        for r in manifest:
            path=OUT/f"fits/{r['name']}.npz";m=np.load(path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),r['artifact_sha256'])
            keys=[k for k in m if k not in ['Wc_diagnostic','Wo_diagnostic']]
            self.assertEqual(sum(m[k].nbytes for k in keys),r['persistent_numeric_bytes'])
            if r['method']=='D-Balanced':
                assert_allclose(m['S']@m['T'],np.eye(8),atol=1e-9)
                self.assertLess(r['fit_details']['reachability_residual'],1e-9)
            if r['method']=='D-FullID':
                self.assertTrue(all(x['rank']==3 for x in r['fit_details']['block_fits']))

    def test_high_resolution_lifted_cost_additive_tail(self):
        # Every deployed feedback is extended with zero gain on unseen modes.
        for r in self.summary:
            if r['method'] in ['D-FullTrue','D-Zero','D-ReducedPrediction']: continue
            p=r['plant'];m=np.load(OUT/f"fits/plant{p}_{r['cost']}_{r['method']}.npz")
            S=m['S'] if 'S' in m else (m['T'].T if 'T' in m else None)
            K=m['K'] if S is None else m['K']@S
            Kh=np.pad(K,((0,0),(0,0),(0,32)))
            A,B=operators(*self.cfg['plants'][p],32,.05);Q,R,Qf=costs(32,.05,r['cost'])
            Jh=moment_cost(A,B,Kh,Q,R,Qf,initial_covariance(32))[0]
            nu=self.cfg['plants'][p][1];j=np.arange(17,33);rr=np.exp(-2*nu*j*j*.05)
            tail=np.sum(2/(1+j*j)*(.05*(1-rr**30)/(1-rr)+rr**30))
            self.assertAlmostEqual(Jh-r['expected_cost'],tail,places=10)

    def test_ledger_and_seed_domains(self):
        records=[json.loads(s) for s in (OUT/'resource_ledger.jsonl').read_text().splitlines()]
        total=0
        for r in records:
            total+=r['cpu_seconds'];self.assertAlmostEqual(total,r['charged_total'],places=7)
            if 'log' in r:
                self.assertEqual(hashlib.sha256((ROOT/r['log']).read_bytes()).hexdigest(),r['log_sha256'])
        self.assertLess(total,1800)
        self.assertEqual(self.cfg['development_seeds'],[410101,410102,410103,410104])
        learner=json.loads((OUT/'training/learner_config.json').read_text())
        self.assertNotIn('plants',learner);self.assertNotIn('development_seeds',learner)

    def test_external_raw_cost_and_model_tapes(self):
        path=OUT/'external/summary.json'
        if not path.exists(): self.skipTest('external not yet completed')
        report=json.loads(path.read_text())
        self.assertEqual(report['status'],'COMPLETE_DEVELOPMENT_INTERFACE_CHECK')
        trace=np.load(OUT/'external/traces.npz');model=np.load(OUT/'external/models.npz')
        for row in report['rows']:
            state=trace[f"{row['reset']}_{row['method']}_states"]
            action=trace[f"{row['reset']}_{row['method']}_actions"]
            cost=float(np.sum(state[:-1]**2)+np.sum(action**2))
            self.assertAlmostEqual(cost,row['cost'],places=10)
            assert_allclose(state[1:],state[:-1]@model['Aid'].T+action@model['Bid'].T,atol=1e-10)
        data=np.load(OUT/'external/training.npz')
        residual=data['X']@model['Aid'].T+data['U']@model['Bid'].T-data['Y']
        self.assertLess(np.linalg.norm(residual),1e-10)

if __name__=='__main__': unittest.main()
