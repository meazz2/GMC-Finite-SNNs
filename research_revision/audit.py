"""Independent integrity, arithmetic, and reporting checks for the revision."""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
from research_revision.data import ROOT,OUT,DATASETS,SEEDS,sha,dump,load

def run(final=False):
    checks={}
    old=ROOT/'results_jmlr/controlled'
    m=json.loads((old/'run_manifest.json').read_text())
    checks['controlled_table_hashes']=all(sha(old/n)==h for n,h in m['result_sha256'].items())
    grid=pd.read_csv(old/'grid_results.csv')
    assert len(grid)==216
    assert np.allclose(grid.bound_over_sd,grid.refined_bound/grid.gmc_sd)
    assert np.allclose(grid.error_over_sd,grid.w2_mean/grid.gmc_sd)
    assert np.all(grid.refined_bound<=grid.basic_bound+1e-9)
    checks['controlled_arithmetic']=True
    checks['controlled_range']=[float(grid.bound_over_sd.min()),float(grid.bound_over_sd.max())]
    checks['controlled_below_one']=int((grid.bound_over_sd<1).sum())
    checks['controlled_median_error_by_noise']={str(t):float(g.error_over_sd.median()) for t,g in grid.groupby('tau')}
    a=ROOT/'results_sharpness_averaging';manifest=json.loads((a/'manifest.json').read_text())
    checks['sharpness_table_hashes']=all(sha(a/n)==h for n,h in manifest['result_sha256'].items())
    d=pd.read_csv(a/'depth_results.csv')
    assert len(d)==216
    assert np.all(d.combined_analytic_upper<=d.refined+1e-10)
    checks['depth_analytic_improved']=int((d.combined_analytic_upper<d.refined*(1-1e-10)).sum())
    checks['depth_plugin_improved']=int((d.combined_plugin_estimate<d.refined*(1-1e-10)).sum())
    checks['depth_median_analytic_reduction']=float(np.median(1-d.combined_analytic_upper/d.refined))
    checks['depth_median_plugin_reduction']=float(np.median(1-d.combined_plugin_estimate/d.refined))
    reg=pd.DataFrame(json.loads((ROOT/'results_jmlr/regression/metrics.json').read_text()))
    grouped=reg.groupby(['dataset','training_seed','method']).scalar_w2.mean().reset_index()
    checks['regression']={}
    for (name,method),g in grouped.groupby(['dataset','method']):
        checks['regression'][name+'/'+method]=dict(mean=float(g.scalar_w2.mean()),sd=float(g.scalar_w2.std(ddof=1)))
    checks['deduplication']=[
       'Removed the rank-one ReLU scalar control: its scalar output law is identical to the rectified-Gaussian control.',
       'Removed the affine Gaussian simulation from the main results: exact affine closure already follows from the proved model and is an implementation sanity check.',
       'Removed the fixed-scale rectified-Gaussian mixture comparison, since the retained threshold family already characterizes that scalar law; kept folded-support and Gaussian-product counterexamples.',
       'Removed the old scalar allowance-only rate sweep: the retained high-resolution population-distance study directly evaluates the sharpness claim.',
       'Removed the favorable exact scalar switching experiment and its signature-only appendix; no adaptive algorithm is a paper contribution.',
       'Removed the redundant correlated averaging switching/fallback tables; width averaging and conditional covariance studies already establish the same sufficient-versus-necessary distinction.',
       'Replaced all inherited two-dataset image tables with one consistently scored five-dataset evaluation; no old timing is combined with new timing.',
       'Removed duplicate regression and switching figures; retained their distinct covariance and propagation conclusions in a compact table and controlled-network study.'
    ]
    checks['corrections']=[
       'One GMC moment path computes both basic and Bures allowances; verifies equality against the previous two-pass implementation before benchmarking.',
       'Reports mean construction budgets, not hard per-input deadlines; reports actual test timing and separate integration costs.',
       'Adds target-law reference, predictive probability error, calibration, contrast-logit fidelity, and sampling-resolution controls; distinguishes label quality from forward approximation.',
       'New classifier comparisons use common references and fixed validation-only choices across all five datasets.',
       'Three numerical seeds for a fixed scalar law are not described as independent architectures or independent datasets.'
    ]
    if final:
        p=json.loads((OUT/'protocol.json').read_text())
        checks['new_source_hashes']=all(sha(ROOT/n)==h for n,h in p['code'].items())
        assert checks['new_source_hashes']
        verify=pd.read_csv(OUT/'verification.csv')
        assert len(verify)==15 and verify[['mean_gap','covariance_gap','basic_gap']].to_numpy().max()<1e-8
        checks['one_pass_verification_maximum']=float(verify[['mean_gap','covariance_gap','basic_gap']].to_numpy().max())
        allrows=[]
        for name in DATASETS:
            for s in SEEDS:
                folder=OUT/'test'/f'{name}_{s}'
                complete=json.loads((folder/'complete.json').read_text())
                from research_revision.data import model_folder
                assert sha(model_folder(name,s)/'posterior.npz')==p['models'][f'{name}/{s}']['posterior_sha256']
                assert all(sha(folder/n)==h for n,h in complete['files'].items())
                f=pd.read_csv(folder/'metrics.csv')
                assert len(f)==5000 and f.groupby('family').size().eq(1000).all()
                assert f[f.fidelity].groupby('family').size().eq(100).all()
                assert f.groupby('family').source_index.nunique().eq(1000).all()
                allrows.append(f)
        t=pd.concat(allrows,ignore_index=True)
        checks['test_rows']=len(t);checks['test_law_hashes']=True
        checks['fidelity_rows']=int(t.fidelity.sum())
        for phase,count in [('stress',180),('stress_selected',180),('resolution',420),('timing_test',45)]:
            files=sorted((OUT/phase).glob('*.csv'));assert len(files)==15
            # Resolution: 5 families x3 counts +3 stochastic families x2 extra repeats, times20 inputs.
            expected=420 if phase=='resolution' else count
            assert all(len(pd.read_csv(f))==expected for f in files),(phase,expected)
            checks[phase+'_rows']=sum(len(pd.read_csv(f)) for f in files)
        chosen=json.loads((OUT/'selection.json').read_text())
        choices=pd.read_csv(OUT/'validation_selection.csv')
        assert len(choices[choices.selected])==25
        assert choices[choices.selected].eligible.all()
        checks['selection_eligible']=True
        # Every test point uses its saved per-dataset selection; no pointwise outcome tuning.
        assert all((t[(t.dataset==name)&(t.family==family)].config==cid).all() for name,x in chosen.items() for family,cid in x.items())
        checks['fixed_selection']=True
        followup=json.loads((OUT/'stress_selected_protocol.json').read_text())
        assert followup['source_sha256']==sha(ROOT/'research_revision/stress_selected.py')
        assert followup['selection_sha256']==sha(OUT/'selection.json')
        stress_selected=pd.concat([pd.read_csv(f) for f in (OUT/'stress_selected').glob('*.csv')])
        assert all((stress_selected[(stress_selected.dataset==name)&(stress_selected.family==family)].config==chosen[name][family]).all() for name in DATASETS for family in ('gmc','adams','rb'))
        checks['stress_followup_source_and_selection']=True
    assert checks['controlled_table_hashes'] and checks['sharpness_table_hashes']
    dump(OUT/('audit_final.json' if final else 'audit_inherited.json'),checks)
    print(json.dumps(checks,indent=2))
    return checks

if __name__=='__main__':
    import sys
    run('--final' in sys.argv)
