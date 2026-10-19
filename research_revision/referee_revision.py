"""Auditable post-processing for the 19 October 2026 referee revision."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from research_revision.data import ROOT,OUT,DATASETS,SEEDS,sha,dump
from research_revision.experiment import protocol

VERSION='1.1.0'
DEST=OUT/'referee_revision'

def predictive_diagnostics(probabilities,labels,bound):
    p=np.asarray(probabilities,dtype=float);y=np.asarray(labels,dtype=int);b=np.asarray(bound,dtype=float)
    assert p.ndim==2 and len(p)==len(y)==len(b)
    assert np.isfinite(p).all() and np.isfinite(b).all() and np.all(b>=0)
    assert np.all(p>=0) and np.allclose(p.sum(axis=1),1,atol=1e-12)
    ordered=np.sort(p,axis=1);margin=ordered[:,-1]-ordered[:,-2]
    delta=b/(2*np.sqrt(2));py=p[np.arange(len(y)),y]
    finite=py>delta
    upper=np.full(len(b),np.nan)
    upper[finite]=-np.log1p(-delta[finite]/py[finite])
    decision=margin>2*delta
    assert not np.any(decision&(b>=np.sqrt(2)))
    assert not np.any(finite&(delta>=1))
    return pd.DataFrame(dict(refined=b,delta=delta,margin=margin,label_probability=py,
      decision_qualifies=decision,nll_finite=finite,nll_upper=upper,
      necessary_decision_condition=b<np.sqrt(2),probability_nonvacuous=delta<1))

def analytical_checks():
    a=predictive_diagnostics([[.75,.25],[.5,.5]],[0,1],[0,0])
    assert a.decision_qualifies.tolist()==[True,False] and a.nll_finite.all() and np.all(a.nll_upper==0)
    a=predictive_diagnostics([[1.,0.],[.75,.25]],[0,1],[np.sqrt(2),1])
    assert not a.decision_qualifies.any() and a.nll_finite.tolist()==[True,False]

def run():
    analytical_checks();p=protocol();DEST.mkdir(exist_ok=True)
    inputs={};diagnostics=[]
    for name in DATASETS:
        for s in SEEDS:
            folder=OUT/'test'/f'{name}_{s}'
            for filename in ('probabilities.npz','bounds.csv'):
                path=folder/filename;inputs[str(path.relative_to(ROOT)).replace('\\','/')]=sha(path)
            b=pd.read_csv(folder/'bounds.csv').sort_values('position')
            assert np.array_equal(b.position,np.arange(1000))
            with np.load(folder/'probabilities.npz') as a:
                d=predictive_diagnostics(a['gmc'],a['labels'],b.refined)
            d.insert(0,'position',np.arange(1000));d.insert(0,'seed',s);d.insert(0,'dataset',name)
            diagnostics.append(d)
    all_inputs=pd.concat(diagnostics,ignore_index=True);assert len(all_inputs)==15000
    all_inputs.to_csv(DEST/'predictive_per_input.csv',index=False)
    summaries=[];seed_rows=[]
    for (name,s),g in all_inputs.groupby(['dataset','seed']):
        seed_rows.append(dict(dataset=name,seed=s,inputs=len(g),decision_count=int(g.decision_qualifies.sum()),
          decision_percent=100*g.decision_qualifies.mean(),nll_count=int(g.nll_finite.sum()),nll_percent=100*g.nll_finite.mean(),
          mean_delta=g.delta.mean(),median_delta=g.delta.median(),q90_delta=g.delta.quantile(.9),
          median_finite_nll=g.loc[g.nll_finite,'nll_upper'].median()))
    pd.DataFrame(seed_rows).to_csv(DEST/'predictive_per_seed.csv',index=False)
    for name,g in all_inputs.groupby('dataset'):
        summaries.append(dict(dataset=name,inputs=len(g),decision_count=int(g.decision_qualifies.sum()),
          decision_percent=100*g.decision_qualifies.mean(),nll_count=int(g.nll_finite.sum()),nll_percent=100*g.nll_finite.mean(),
          mean_delta=g.delta.mean(),median_delta=g.delta.median(),q90_delta=g.delta.quantile(.9),
          median_finite_nll=g.loc[g.nll_finite,'nll_upper'].median(),
          necessary_decision_percent=100*g.necessary_decision_condition.mean(),nonvacuous_probability_percent=100*g.probability_nonvacuous.mean()))
    summary=pd.DataFrame(summaries);summary.to_csv(DEST/'predictive_summary.csv',index=False)
    validation=[];timing=[]
    for name in DATASETS:
        for s in SEEDS:
            for dirname,collection in [('validation',validation),('timing_validation',timing)]:
                path=OUT/dirname/f'{name}_{s}.csv';inputs[str(path.relative_to(ROOT)).replace('\\','/')]=sha(path)
                collection.append(pd.read_csv(path))
    validation=pd.concat(validation,ignore_index=True);timing=pd.concat(timing,ignore_index=True)
    assert len(validation)==10350 and len(timing)==3105
    vseed=validation.groupby(['dataset','family','config','seed']).raw_sw2.mean()
    tseed=timing.groupby(['dataset','family','config','seed']).construction_ms.mean()
    grid=vseed.groupby(level=[0,1,2]).agg(['mean','std']).rename(columns={'mean':'validation_sw2','std':'validation_seed_sd'})
    grid['mean_construction_ms']=tseed.groupby(level=[0,1,2]).mean()
    grid['time_seed_sd']=tseed.groupby(level=[0,1,2]).std(ddof=1)
    grid=grid.reset_index();assert len(grid)==115
    selected=json.loads((OUT/'selection.json').read_text());inputs['results_jmlr_revision/selection.json']=sha(OUT/'selection.json')
    grid['eligible']=grid.mean_construction_ms<=100
    grid['selected']=[r.config==selected[r.dataset][r.family] for r in grid.itertuples()]
    grid['pareto_within_family']=False
    for _,g in grid.groupby(['dataset','family']):
        for i,r in g.iterrows():
            dominates=(g.validation_sw2<=r.validation_sw2)&(g.mean_construction_ms<=r.mean_construction_ms)&((g.validation_sw2<r.validation_sw2)|(g.mean_construction_ms<r.mean_construction_ms))
            grid.loc[i,'pareto_within_family']=not dominates.any()
        best=g[g.eligible].sort_values(['validation_sw2','mean_construction_ms','config']).iloc[0]
        assert selected[best.dataset][best.family]==best.config
    original=pd.read_csv(OUT/'validation_selection.csv')
    check=grid.merge(original,on=['dataset','family','config'],suffixes=('_new','_old'),validate='one_to_one')
    assert np.allclose(check.validation_sw2_new,check.validation_sw2_old,rtol=1e-12,atol=1e-12)
    assert np.allclose(check.mean_construction_ms_new,check.mean_construction_ms_old,rtol=1e-12,atol=1e-12)
    assert (check.selected_new==check.selected_old).all()
    grid.to_csv(DEST/'validation_grid.csv',index=False)
    inputs['results_jmlr_revision/protocol.json']=sha(OUT/'protocol.json')
    outputs={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in DEST.glob('*.csv')}
    dump(DEST/'manifest.json',dict(version=VERSION,date='2026-10-19',analysis_source_sha256=sha(Path(__file__)),
      inputs=inputs,outputs=outputs,primary_sources_unchanged=len(p['code']),predictive_inputs=15000,
      validation_records=10350,validation_timing_records=3105,validation_configurations=115,
      selections_reproduced=True,predictive_integration='Saved 4096-draw Gaussian averages; zero integration allowance used only for plug-in ideal-bound diagnostics, not for certified computed-probability guarantees',
      bound_scope='Saved floating-point Bures-refined allowances, without interval-enclosed moment or integration errors'))
    print(summary.to_string(index=False),flush=True)
    print('Verified original selections and all 115 saved validation configurations',flush=True)

if __name__=='__main__':run()
