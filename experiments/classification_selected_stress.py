"""Registered robustness follow-up using unchanged nominal validation choices."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.classification_benchmark import (ROOT,OUT,DATASETS,SEEDS,configs,protocol,load,positions,
    scaled,seed,construct,sample,score,table,sample_pointwise_marginals,sha,dump)

def run():
    p=protocol();selection=json.loads((OUT/'selection.json').read_text())
    registration=dict(design='Exploratory robustness follow-up. Carry nominal validation-only selections across the fixed uncertainty grid without test-based retuning. Replaces the fixed-resolution comparison in the manuscript.',
      source_sha256=sha(__file__),parent_protocol_sha256=sha(OUT/'protocol.json'),selection_sha256=sha(OUT/'selection.json'),
      original_stress_sha256={p.name:sha(p) for p in sorted((OUT/'stress').glob('*.csv'))},
      datasets=list(DATASETS),seeds=list(SEEDS),scales=[.25,1.,4.],points_per_model=20,methods=['gmc','adams','rb'],
      references=16384,candidate_integration=16384,seed_scope='Same fixed inputs and split=2 streams as the original stress study',
      reuse='Reuse a recorded method/input/law only when its selected configuration is exactly the same; preserve all other reference and scoring settings.',
      time_scope='Untimed robustness evaluation; the nominal100ms eligibility rule is not asserted after perturbation.')
    target=OUT/'stress_selected_protocol.json'
    if target.exists():assert json.loads(target.read_text())==registration
    else:dump(target,registration)
    byid={c['id']:c for c in configs()}
    for name in DATASETS:
        for s in SEEDS:
            path=OUT/f'stress_selected/{name}_{s}.csv'
            if path.exists():continue
            oldpath=OUT/f'stress/{name}_{s}.csv';old=pd.read_csv(oldpath)
            b,base,_=load(name,s);rows=[]
            for scale in registration['scales']:
                layers=scaled(base,scale)
                for pos in positions(b)[2]:
                    point=b.x_test[pos]
                    refs=None
                    for family in registration['methods']:
                        c=byid[selection[name][family]]
                        prior=old[(old.position==pos)&(old.std_scale==scale)&(old.family==family)&(old.config==c['id'])]
                        if len(prior)==1:
                            row=prior.iloc[0].to_dict();row['reused_exact_configuration']=True
                        else:
                            if refs is None:
                                refs=[sample_pointwise_marginals(layers,point[None],16384,seed(name,s,2,int(pos),t))[:,0,:] for t in (0,1)]
                            law,d=construct(c,layers,point,seed(name,s,2,int(pos),3))
                            a=sample(law,16384,seed(name,s,2,int(pos),4))
                            metric,_,_=score(law,a,refs,b.y_test[pos],True)
                            row=dict(dataset=name,seed=s,position=int(pos),std_scale=scale,config=c['id'],family=family,
                                basic=d.get('basic'),refined=d.get('refined'),**metric,reused_exact_configuration=False)
                        rows.append(row)
                print('Selected-resolution stress',name,s,'scale',scale,flush=True)
            assert len(rows)==180
            table(path,rows)
    dump(OUT/'stress_selected_manifest.json',dict(protocol_sha256=sha(target),files={str(p.relative_to(OUT)):sha(p) for p in sorted((OUT/'stress_selected').glob('*.csv'))}))

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
