"""Verify release checksums, replay tables, or check a fresh retained-law example."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_revision.data import ROOT,OUT,sha,model_folder

def verify_release():
    manifest=ROOT/'FILE_MANIFEST.json'
    if not manifest.exists():raise FileNotFoundError('Run from the extracted versioned supplement.')
    m=json.loads(manifest.read_text())
    for name,expected in m['files'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Checksum mismatch: '+name)
    print('Verified',len(m['files']),'release files, version',m['version'],flush=True)

def smoke():
    from rank_adaptive_snn.paper_training import load_posterior
    from research_revision.experiment import configs,construct,seed,law_arrays,sample,score
    case=json.loads((OUT/'repro_inputs/smoke_case.json').read_text())
    name=case['dataset'];s=case['seed'];position=case['position']
    with np.load(OUT/'repro_inputs'/f'{name}.npz') as a:
        point=a['x_test'][position];label=int(a['y_test'][position])
    layers,task,_=load_posterior(model_folder(name,s)/'posterior.npz');assert task=='classification'
    choices=json.loads((OUT/'selection.json').read_text())[name];byid={a['id']:a for a in configs()}
    saved=pd.read_csv(OUT/'test'/f'{name}_{s}'/'metrics.csv')
    rows=[]
    with threadpool_limits(limits=1),np.load(ROOT/case['archive']) as a:
        refs=[a['reference'],a['reference_repeat']]
        for family in ('gmc','adams','rb','fit','mc'):
            law,_=construct(byid[choices[family]],layers,point,seed(name,s,1,position,3))
            arrays=law_arrays(law,family)
            maximum=0.
            for key,value in arrays.items():
                expected=a[key]
                assert value.shape==expected.shape,(family,key,value.shape,expected.shape)
                assert np.allclose(value,expected,rtol=1e-10,atol=1e-10),(family,key)
                maximum=max(maximum,float(np.max(np.abs(value-expected))))
            candidate=sample(law,4096,seed(name,s,1,position,4))
            result,_,_=score(law,candidate,refs,label,True)
            row=saved[(saved.position==position)&(saved.family==family)].iloc[0]
            for key in ('raw_sw2','contrast_sw2','probability_l1','nll','brier'):
                assert np.isclose(result[key],row[key],rtol=1e-10,atol=1e-10),(family,key,result[key],row[key])
            rows.append(dict(family=family,maximum_law_array_gap=maximum,raw_sw2=result['raw_sw2']))
    print(json.dumps(dict(fresh_construction_verified=True,case=case,methods=rows),indent=2),flush=True)

def validation_case(dataset,model,points):
    from rank_adaptive_snn.paper_training import load_posterior
    from rank_adaptive_snn.mnist import sample_pointwise_marginals
    from research_revision.experiment import configs,construct,seed,sample,score
    with np.load(OUT/'repro_inputs'/f'{dataset}.npz') as a:
        positions=a['validation_positions'][:points];xs=a['x_validation'][:points];ys=a['y_validation'][:points]
    layers,task,_=load_posterior(model_folder(dataset,model)/'posterior.npz');assert task=='classification'
    saved=pd.read_csv(OUT/'validation'/f'{dataset}_{model}.csv');checked=0;maximum=0.
    with threadpool_limits(limits=1):
        for position,point,label in zip(positions,xs,ys):
            position=int(position)
            refs=[sample_pointwise_marginals(layers,point[None],2048,seed(dataset,model,0,position,t))[:,0,:] for t in (0,1)]
            for config in configs():
                law,_=construct(config,layers,point,seed(dataset,model,0,position,3))
                candidate=sample(law,2048,seed(dataset,model,0,position,4))
                result,_,_=score(law,candidate,refs,int(label),True)
                row=saved[(saved.position==position)&(saved.config==config['id'])].iloc[0]
                for key in ('raw_sw2','contrast_sw2','probability_l1','nll','brier'):
                    assert np.isclose(result[key],row[key],rtol=1e-10,atol=1e-10),(config['id'],key,result[key],row[key])
                    maximum=max(maximum,float(abs(result[key]-row[key])))
                checked+=1
    print(json.dumps(dict(fresh_validation_verified=True,dataset=dataset,seed=model,inputs=len(positions),configurations_checked=checked,maximum_metric_gap=maximum),indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');parser.add_argument('--tables',action='store_true');parser.add_argument('--smoke',action='store_true');parser.add_argument('--validation',action='store_true');parser.add_argument('--dataset',choices=('mnist','fashion_mnist','optdigits','kmnist','cifar10'),default='mnist');parser.add_argument('--seed',type=int,choices=(0,1,2),default=0);parser.add_argument('--points',type=int,choices=range(1,31),default=1);args=parser.parse_args()
    if not any((args.verify,args.tables,args.smoke,args.validation)):parser.error('Choose --verify, --tables, --smoke, or --validation')
    if args.verify:verify_release()
    if args.tables:
        from research_revision.referee_revision import run
        from research_revision.report import run as report
        run();report()
        print('Rebuilt manuscript tables and figures from the saved numerical records.',flush=True)
    if args.smoke:smoke()
    if args.validation:validation_case(args.dataset,args.seed,args.points)

if __name__=='__main__':main()
