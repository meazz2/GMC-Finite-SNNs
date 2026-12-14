"""Registered five-dataset benchmark, robustness study, and implementation audit."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
from pathlib import Path
import argparse, json, csv, time, platform, hashlib
from functools import lru_cache
from dataclasses import asdict
import numpy as np
import scipy
from scipy.special import ndtri
from threadpoolctl import threadpool_limits
from gaussian_snn.distributions import GaussianAffine, GaussianMixture, approximate_network
from gaussian_snn.moments import approximate_gaussian_moments, _repair_psd
from gaussian_snn.error_bounds import layer_closure_estimates
from gaussian_snn.conditional_sobol import approximate_rb_sobol
from gaussian_snn.sampling import sample_pointwise_marginals, fixed_random_directions
from gaussian_snn.metrics import classification_predictive, classification_metrics, expected_calibration_error
from experiments.classification_data import ROOT, OUT, DATASETS, SEEDS, sha, dump, load, model_folder, balanced_indices

PAIRS=((1,1),(4,1),(4,5),(10,1),(10,5),(16,1),(16,5),(16,32),(32,1),(32,5),(64,1),(64,5),(128,1),(128,5))
FAMILIES=('gmc','adams','rb','fit','mc')
DIRS=fixed_random_directions(10,64,42)
CONTRAST=DIRS-DIRS.mean(axis=1,keepdims=True)
CONTRAST/=np.linalg.norm(CONTRAST,axis=1)[:,None]

def configs():
    return ([dict(id='gmc',family='gmc')]+
      [dict(id=f'adams_b{b}_c{c}',family='adams',budget=b,compression=c) for b,c in PAIRS]+
      [dict(id=f'rb_n{n}',family='rb',count=n) for n in (16,64,256,1024)]+
      [dict(id=f'{f}_n{n}',family=f,count=n) for f in ('fit','mc') for n in (512,2048)])

def seed(name,model,split,position,stream,rep=0):
    return int(np.random.SeedSequence([20261014,DATASETS.index(name),model,split,position,stream,rep]).generate_state(1)[0])

def table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def gmc(layers,point,tight=False,diagonal=False):
    m,c=layers[0].conditional(np.asarray(point,dtype=float)[None])
    basic=refined=0.;records=[]
    kw=dict(quadrature_order=32,max_quadrature_order=256,quadrature_atol=1e-12,quadrature_rtol=1e-10) if tight else {}
    for j,layer in enumerate(layers[1:],1):
        d=layer_closure_estimates(layer,m,c,**kw)
        basic=layer.lipschitz*basic+d.estimates.simple_estimate
        refined=layer.lipschitz*refined+d.estimates.refined_estimate
        m=d.mean;c,_,_=_repair_psd(d.covariance)
        if diagonal:c=np.diag(np.diag(c))
        q=d.activation_diagnostics
        if q is not None and q.unconverged_pairs:raise FloatingPointError('GMC quadrature failed')
        records.append(dict(layer=j,local_basic=d.estimates.simple_estimate,local_refined=d.estimates.refined_estimate,
           quadrature_gap=0. if q is None else q.estimated_max_absolute_integration_difference,
           moment_residual=d.moment_decomposition_error_frobenius))
    assert refined<=basic+1e-10*max(1.,basic)
    return GaussianMixture([1.],[m],[c]),dict(basic=basic,refined=refined,layers=records,ablation=diagonal)

def construct(config,layers,point,rngseed):
    family=config['family']
    if family=='gmc':return gmc(layers,point)
    if family=='adams':
        a=approximate_network(layers,point,signature_budget=config['budget'],max_components=config['compression'],rank_tolerance=0.,compute_initial_lipschitz=False)
        return a.mixture,dict(bound=a.error_bound)
    if family=='rb':return approximate_rb_sobol(layers,point,n_components=config['count'],seed=rngseed).mixture,{}
    a=sample_pointwise_marginals(layers,np.asarray(point)[None],config['count'],rngseed)[:,0,:]
    if family=='mc':return a,{}
    if family=='fit':
        m=a.mean(axis=0);v=a-m;c=v.T@v/len(v)
        return GaussianMixture([1.],[m],[c]),{}
    raise ValueError(family)

def sample(law,count,rngseed):
    return law if isinstance(law,np.ndarray) else law.sample(count,rngseed)

def moments(law):
    if isinstance(law,np.ndarray):
        m=law.mean(axis=0);x=law-m;return m,x.T@x/len(x)
    return law.moments()

def storage(law):
    if isinstance(law,np.ndarray):return len(law),law.nbytes,law.nbytes
    n=sum(a.nbytes for a in (law.weights,law.means,law.covariances))
    v=np.diagonal(law.covariances,axis1=1,axis2=2)
    compact=law.weights.nbytes+law.means.nbytes+v.nbytes if np.count_nonzero(law.covariances)==np.count_nonzero(v) else n
    return law.n_components,n,compact

@lru_cache(maxsize=16)
def quantile_bins(n,m):
    edges=np.union1d(np.arange(n+1)/n,np.arange(m+1)/m)
    mid=(edges[:-1]+edges[1:])/2
    return np.minimum((mid*n).astype(int),n-1),np.minimum((mid*m).astype(int),m-1),np.diff(edges)

def sorted_distance(a,b):
    if len(a)==len(b):return float(np.sqrt(np.mean((a-b)**2)))
    i,j,w=quantile_bins(len(a),len(b));return float(np.sqrt(w@np.mean((a[i]-b[j])**2,axis=1)))

@lru_cache(maxsize=8)
def normal_bins(n):
    z=ndtri(np.arange(n+1)/n);phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    ez=n*(phi[:-1]-phi[1:]);return ez,max(0.,1-np.mean(ez**2))

def continuous_gaussian_score(sorted_reference,m,c,directions):
    ez,within=normal_bins(len(sorted_reference))
    mu=directions@m;var=np.maximum(0.,np.einsum('ij,jk,ik->i',directions,c,directions));sd=np.sqrt(var)
    sq=np.mean((sorted_reference-mu-ez[:,None]*sd)**2,axis=0)+var*within
    return float(np.sqrt(np.mean(sq)))

def projections(a):return [np.sort(a@d.T,axis=0) for d in (DIRS,CONTRAST)]

def predict(a):return classification_predictive(a)

def score(law,candidate,refs,target,fidelity=False):
    p=predict(candidate);rp=[predict(r) for r in refs]
    # Use the concatenated independent streams for reference predictions.
    r=predict(np.concatenate(refs));metric=classification_metrics(p,int(target))
    rm,rc=moments(np.concatenate(refs));m,c=moments(law)
    comps,native,compact=storage(law)
    out=dict(**metric,probability_l1=float(np.abs(p['probabilities']-r['probabilities']).sum()),
        reference_probability_repeat_l1=float(np.abs(rp[0]['probabilities']-rp[1]['probabilities']).sum()),
        mean_error=float(np.linalg.norm(m-rm)),covariance_error=float(np.linalg.norm(c-rc,'fro')),
        components=comps,storage_bytes=native,compact_bytes=compact,
        reference_nll=-float(r['log_probabilities'][int(target)]),reference_correct=int(r['prediction']==target))
    if fidelity:
        refp=[projections(a) for a in refs];cp=projections(candidate)
        for k,label in enumerate(('raw','contrast')):
            out[label+'_sw2']=float(np.mean([sorted_distance(cp[k],a[k]) for a in refp]))
            out[label+'_reference_repeat']=sorted_distance(refp[0][k],refp[1][k])
            if label=='raw':scale=np.sqrt(np.trace(rc))
            else:scale=np.sqrt(max(0.,np.trace(rc)-np.sum(rc)/10))
            out[label+'_output_scale']=float(scale)
            if not isinstance(law,np.ndarray) and law.n_components==1:
                out[label+'_continuous_gaussian_sw2']=float(np.mean([continuous_gaussian_score(a[k],m,c,(DIRS,CONTRAST)[k]) for a in refp]))
    return out,p['probabilities'],r['probabilities']

def positions(bundle):
    # Shared across trained seeds, independent of approximation outcomes.
    return (balanced_indices(bundle.y_val,3,202610141),
        balanced_indices(bundle.y_test,10,202610142),
        balanced_indices(bundle.y_test,2,202610143))

def source_hashes():
    names=[*(ROOT/'experiments'/n for n in ('__init__.py','classification_data.py','classification_benchmark.py')),
        ROOT/'gaussian_snn/distributions.py',ROOT/'gaussian_snn/moments.py',
        ROOT/'gaussian_snn/error_bounds.py',ROOT/'gaussian_snn/training.py',
        ROOT/'gaussian_snn/datasets.py',ROOT/'gaussian_snn/sampling.py',ROOT/'gaussian_snn/conditional_sobol.py',
        ROOT/'gaussian_snn/metrics.py']
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in names}

def freeze():
    OUT.mkdir(exist_ok=True)
    protocol=dict(version=1,registered_date='2026-10-14',datasets=list(DATASETS),training_seeds=list(SEEDS),
      test_points=1000,fidelity_points=100,validation_points=30,test_draws=4096,validation_draws=2048,
      reference_streams=2,directions=64,direction_seed=42,configurations=configs(),families=list(FAMILIES),
      selection='One configuration per dataset and family, minimizing mean validation raw-logit empirical SW2 over seeds and inputs, subject to mean warm construction time <=100ms; tie by time and id. No test scoring before selection is saved.',
      design='Exploratory revision of previously examined MNIST/Fashion-MNIST/Optdigits models; KMNIST/CIFAR10 are new. All code, grids, seeds and positions fixed before validation and test benchmarking. New dataset training uses validation NLL only.',
      stress=dict(scales=[.25,1.,4.],points_per_model=20,parameter_action='Multiply every parameter standard deviation by the scale, preserve all means; these are perturbed laws, not refitted posteriors',
          methods=['gmc','adams_b64_c1','rb_n256'],draws=16384),
      resolution=dict(points_per_model=20,counts=[1024,4096,16384],scrambles=3,
          candidates='Existing selected law; independently repeated construction for stochastic families at the largest integration count. MC is always its actual retained empirical support, never bootstrap-resampled.'),
      timing=dict(points_per_model=3,repetitions=3,threads=1,randomized_serial=True,
          scope='Construction, including GMC moments and basic/Bures bounds in one forward pass; fitting includes source draws; sampling and softmax integration timed separately; excludes reference generation/scoring/data/training.'),
      storage='Actual retained float64 law arrays; exact diagonal packing separately; does not include source buffers, diagnostics or peak resident memory.',
      metrics='Predictive E[softmax(logits)] integrated from4096 draws for mixtures and actual empirical MC; NLL, accuracy, Brier,15-bin ECE. Empirical SW2 of raw logits and centered contrast projections. Two independent reference streams; no sampling-floor subtraction. Not population full-dimensional W2.',
      code=source_hashes(),environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,cpu=platform.processor()),models={},positions={})
    for name in DATASETS:
        for s in SEEDS:
            b,l,m=load(name,s);v,f,z=positions(b)
            protocol['models'][f'{name}/{s}']=dict(posterior_sha256=m['posterior_sha256'],data_sha256=b.metadata.get('processed_sha256'),
               architecture=[l[0].in_features]+[layer.out_features for layer in l],training=m['identity']['training'],source_indices=b.test_indices.tolist())
            protocol['positions'][name]=dict(validation=v.tolist(),fidelity=f.tolist(),stress=z.tolist())
    target=OUT/'protocol.json'
    if target.exists():assert json.loads(target.read_text())==protocol,'Protocol changed'
    else:dump(target,protocol)
    print('Registered',len(configs()),'configurations, 5 datasets, 15 posterior networks',flush=True)
    return protocol

def protocol():
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['code']==source_hashes(),'Registered numerical sources changed'
    return p

def verification():
    rows=[]
    for name in DATASETS:
        for s in SEEDS:
            b,layers,_=load(name,s);point=b.x_val[positions(b)[0][0]]
            mix,d=gmc(layers,point);old=approximate_gaussian_moments(layers,point)
            om,oc=old.mixture.moments();m,c=mix.moments()
            assert np.allclose(m,om,atol=1e-9,rtol=1e-9) and np.allclose(c,oc,atol=1e-9,rtol=1e-9)
            assert np.isclose(d['basic'],old.bound_estimate,atol=1e-9,rtol=1e-9)
            tighter,_=gmc(layers,point,True);tm,tc=tighter.moments()
            rows.append(dict(dataset=name,seed=s,mean_gap=float(np.max(np.abs(m-om))),covariance_gap=float(np.max(np.abs(c-oc))),
               basic_gap=abs(d['basic']-old.bound_estimate),tight_mean_gap=float(np.linalg.norm(tm-m)),tight_covariance_gap=float(np.linalg.norm(tc-c)),
               maximum_quadrature_gap=max(r['quadrature_gap'] for r in d['layers'])))
    # Unequal empirical-quantile integration independently compared with old helper.
    from gaussian_snn.sampling import sliced_w2
    rng=np.random.default_rng(55);a=rng.normal(size=(71,10));b=rng.normal(size=(113,10))
    check=sorted_distance(np.sort(a@DIRS.T,axis=0),np.sort(b@DIRS.T,axis=0))
    assert abs(check-sliced_w2(a,b,DIRS))<1e-12
    table(OUT/'verification.csv',rows)
    return rows

def timing(name,s,all_configs,split=0):
    b,layers,_=load(name,s)
    pts=positions(b)[0 if split==0 else 1][:3]
    xs=b.x_val if split==0 else b.x_test
    # Warm every method and reused Lipschitz cache before the exclusive phase.
    for c in all_configs:construct(c,layers,xs[pts[0]],seed(name,s,split,0,3))
    rng=np.random.default_rng(seed(name,s,split,0,9));rows=[]
    for rep in range(3):
        for k,pos in enumerate(pts):
            for j in rng.permutation(len(all_configs)):
                c=all_configs[j];start=time.perf_counter()
                law,d=construct(c,layers,xs[pos],seed(name,s,split,int(pos),3,rep))
                elapsed=time.perf_counter()-start;start=time.perf_counter()
                draws=sample(law,4096,seed(name,s,split,int(pos),4,rep));predict(draws)
                integration=time.perf_counter()-start
                rows.append(dict(dataset=name,seed=s,config=c['id'],family=c['family'],position=int(pos),repetition=rep,
                   construction_ms=elapsed*1000,integration_ms=integration*1000,components=storage(law)[0]))
    return rows

def validate():
    p=protocol()
    for name in DATASETS:
        for s in SEEDS:
            path=OUT/f'validation/{name}_{s}.csv';tpath=OUT/f'timing_validation/{name}_{s}.csv'
            if path.exists() and tpath.exists():continue
            b,layers,_=load(name,s);pts=positions(b)[0]
            if not tpath.exists():table(tpath,timing(name,s,configs()))
            rows=[]
            for k,pos in enumerate(pts):
                point=b.x_val[pos];refs=[sample_pointwise_marginals(layers,point[None],2048,seed(name,s,0,int(pos),t))[:,0,:] for t in (0,1)]
                for c in configs():
                    law,d=construct(c,layers,point,seed(name,s,0,int(pos),3))
                    a=sample(law,2048,seed(name,s,0,int(pos),4))
                    metrics,_,_=score(law,a,refs,b.y_val[pos],True)
                    rows.append(dict(dataset=name,seed=s,position=int(pos),config=c['id'],family=c['family'],**metrics))
                if (k+1)%10==0:print('Validation',name,s,k+1,'/30',flush=True)
            table(path,rows)
    import pandas as pd
    v=pd.concat([pd.read_csv(p) for p in sorted((OUT/'validation').glob('*.csv'))])
    t=pd.concat([pd.read_csv(p) for p in sorted((OUT/'timing_validation').glob('*.csv'))])
    selection={};allrows=[]
    for name in DATASETS:
        selection[name]={}
        for family in FAMILIES:
            vg=v[(v.dataset==name)&(v.family==family)].groupby('config').raw_sw2.mean()
            tg=t[(t.dataset==name)&(t.family==family)].groupby('config').construction_ms.mean()
            eligible=[(float(vg[c]),float(tg[c]),c) for c in vg.index if tg[c]<=100.]
            assert eligible,(name,family,'No configuration meets the declared cap')
            _,_,winner=min(eligible);selection[name][family]=winner
            for c in vg.index:allrows.append(dict(dataset=name,family=family,config=c,validation_sw2=vg[c],mean_construction_ms=tg[c],eligible=bool(tg[c]<=100),selected=c==winner))
    table(OUT/'validation_selection.csv',allrows);dump(OUT/'selection.json',selection)
    print('Saved validation selections',selection,flush=True)

def law_arrays(law,prefix):
    if isinstance(law,np.ndarray):return {prefix+'_samples':law}
    v=np.diagonal(law.covariances,axis1=1,axis2=2)
    d={prefix+'_weights':law.weights,prefix+'_means':law.means}
    d[prefix+('_variances' if np.count_nonzero(v)==np.count_nonzero(law.covariances) else '_covariances')]=v if np.count_nonzero(v)==np.count_nonzero(law.covariances) else law.covariances
    return d

def evaluate():
    p=protocol();selection=json.loads((OUT/'selection.json').read_text())
    byid={c['id']:c for c in configs()}
    for name in DATASETS:
        for s in SEEDS:
            base=OUT/'test'/f'{name}_{s}';base.mkdir(parents=True,exist_ok=True)
            if (base/'complete.json').exists():continue
            b,layers,_=load(name,s);fid=set(positions(b)[1].tolist());active=[byid[selection[name][f]] for f in FAMILIES]
            probabilities={f:[] for f in FAMILIES};reference_p=[];rows=[];bounds=[]
            for pos,point in enumerate(b.x_test):
                refs=[sample_pointwise_marginals(layers,point[None],4096,seed(name,s,1,pos,t))[:,0,:] for t in (0,1)]
                arrays={'reference':refs[0],'reference_repeat':refs[1]}
                for c in active:
                    law,d=construct(c,layers,point,seed(name,s,1,pos,3));a=sample(law,4096,seed(name,s,1,pos,4))
                    metrics,prob,rprob=score(law,a,refs,b.y_test[pos],pos in fid)
                    rows.append(dict(dataset=name,seed=s,position=pos,source_index=int(b.test_indices[pos]),config=c['id'],family=c['family'],
                       construction_seed=seed(name,s,1,pos,3),scoring_seed=seed(name,s,1,pos,4),fidelity=pos in fid,**metrics))
                    probabilities[c['family']].append(prob)
                    if c['family']=='gmc':bounds.append(dict(dataset=name,seed=s,position=pos,basic=d['basic'],refined=d['refined']))
                    if pos in fid:arrays.update(law_arrays(law,c['family']))
                reference_p.append(rprob)
                if pos in fid:np.savez_compressed(base/f'fidelity_{pos:04d}.npz',**arrays)
                if (pos+1)%50==0:
                    print('Test',name,s,pos+1,'/1000',flush=True)
                    table(base/'metrics.pending.csv',rows)
            table(base/'metrics.csv',rows);table(base/'bounds.csv',bounds)
            probs={f:np.asarray(a) for f,a in probabilities.items()};probs['reference']=np.asarray(reference_p);probs['labels']=b.y_test
            np.savez_compressed(base/'probabilities.npz',**probs)
            dump(base/'complete.json',dict(rows=len(rows),posterior_sha256=sha(model_folder(name,s)/'posterior.npz'),
                files={p.name:sha(p) for p in base.glob('*') if p.is_file() and '.pending' not in p.name}))
            pending=base/'metrics.pending.csv'
            if pending.exists():pending.unlink()

def scaled(layers,scale):
    return [GaussianAffine(weight_mean=l.weight_mean,bias_mean=l.bias_mean,weight_variance=l.weight_variance*scale**2,
       bias_variance=l.bias_variance*scale**2,activation=l.activation) for l in layers]

def stress():
    p=protocol();cs=[next(c for c in configs() if c['id']==n) for n in p['stress']['methods']]
    for name in DATASETS:
        for s in SEEDS:
            path=OUT/f'stress/{name}_{s}.csv'
            if path.exists():continue
            b,base,_=load(name,s);rows=[]
            for scale in p['stress']['scales']:
                layers=scaled(base,scale)
                for k,pos in enumerate(positions(b)[2]):
                    point=b.x_test[pos]
                    refs=[sample_pointwise_marginals(layers,point[None],16384,seed(name,s,2,int(pos),t))[:,0,:] for t in (0,1)]
                    for c in cs:
                        law,d=construct(c,layers,point,seed(name,s,2,int(pos),3));a=sample(law,16384,seed(name,s,2,int(pos),4))
                        metrics,_,_=score(law,a,refs,b.y_test[pos],True)
                        rows.append(dict(dataset=name,seed=s,position=int(pos),std_scale=scale,config=c['id'],family=c['family'],
                           basic=d.get('basic'),refined=d.get('refined'),**metrics))
                print('Stress',name,s,'scale',scale,flush=True)
            table(path,rows)

def resolution():
    p=protocol();sel=json.loads((OUT/'selection.json').read_text());byid={c['id']:c for c in configs()}
    for name in DATASETS:
        for s in SEEDS:
            path=OUT/f'resolution/{name}_{s}.csv'
            if path.exists():continue
            b,layers,_=load(name,s);rows=[]
            for pos in positions(b)[2]:
                point=b.x_test[pos]
                refs=[sample_pointwise_marginals(layers,point[None],16384,seed(name,s,3,int(pos),t))[:,0,:] for t in (0,1)]
                for family in FAMILIES:
                    c=byid[sel[name][family]]
                    for rep in range(3 if family in ('rb','fit','mc') else 1):
                        law,d=construct(c,layers,point,seed(name,s,3,int(pos),3,rep));a=sample(law,16384,seed(name,s,3,int(pos),4,rep))
                        for count in ([1024,4096,16384] if rep==0 else [16384]):
                            candidate=a if family=='mc' else a[:count]
                            metrics,_,_=score(law,candidate,[r[:count] for r in refs],b.y_test[pos],True)
                            rows.append(dict(dataset=name,seed=s,position=int(pos),config=c['id'],family=family,count=count,construction_repetition=rep,**metrics))
            table(path,rows);print('Resolution',name,s,flush=True)

def test_timing():
    protocol();sel=json.loads((OUT/'selection.json').read_text());byid={c['id']:c for c in configs()}
    for name in DATASETS:
        for s in SEEDS:
            path=OUT/f'timing_test/{name}_{s}.csv'
            if not path.exists():table(path,timing(name,s,[byid[sel[name][f]] for f in FAMILIES],1))

def main():
    arg=argparse.ArgumentParser();arg.add_argument('phase',choices=['verify','freeze','validation','test','stress','resolution','timing','all']);a=arg.parse_args()
    functions={'verify':verification,'freeze':freeze,'validation':validate,'test':evaluate,'stress':stress,'resolution':resolution,'timing':test_timing}
    with threadpool_limits(limits=1):
        if a.phase=='all':
            for n in ('verify','freeze','validation','test','stress','resolution','timing'):
                print('PHASE',n,flush=True);functions[n]()
        else:functions[a.phase]()

if __name__=='__main__':main()
