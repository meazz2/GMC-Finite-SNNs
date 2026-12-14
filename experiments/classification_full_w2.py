"""Exact empirical full-dimensional W2 follow-up using retained classifier laws."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,itertools,json,time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from gaussian_snn.distributions import GaussianMixture
from experiments.classification_data import ROOT,OUT,DATASETS,SEEDS,sha,dump
from experiments.classification_benchmark import DIRS,sorted_distance,table

FAMILIES=('gmc','adams','rb','fit','mc')
COUNTS=(512,1024,2048)
PROTOCOL=OUT/'full_w2_protocol.json'
DEST=OUT/'full_w2'

def empirical_w2(x,y,check=True):
    assert x.shape==y.shape and x.ndim==2 and np.isfinite(x).all() and np.isfinite(y).all()
    start=time.perf_counter()
    costs=cdist(x,y,metric='sqeuclidean')
    rows,columns=linear_sum_assignment(costs)
    assert np.array_equal(rows,np.arange(len(x))) and len(np.unique(columns))==len(x)
    sq=float(costs[rows,columns].mean())
    if check:
        assert np.isclose(sq,np.mean(np.sum((x-y[columns])**2,axis=1)),rtol=1e-12,atol=1e-12)
        assert sq+1e-10*max(1.,sq)>=float(np.sum((x.mean(0)-y.mean(0))**2))
    return float(np.sqrt(max(sq,0.))),time.perf_counter()-start

def solver_checks():
    rng=np.random.default_rng(2026101401)
    x=rng.normal(size=(7,3));y=rng.normal(size=(7,3))
    value,_=empirical_w2(x,y)
    brute=min(float(np.mean(np.sum((x-y[list(p)])**2,axis=1))) for p in itertools.permutations(range(7)))
    assert np.isclose(value**2,brute,rtol=1e-12,atol=1e-12)
    same,_=empirical_w2(x,x[::-1]);assert same==0.
    shift=np.array([2.,-1.,.5]);translated,_=empirical_w2(x,x+shift)
    assert np.isclose(translated,np.linalg.norm(shift))
    q,_=np.linalg.qr(rng.normal(size=(3,3)))
    rotated,_=empirical_w2(x@q,y@q);assert np.isclose(rotated,value,rtol=1e-12,atol=1e-12)
    return dict(bruteforce_7_points=True,permuted_identical_zero=True,translation=True,orthogonal_invariance=True)

def register():
    checks=solver_checks()
    selected={};archives={}
    for name in DATASETS:
        with np.load(OUT/'test'/f'{name}_0'/'probabilities.npz') as p:labels=p['labels']
        positions=sorted(int(p.stem.split('_')[-1]) for p in (OUT/'test'/f'{name}_0').glob('fidelity_*.npz'))
        chosen=[next(k for k in positions if int(labels[k])==c) for c in range(10)]
        selected[name]=chosen
        for s in SEEDS:
            with np.load(OUT/'test'/f'{name}_{s}'/'probabilities.npz') as p:
                assert np.array_equal(p['labels'],labels)
            for k in chosen:
                path=OUT/'test'/f'{name}_{s}'/f'fidelity_{k:04d}.npz'
                archives[str(path.relative_to(ROOT)).replace('\\','/')]=sha(path)
    p=dict(version=1,date='2026-10-14',purpose='Full ten-dimensional unregularized empirical W2 for classification; supplementary to frozen sliced-distance selection',
      datasets=list(DATASETS),training_seeds=list(SEEDS),families=list(FAMILIES),counts=list(COUNTS),dimension=10,
      inputs_per_model=10,input_selection='Lowest saved fidelity-array position in each class, selected from the existing 100-point fidelity subset using labels only; same positions for all methods and training seeds',
      positions=selected,cost='Squared Euclidean in original ten-dimensional raw-logit coordinates, without centering, standardization, or projection',
      solver='scipy.optimize.linear_sum_assignment on square pairwise squared-distance matrix; W2=sqrt(sum assignment costs / n); no entropic regularization',
      candidates='One independently sampled 2048-point cloud per retained continuous law, with nested 512/1024 prefixes. Direct MC uses a fixed random permutation of all 2048 stored support points, with lower-count prefixes without replacement. The 2048 MC evaluation uses its complete retained law.',
      references='First n points of each of the two retained independent 4096-point exact-network streams. Candidate score is arithmetic mean of its two W2 distances; reference-repeat score is W2 between the same two n-point references.',
      seed_namespace=[20261014,8402,'dataset_index','training_seed','fidelity_position','family_index'],
      source_archives=archives,primary_protocol_sha256=sha(OUT/'protocol.json'),selection_sha256=sha(OUT/'selection.json'),
      code={str(Path(__file__).resolve().relative_to(ROOT)).replace('\\','/'):sha(Path(__file__))},checks=checks,
      interpretation='Exact transport optimum between finite empirical measures in ordinary floating point, not a certified population W2 estimate. No repeat-distance subtraction. Scoring cost is excluded from previously reported law-construction timing.')
    if PROTOCOL.exists():assert json.loads(PROTOCOL.read_text())==p,'Follow-up protocol changed'
    else:dump(PROTOCOL,p)
    DEST.mkdir(exist_ok=True)
    print('Registered full-W2 follow-up: 15 networks, 10 inputs each, all 5 methods, counts 512/1024/2048',flush=True)
    return p

def law_samples(a,family,name,s,position):
    seed=int(np.random.SeedSequence([20261014,8402,DATASETS.index(name),s,position,FAMILIES.index(family)]).generate_state(1)[0])
    if family=='mc':
        cloud=a['mc_samples'];assert cloud.shape==(2048,10)
        return cloud[np.random.default_rng(seed).permutation(len(cloud))]
    cov=a[family+'_covariances'] if family+'_covariances' in a else np.array([np.diag(v) for v in a[family+'_variances']])
    return GaussianMixture(a[family+'_weights'],a[family+'_means'],cov).sample(2048,seed)

def worker(name,s):
    p=json.loads(PROTOCOL.read_text());dest=DEST/f'{name}_{s}.csv'
    if dest.exists():
        existing=pd.read_csv(dest)
        if len(existing)==150:return name,s,'already complete'
    rows=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
        for position in p['positions'][name]:
            path=OUT/'test'/f'{name}_{s}'/f'fidelity_{position:04d}.npz'
            assert sha(path)==p['source_archives'][str(path.relative_to(ROOT)).replace('\\','/')]
            with np.load(path) as a:
                refs=[a['reference'],a['reference_repeat']]
                repeats={n:empirical_w2(refs[0][:n],refs[1][:n]) for n in COUNTS}
                for family in FAMILIES:
                    cloud=law_samples(a,family,name,s,position)
                    for n in COUNTS:
                        comparisons=[empirical_w2(cloud[:n],r[:n]) for r in refs]
                        projected=[sorted_distance(np.sort(cloud[:n]@DIRS.T,axis=0),np.sort(r[:n]@DIRS.T,axis=0)) for r in refs]
                        assert all(sw<=w[0]+1e-10*max(1.,w[0]) for sw,w in zip(projected,comparisons))
                        rows.append(dict(dataset=name,seed=s,position=position,family=family,count=n,
                          full_w2=float(np.mean([v[0] for v in comparisons])),reference_repeat=repeats[n][0],
                          raw_sw2_same_samples=float(np.mean(projected)),
                          assignment_seconds=float(np.mean([v[1] for v in comparisons])),reference_assignment_seconds=repeats[n][1]))
            print(f'{name}/{s} position={position}: complete ({time.perf_counter()-start:.1f}s)',flush=True)
    table(dest,rows)
    return name,s,f'{len(rows)} rows in {time.perf_counter()-start:.1f}s'

def audit():
    p=json.loads(PROTOCOL.read_text())
    assert p['code'][str(Path(__file__).resolve().relative_to(ROOT)).replace('\\','/')]==sha(Path(__file__))
    assert p['selection_sha256']==sha(OUT/'selection.json')
    assert p['primary_protocol_sha256']==sha(OUT/'protocol.json')
    tables=[]
    for name in DATASETS:
        for s in SEEDS:
            path=DEST/f'{name}_{s}.csv';a=pd.read_csv(path)
            assert len(a)==150 and set(a['count'])==set(COUNTS) and set(a.family)==set(FAMILIES)
            assert set(a.position)==set(p['positions'][name])
            assert not a.duplicated(['position','family','count']).any()
            assert np.isfinite(a.select_dtypes(include='number')).all().all()
            assert (a.raw_sw2_same_samples<=a.full_w2+1e-9).all()
            tables.append(a)
    data=pd.concat(tables,ignore_index=True);assert len(data)==2250
    per=data.groupby(['dataset','seed','family','count'])[['full_w2','reference_repeat','raw_sw2_same_samples']].mean().reset_index()
    per.to_csv(OUT/'full_w2_per_seed.csv',index=False)
    manifest=dict(protocol_sha256=sha(PROTOCOL),code_sha256=sha(Path(__file__)),rows=len(data),
      files={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in sorted(DEST.glob('*.csv'))},
      solver_checks=p['checks'],all_finite=True,all_empirical_sliced_le_full=True,selected_laws_unchanged=True)
    dump(OUT/'full_w2_manifest.json',manifest)
    print(per[per['count']==2048].groupby(['dataset','family'])[['full_w2','reference_repeat']].mean().to_string(),flush=True)
    return data

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if args.audit:audit();return
    register()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(worker,n,s) for n in DATASETS for s in SEEDS]
        for f in as_completed(futures):print('DONE',f.result(),flush=True)
    audit()

if __name__=='__main__':main()
