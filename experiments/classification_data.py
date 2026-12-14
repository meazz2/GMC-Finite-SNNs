"""Dataset acquisition and training without changing earlier frozen loaders."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
from pathlib import Path
import hashlib, json, urllib.request, tarfile, pickle, io
from dataclasses import asdict
import numpy as np
from sklearn.model_selection import train_test_split
from gaussian_snn.datasets import DataBundle, prepare_dataset, SPLIT_SEED, TEST_SUBSET_SEED, _read_idx
from gaussian_snn.training import TrainingConfig, train_model, load_posterior

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_classification'
DATASETS=('mnist','fashion_mnist','optdigits','kmnist','cifar10')
SEEDS=(0,1,2)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def acquire(url,path,md5=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(path.suffix+'.pending')
        print('Downloading',url,flush=True)
        request=urllib.request.Request(url,headers={'User-Agent':'GMC-research-data-acquisition/1.0'})
        with urllib.request.urlopen(request,timeout=60) as response,tmp.open('wb') as f:
            while chunk:=response.read(2**20):f.write(chunk)
        tmp.replace(path)
    if md5 and hashlib.md5(path.read_bytes()).hexdigest()!=md5:
        raise ValueError('Official MD5 mismatch: '+str(path))
    return path

def balanced_indices(y,count,seed):
    rng=np.random.default_rng(seed)
    selected=np.concatenate([rng.choice(np.flatnonzero(y==c),count,replace=False) for c in range(10)])
    return rng.permutation(selected).astype(np.int64)

def prepare(name):
    if name in DATASETS[:3]:return prepare_dataset(name)
    base=OUT/'datasets'/name
    cache=base/'processed.npz';meta=base/'metadata.json'
    if cache.exists() and meta.exists():
        m=json.loads(meta.read_text())
        assert sha(cache)==m['processed_sha256']
        with np.load(cache) as d:arrays={k:d[k] for k in d.files}
        return DataBundle(name,'classification',**arrays,metadata=m,classes=10,output_width=10)
    raw=ROOT/'data/paper_raw'/name
    if name=='kmnist':
        names=['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']
        md5=['bdb82020997e1d708af4cf47b453dcf7','e144d726b3acfaa3e44228e80efcd344','5c965bf0a639b31b8f53240b1b52f4d7','7320c461ea6c1c855c0b718fb2a4b134']
        # The original CODH host is unreachable. Pin a byte-identical mirror
        # revision and check each official resource checksum before parsing.
        mirror='https://huggingface.co/datasets/tanganke/kmnist/resolve/c069cb84fc8b936f73c01c933a54fc57345a9c87/raw/'
        paths=[acquire(mirror+n,raw/n,h) for n,h in zip(names,md5)]
        x,y,xt,yt=[_read_idx(p,i%2==0) for i,p in enumerate(paths)]
        source='https://github.com/rois-codh/kmnist'
        assert x.shape==(60000,784) and xt.shape==(10000,784)
    elif name=='cifar10':
        # Creator-organization mirror. Verify the advertised content hashes;
        # decode lossless PNG bytes and retain the native RGB pixels.
        import pandas as pd
        from PIL import Image
        paths=[];parts=[]
        for split,expected in [('train','8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883'),('test','841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de')]:
            path=acquire('https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/'+split+'-00000-of-00001.parquet',raw/(split+'.parquet'))
            assert sha(path)==expected,'CIFAR mirror content changed'
            frame=pd.read_parquet(path)
            images=np.stack([np.asarray(Image.open(io.BytesIO(v['bytes'])).convert('RGB')) for v in frame.img])
            pixels=images.transpose(0,3,1,2).reshape(len(images),3072)
            parts.append((pixels,frame.label.to_numpy(dtype=np.int64)));paths.append(path)
        (x,y),(xt,yt)=parts
        source='https://www.cs.toronto.edu/~kriz/cifar.html'
        assert x.shape==(50000,3072) and xt.shape==(10000,3072)
    else:raise ValueError(name)
    assert set(np.unique(y))==set(range(10)) and set(np.unique(yt))==set(range(10))
    fit,val=train_test_split(np.arange(len(y)),test_size=.1,random_state=SPLIT_SEED,stratify=y)
    test=balanced_indices(yt,100,TEST_SUBSET_SEED)
    arrays=dict(x_train=x[fit].astype(np.float32)/255.,y_train=y[fit].astype(np.int64),
        x_val=x[val].astype(np.float32)/255.,y_val=y[val].astype(np.int64),
        x_test=xt[test].astype(np.float32)/255.,y_test=yt[test].astype(np.int64),
        train_indices=fit.astype(np.int64),val_indices=val.astype(np.int64),test_indices=test,
        y_mean=np.zeros(1),y_scale=np.ones(1))
    assert not set(fit)&set(val)
    base.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,**arrays)
    m=dict(dataset=name,task='classification',classes=10,output_width=10,input_width=x.shape[1],source=source,
        raw_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},processed_sha256=sha(cache),
        counts={'train':len(fit),'val':len(val),'test':len(test)},raw_train_count=len(y),raw_test_count=len(yt),
        preprocessing='float32 pixel/255; native resolution and CIFAR channel-first flattening; no augmentation or fitted scaling',
        split_seed=SPLIT_SEED,test_subset_seed=TEST_SUBSET_SEED,loader_sha256=sha(__file__),
        index_namespaces={'train':'official_train','val':'official_train','test':'official_test'},
        class_counts={p:np.bincount(arrays['y_'+p],minlength=10).tolist() for p in ('train','val','test')})
    dump(meta,m)
    return DataBundle(name,'classification',**arrays,metadata=m,classes=10,output_width=10)

def model_folder(name,seed):
    return (ROOT/'results_paper/models' if name in DATASETS[:3] else OUT/'models')/name/f'seed_{seed}'

def load(name,seed):
    b=prepare(name);folder=model_folder(name,seed)
    meta=json.loads((folder/'metadata.json').read_text())
    assert sha(folder/'posterior.npz')==meta['posterior_sha256']
    layers,task,noise=load_posterior(folder/'posterior.npz')
    assert task=='classification'
    if len(b.x_test)>1000:
        idx=balanced_indices(b.y_test,100,TEST_SUBSET_SEED)
        b.x_test=b.x_test[idx];b.y_test=b.y_test[idx];b.test_indices=b.test_indices[idx]
    return b,layers,meta

def train_new():
    import torch
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for name in DATASETS[3:]:
            b=prepare(name)
            for seed in SEEDS:
                print('Training',name,'seed',seed,flush=True)
                config=TrainingConfig(64,40,512,2,seed=seed)
                m=train_model(b,config,model_folder(name,seed))
                print('Completed',name,seed,'best epoch',m['best_epoch'],flush=True)

if __name__=='__main__':train_new()
