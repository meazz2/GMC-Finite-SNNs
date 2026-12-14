"""Numerical decision and NLL allowance diagnostics from generated probabilities."""
import numpy as np
import pandas as pd
from experiments.classification_data import OUT,DATASETS,SEEDS

def predictive_diagnostics(probabilities,labels,bound):
 p=np.asarray(probabilities,float);y=np.asarray(labels,int);b=np.asarray(bound,float)
 assert p.ndim==2 and len(p)==len(y)==len(b)
 assert np.isfinite(p).all() and np.isfinite(b).all() and (b>=0).all()
 assert (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-12)
 ordered=np.sort(p,axis=1);margin=ordered[:,-1]-ordered[:,-2]
 delta=b/(2*np.sqrt(2));py=p[np.arange(len(y)),y];finite=py>delta
 upper=np.full(len(b),np.nan);upper[finite]=-np.log1p(-delta[finite]/py[finite])
 return pd.DataFrame(dict(refined=b,delta=delta,margin=margin,label_probability=py,decision_qualifies=margin>2*delta,nll_finite=finite,nll_upper=upper))

def self_check():
 a=predictive_diagnostics([[.75,.25],[.5,.5]],[0,1],[0,0])
 assert a.decision_qualifies.tolist()==[True,False] and a.nll_finite.all() and (a.nll_upper==0).all()
 a=predictive_diagnostics([[1.,0.],[.75,.25]],[0,1],[np.sqrt(2),1])
 assert not a.decision_qualifies.any() and a.nll_finite.tolist()==[True,False]

def main():
 self_check();rows=[]
 for name in DATASETS:
  for seed in SEEDS:
   folder=OUT/'test'/f'{name}_{seed}';bounds=pd.read_csv(folder/'bounds.csv').sort_values('position')
   assert np.array_equal(bounds.position,np.arange(1000))
   with np.load(folder/'probabilities.npz') as a:frame=predictive_diagnostics(a['gmc'],a['labels'],bounds.refined)
   frame.insert(0,'position',bounds.position.to_numpy());frame.insert(0,'seed',seed);frame.insert(0,'dataset',name);rows.append(frame)
 data=pd.concat(rows,ignore_index=True);dest=OUT/'predictive_diagnostics';dest.mkdir(parents=True,exist_ok=True)
 data.to_csv(dest/'per_input.csv',index=False)
 summary=data.groupby(['dataset','seed']).agg(decision_fraction=('decision_qualifies','mean'),finite_nll_fraction=('nll_finite','mean'),mean_delta=('delta','mean'),median_delta=('delta','median')).reset_index()
 summary.to_csv(dest/'per_seed.csv',index=False);print(summary.to_string(index=False))

if __name__=='__main__':main()
