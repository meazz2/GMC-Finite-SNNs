from .synthetic_utils import *
OUT=ROOT/'results_sharpness_averaging'
CASE_NAMES=['isotropic','nonzero_mean','weight_bias_correlation','anisotropic_vector','singular_input','shared_factor','partial_factor']

def case(name,d,seed):
    rng=np.random.default_rng(np.random.SeedSequence([681013,3,d,seed,CASE_NAMES.index(name)]))
    r=1 if name in ('isotropic','shared_factor','partial_factor') else (4 if name in ('anisotropic_vector','singular_input') else 2)
    C=np.eye(d);m=np.zeros(d);M=np.zeros((r,d));b=np.zeros(r);B=np.ones((r,d));tau=1.;rho=0.;bs=0.
    if name in ('nonzero_mean','weight_bias_correlation'):
        C=np.diag(np.linspace(.25,2,d));m=np.linspace(-.5,.5,d);M=rng.normal(size=(r,d));M*=.7/np.linalg.norm(M,2);b=np.linspace(-.1,.1,r);tau=.4;bs=.2
        rho=.5 if name=='weight_bias_correlation' else 0.
    if name=='anisotropic_vector':
        C=np.diag(np.geomspace(.05,2,d));M=rng.normal(size=(r,d));M*=.4/np.linalg.norm(M,2)
    if name=='singular_input':
        Q,_=np.linalg.qr(rng.normal(size=(d,2)));C=d/2*Q@Q.T;m=rng.normal(size=d)*.1
        M=rng.normal(size=(r,d));M*=.4/np.linalg.norm(M,2);tau=.6;rho=.5;bs=.1
    if name=='shared_factor':rho=1.
    if name=='partial_factor':rho=.5
    return M,b,C,m,B,tau,rho,bs

def targets(params,count,seed):
    M,b,C,m,B,tau,rho,bs=params;rng=np.random.default_rng(seed);root=psdroot(C);result=[]
    for start in range(0,count,8192):
        x=m+rng.normal(size=(min(8192,count-start),len(m)))@root.T
        result.append(sample_affine(x,M,b,B,tau,rho,bs,rng))
    return np.vstack(result)

def covariance_study(spec):
    rows=[];resolution=[]
    for name in CASE_NAMES:
      for d in spec['conditional_widths']:
       for seed in spec['seeds']:
        params=case(name,d,seed);M,b,C,m,B,tau,rho,bs=params
        mean,cov,basic,ref,_,_,_,_=family_moments(M,b,C,m,B,tau,rho,bs)
        upper,variance,bar=analytic_cond_upper(M,B,C,tau,rho)
        all_cost=[];neg=0;mineig=0.
        for scramble in range(spec['conditional_scrambles']):
            costs,diag=conditional_costs(M,B,C,tau,rho,max(spec['conditional_counts']),681013+seed+13*d+scramble)
            all_cost.append(costs);neg+=diag['negative_distance_clips'];mineig=min(mineig,diag['minimum_bures_eigenvalue'])
        for count in spec['conditional_counts']:
            estimates=[float(np.mean(v[:count])) for v in all_cost]
            resolution.append(dict(case=name,width=d,seed=seed,count=count,conditional_squared_mean=float(np.mean(estimates)),scramble_sd_squared=float(np.std(estimates,ddof=1)),analytic_upper=upper))
        cond=float(np.sqrt(np.mean([np.mean(v) for v in all_cost])))
        n=max(spec['conditional_reference_resolutions']);a=targets(params,n,np.random.SeedSequence([681013,4,d,seed,CASE_NAMES.index(name),0]));bb=targets(params,n,np.random.SeedSequence([681013,4,d,seed,CASE_NAMES.index(name),1]))
        ea,eb,rr=projected_scores(a,bb,mean,cov,spec['projection_directions'])
        cell=f'{name}_d{d}_s{seed}';np.savez_compressed(OUT/'samples'/f'cov_{cell}.npz',target0=a,target1=bb,M=M,C=C,m=m,b=b,B=B)
        for count in spec['conditional_reference_resolutions']:
            x,y,z=projected_scores(a[:count],bb[:count],mean,cov,spec['projection_directions'])
            resolution.append(dict(case=name,width=d,seed=seed,count=count,reference_w2_mean=(x+y)/2,reference_repeat=z))
        rows.append(dict(case=name,width=d,output_dim=len(mean),seed=seed,basic=basic,refined=ref,conditional_estimate=cond,conditional_analytic_upper=upper,combined_estimate=min(ref,cond),combined_analytic_upper=min(ref,upper),distance=(ea+eb)/2,reference_repeat=rr,distance_kind='full_scalar' if len(mean)==1 else f'empirical_sliced_{spec["projection_directions"]}_directions',conditional_covariance_variance=variance,negative_distance_clips=neg,minimum_bures_eigenvalue=mineig))
        table(OUT/'covariance_results.csv',rows);table(OUT/'covariance_resolution.csv',resolution)
       print('Covariance',name,d,'completed',flush=True)

def network(width,depth,activation,tau,rho,seed):
    rng=np.random.default_rng(np.random.SeedSequence([681013,5,width,depth,seed]))
    layers=[];dims=[width]*depth+[1]
    for k,(d,r) in enumerate(zip(dims[:-1],dims[1:])):
        M=rng.normal(size=(r,d));M*=.8/np.linalg.norm(M,2);b=rng.normal(size=r)*.1;B=np.ones((r,d));bs=.2*tau
        act='identity' if activation=='identity' or k%2==0 else 'relu'
        # A mixed depth-one network must contain its nonlinear step.
        if activation=='mixed' and depth==1:act='relu'
        layers.append((M,b,B,tau,rho,bs,act))
    return layers

def propagate(width,layers,spec,seed,tight=False):
    m=np.ones(width)*.5;C=np.eye(width)*.15**2
    ref=basic=comb=plug=0.;details=[]
    for k,(M,b,B,tau,rho,bs,act) in enumerate(layers):
        oldm,oldC=m,C
        m,C,local_basic,local_ref,L,K,R,diag=family_moments(M,b,oldC,oldm,B,tau,rho,bs,act,tight)
        upper=float('nan');cond=float('nan')
        if act=='identity':
            upper,_,_=analytic_cond_upper(M,B,oldC,tau,rho)
            estimates=[]
            for scramble in range(spec['depth_cond_scrambles']):
                v,_=conditional_costs(M,B,oldC,tau,rho,spec['depth_cond_count'],seed+91*k+scramble)
                estimates.append(np.mean(v))
            cond=float(np.sqrt(np.mean(estimates)))
        comb_local=min(local_ref,upper) if act=='identity' else local_ref
        plug_local=min(local_ref,cond) if act=='identity' else local_ref
        basic=L*basic+local_basic;ref=L*ref+local_ref;comb=L*comb+comb_local;plug=L*plug+plug_local
        details.append(dict(layer=k,activation=act,L=L,local_refined=local_ref,conditional_upper=None if np.isnan(upper) else upper,conditional_estimate=None if np.isnan(cond) else cond,refined_accumulated=ref,combined_upper_accumulated=comb,combined_estimate_accumulated=plug,unconverged_pairs=0 if diag is None else int(diag.unconverged_pairs),minimum_covariance_eigenvalue=float(np.linalg.eigvalsh(C)[0])))
    return m,C,basic,ref,comb,plug,details

def network_targets(width,layers,count,seed):
    rng=np.random.default_rng(seed);result=[]
    for start in range(0,count,8192):
        x=.5+.15*rng.normal(size=(min(8192,count-start),width))
        for M,b,B,tau,rho,bs,act in layers:x=sample_affine(x,M,b,B,tau,rho,bs,rng,act)
        result.append(x[:,0])
    return np.concatenate(result)

def depth_study(spec):
    rows=[];resolution=[];diagnostics=[];n=max(spec['depth_reference_resolutions'])
    for width in spec['depth_widths']:
     for depth in spec['depths']:
      for activation in ('identity','mixed'):
       for tau in spec['depth_noise']:
        for rho in spec['depth_correlations']:
         for seed in spec['seeds']:
            layers=network(width,depth,activation,tau,rho,seed)
            m,C,basic,ref,comb,plug,detail=propagate(width,layers,spec,seed)
            cm,cC,_,cr,cc,cp,cdetail=propagate(width,layers,spec,seed,tight=True)
            a=network_targets(width,layers,n,np.random.SeedSequence([681013,6,width,depth,int(tau*1000),int(rho*100),seed,0]));b=network_targets(width,layers,n,np.random.SeedSequence([681013,6,width,depth,int(tau*1000),int(rho*100),seed,1]))
            cell=f'w{width}_k{depth}_{activation}_t{tau}_r{rho}_s{seed}'
            ea=empirical_gaussian(a,m[0],C[0,0]);eb=empirical_gaussian(b,m[0],C[0,0]);rr=repeat(a,b)
            np.savez_compressed(OUT/'samples'/f'depth_{cell}.npz',target0=a,target1=b)
            rows.append(dict(cell=cell,width=width,depth=depth,activation=activation,tau=tau,rho=rho,seed=seed,basic=basic,refined=ref,combined_analytic_upper=comb,combined_plugin_estimate=plug,distance=(ea+eb)/2,repeat=rr,gmc_sd=float(np.sqrt(C[0,0])),moment_resolution_w2=float(np.hypot(m[0]-cm[0],np.sqrt(C[0,0])-np.sqrt(cC[0,0]))),bound_resolution_change=abs(ref-cr),combined_resolution_change=abs(comb-cc),max_L=max(x['L'] for x in detail)))
            diagnostics.append(dict(cell=cell,layers=detail))
            for count in spec['depth_reference_resolutions']:
                resolution.append(dict(cell=cell,count=count,distance=(empirical_gaussian(a[:count],m[0],C[0,0])+empirical_gaussian(b[:count],m[0],C[0,0]))/2,repeat=repeat(a[:count],b[:count])))
            table(OUT/'depth_results.csv',rows);table(OUT/'depth_resolution.csv',resolution)
         print('Depth grid',len(rows),'completed',flush=True)
    dump(OUT/'depth_layer_diagnostics.json',diagnostics)
