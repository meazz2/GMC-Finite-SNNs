from .synthetic_utils import *
OUT=ROOT/'results_sharpness_averaging'

def scalar_studies(spec):
    rows=[];res=[];pop=[]
    nmax=max(spec['reference_resolutions'])
    for n in spec['widths']:
        pair=[]
        for order in spec['population_orders']:
            mu,sd,w=width_mixture(n,order)
            value,p,q,wt=quantile_distance(mu,sd,w,0.,1.,order)
            pair.append(value)
        pop.append(dict(width=n,population_w2_low=pair[0],population_w2_high=pair[1],population_resolution_change=abs(pair[1]-pair[0]),residual_refined=np.sqrt(2),conditional=width_cond(n),analytic_cond_upper=np.sqrt(2/n)))
        for seed in spec['seeds']:
            targets=[]
            for stream in (0,1):
                rng=np.random.default_rng(np.random.SeedSequence([681013,1,n,seed,stream]))
                targets.append(np.sqrt(rng.chisquare(n,nmax)/n)*rng.normal(size=nmax))
            np.savez_compressed(OUT/'samples'/f'width_n{n}_s{seed}.npz',target0=targets[0],target1=targets[1])
            for count in spec['reference_resolutions']:
                a,b=targets[0][:count],targets[1][:count]
                ea,eb=empirical_gaussian(a,0.,1.),empirical_gaussian(b,0.,1.)
                res.append(dict(width=n,seed=seed,count=count,w2_mean=(ea+eb)/2,repeat=repeat(a,b),population_estimate=pair[-1]))
        table(OUT/'width_population.csv',pop);table(OUT/'width_resolution.csv',res)
        print('Width',n,'population distance',pair[-1],'quadrature change',abs(pair[-1]-pair[0]),flush=True)
    pop=[];res=[]
    for case in ('identity','positive_relu','boundary'):
        for index,e in enumerate(spec['epsilons']):
            mean,var=noise_moments(e,case)
            if case=='boundary':
                coeff=np.sqrt(1-1/np.pi-np.sqrt(.5-1/(2*np.pi)))
                pair=[coeff*e]*2;ref=coeff*e;basic=e*np.sqrt(2*(.25-1/(2*np.pi)));low=ref
            else:
                pair=[]
                for order in spec['population_orders']:
                    mu,sd,w=noise_mixture(e,case,order)
                    value,*_=quantile_distance(mu,sd,w,(mean-1)/e,var/(e*e),order)
                    pair.append(value*e)
                if case=='identity':R=e**4;K=3*e*e
                else:
                    u,second_var=noise_moments(e,'positive_relu');a=1/e;p0=ndtr(a);f=np.exp(-a*a/2)/np.sqrt(2*np.pi)
                    av=(1+e*e)*p0+e*f-u*u
                    R=av-e*e*p0*p0+e*e*av;K=e*e*p0*p0+e*e*u*u+e*e
                ref=np.sqrt(max(0.,R)+(np.sqrt(max(0.,K+R))-np.sqrt(max(0.,K)))**2);basic=np.sqrt(2*max(0.,R))
                low=e*np.exp(-.5-1/(1+e*e))/np.sqrt(1+e*e)*abs(np.sin(e/(1+e*e)))
                if case=='positive_relu':low=max(0.,low-2*e*np.sqrt((1+e*e)/2)*np.exp(-1/(4*e*e)))
            pop.append(dict(case=case,epsilon=e,population_w2_low=pair[0],population_w2_high=pair[1],population_resolution_change=abs(pair[1]-pair[0]),w2_over_epsilon_squared=pair[1]/e**2,refined=ref,basic=basic,finite_epsilon_lower=low))
            for seed in spec['seeds']:
                targets=[]
                for stream in (0,1):
                    rng=np.random.default_rng(np.random.SeedSequence([681013,2,index,seed,stream]))
                    T=rng.normal(size=nmax)
                    if case=='boundary':y=np.maximum(e*T,0.)
                    else:
                        a=1+e*T
                        if case=='positive_relu':a=np.maximum(a,0.)
                        y=(1+e*rng.normal(size=nmax))*a+e*rng.normal(size=nmax)
                    targets.append(y)
                np.savez_compressed(OUT/'samples'/f'noise_{case}_e{index}_s{seed}.npz',target0=targets[0],target1=targets[1])
                for count in spec['reference_resolutions']:
                    a,b=targets[0][:count],targets[1][:count];ea=empirical_gaussian(a,mean,var);eb=empirical_gaussian(b,mean,var)
                    res.append(dict(case=case,epsilon=e,seed=seed,count=count,w2_mean=(ea+eb)/2,repeat=repeat(a,b),population_estimate=pair[-1]))
            table(OUT/'noise_population.csv',pop);table(OUT/'noise_resolution.csv',res)
            print('Noise',case,e,'population distance',pair[-1],'ratio/eps^2',pair[-1]/e**2,flush=True)
