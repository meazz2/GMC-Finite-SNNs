"""Register and execute the three sharpness/averaging studies; no training required."""
from pathlib import Path
import argparse,platform,sys,time,json
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.synthetic_utils import *
from experiments.scalar_sharpness import scalar_studies
from experiments.covariance_depth import covariance_study,depth_study,case,network,propagate
import scipy
OUT=ROOT/'results_sharpness_averaging'
SOURCES=[ROOT/'experiments'/x for x in ('synthetic_utils.py','scalar_sharpness.py','covariance_depth.py','synthetic_studies.py')]
SPEC={
 'widths':[1,2,4,8,16,32,64,128,256,1024],
 'epsilons':[2.**-j for j in range(1,9)],
 'seeds':[101,202,303],
 'reference_resolutions':[16384,65536,262144,1048576],
 'population_orders':[512,1024],
 'population_method':'Gaussian-mixture CDF quadrature and monotone inverse-CDF bisection; Gaussian-Legendre quantile integration. Width variance integration uses log-chi-square at tail probabilities 1e-14; noise identity uses Hermite; ReLU splits at its activation threshold. Order doubling diagnoses numerical resolution, not interval certification.',
 'conditional_widths':[4,16,64],
 'conditional_counts':[512,2048,8192],
 'conditional_scrambles':3,
 'conditional_reference_resolutions':[4096,16384,65536],
 'projection_directions':16,
 'depth_widths':[4,16], 'depths':[1,2,4],
 'depth_noise':[.05,.3], 'depth_correlations':[0.,.5,1.],
 'depth_reference_resolutions':[4096,16384,65536],
 'depth_cond_count':1024,'depth_cond_scrambles':3,
 'decision_correlations':[0.,.25,.5,1.],
 'decision_reference_resolutions':[16384,65536,262144],
 'decision_cond_count':8192,
 'tolerances':[.025,.05,.1,.2,.4], 'fallback_counts':[4096,65536],
 'timing_repetitions':7,
 'reporting':'All cells retained. Scalar empirical-to-continuous-Gaussian W2 uses exact quantile-bin integration in floating point. Multivariate distances are empirical sliced distances with 16 fixed directions, not full population W2. Independent references and nested prefixes are reported without floor subtraction. Three seeds describe independent streams/network templates, not an ensemble.',
 'conditional_estimation':'Three independently scrambled Sobol Gaussian parameter integrations. The target moment covariance is formed analytically, not estimated from the same parameter draws. Scramble SD is descriptive, not a deterministic upper bound.',
 'analytic_conditional_upper':'Bures^2(Ctheta,Cbar) <= ||Ctheta-Cbar||_F^2/lambda_min(Cbar) on its support, and <= tr(Ctheta)+tr(Cbar). Gaussian quadratic-form variance computes the numerator analytically. Evaluated in floating point; not an interval certificate. Combined analytic local upper takes min with residual-refined.',
 'decision_design':'W has covariance [(1-rho)I+rho11^T]/n and mean zero, Z~N(0,I). Conditional variance is (1-rho)/n*chi2_(n-1)+(rho+(1-rho)/n)*chi2_1. Gaussian acceptance uses residual, combined analytic, or conditional-estimate allowances; always-Gaussian is a control. Fallback is an independent empirical distribution at the declared count and has no certified tolerance guarantee. Unnecessary rejection is identified only against deterministic population numerical estimates available at rho=0 or rho=1; others retain empirical diagnostics.',
 'resources':'Warm randomized serial job order; one BLAS thread; seven repetitions. Report moments/residual evaluation, analytic covariance-fluctuation upper evaluation, and Sobol conditional expectation separately. Tracemalloc peak tracked allocations are measured in a separate phase and do not equal process RSS or include all BLAS buffers. Retained Gaussian arrays use 8*(r+r^2) bytes.',
 'coupling':'Identity and positive-ReLU scalar references share random streams for paired comparison; reference streams and seed replicates are independent. Depth templates share means across rho/tau and activation; depths are not nested.'
}

def structural_checks():
    self_checks()
    # Independent matrix quadratic-form derivation checks the covariance fluctuation identity.
    M=np.array([[.3,-.2],[.1,.6]]);B=np.array([[1.,-.4],[.2,1.]]);C=np.array([[1.,.2],[.2,.5]]);tau=.7;rho=.4;r,d=M.shape
    a=(1-rho)*tau*tau/d;bb=rho*tau*tau/d
    Sigma=a*np.eye(r*d)+bb*np.outer(B.ravel(),B.ravel());mu=M.ravel();v=0.
    for o in range(r):
     for p in range(r):
      Q=np.zeros((r*d,r*d));Q[o*d:(o+1)*d,p*d:(p+1)*d]+=C/2;Q[p*d:(p+1)*d,o*d:(o+1)*d]+=C/2
      v+=2*np.trace(Q@Sigma@Q@Sigma)+4*mu@Q@Sigma@Q@mu
    _,vv,_=analytic_cond_upper(M,B,C,tau,rho)
    assert abs(v-vv)<1e-12,(v,vv)
    example=propagate(4,network(4,2,'mixed',.05,.5,101),SPEC,101)
    assert example[4]<=example[3]+1e-12 and np.linalg.eigvalsh(example[1])[0]>=-1e-12
    print('Quadratic-form variance and combined recurrence checks passed',flush=True)

def freeze():
    OUT.mkdir(exist_ok=True);(OUT/'samples').mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():raise RuntimeError('Protocol already exists; cannot overwrite')
    structural_checks()
    data=dict(SPEC,registered_utc=datetime.now(timezone.utc).isoformat(),source_sha256={str(x.relative_to(ROOT)):sha(x) for x in SOURCES},python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),processor=platform.processor(),blas_threads=1)
    dump(OUT/'protocol.json',data)
    print('Protocol registered before full experiment runs',flush=True)

def run(phase):
    spec=json.loads((OUT/'protocol.json').read_text())
    for name,h in spec['source_sha256'].items():assert sha(ROOT/name)==h,'Source changed after registration: '+name
    phases={'scalar':scalar_studies,'covariance':covariance_study,'depth':depth_study}
    selected=list(phases) if phase=='all' else [phase]
    for name in selected:
        done=OUT/f'{name}_complete.json'
        if done.exists():print('Reusing completed phase',name,flush=True);continue
        start=time.perf_counter();phases[name](spec)
        dump(done,dict(completed_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start,protocol_sha256=sha(OUT/'protocol.json')))
        print('Completed phase',name,'seconds',time.perf_counter()-start,flush=True)
    if all((OUT/f'{x}_complete.json').exists() for x in phases):
        dump(OUT/'manifest.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),source_sha256=spec['source_sha256'],result_sha256={str(x.relative_to(OUT)):sha(x) for x in sorted(OUT.glob('*.csv'))},sample_sha256={str(x.relative_to(OUT)):sha(x) for x in sorted((OUT/'samples').glob('*.npz'))},scope='Numerical population estimates, empirical distances, and floating-point analytic upper-bound evaluations; no posterior retraining or new real-data claims.'))
        print('All three synthetic experiment groups completed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['freeze','run','selfcheck']);parser.add_argument('--phase',default='all',choices=['all','scalar','covariance','depth']);args=parser.parse_args()
    if args.command=='freeze':freeze()
    elif args.command=='selfcheck':structural_checks()
    else:run(args.phase)
