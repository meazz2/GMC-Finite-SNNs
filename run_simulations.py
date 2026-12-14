"""Run the simulations in the 49-page manuscript (Python 3.12, CPU).

Install: python -m pip install -r requirements.txt
Check:   python run_simulations.py check
Preview: python run_simulations.py all --dry-run
Run:     python run_simulations.py all

Numbered stages are independently selectable by name or number. Dataset
stages need internet. Training/evaluation can be expensive. Run from a fresh
extraction: no input data, checkpoints or saved results are bundled. Generated
data and outputs remain inside the extraction. Protocol files prevent mixing
changed numerical sources with existing runs. Use another extraction for changes.

01 datasets: MNIST, Fashion-MNIST, Optdigits, KMNIST, CIFAR-10, Concrete, Energy.
02 train: three training seeds for each of the seven datasets.
03 sharpness: scalar sharpness/averaging, covariance concentration, depth.
04 controlled: complete all-ReLU controlled network grid and resolution checks.
05 scalar-controls: folded-Gaussian and Gaussian-product controls, five seeds.
06 regression: Concrete and two-output Energy covariance/propagation checks.
07 classification: five-dataset validation selection, test and construction time.
08 stress: prespecified parameter-uncertainty stress, then selected-law stress.
09 resolution: integration resolution and repeated stochastic construction.
10 full-w2: empirical full-dimensional classification transport comparisons.
11 predictive-diagnostics: numeric decision/NLL allowances from generated data.

Shared numerical routines are in gaussian_snn/. Study code is in experiments/.
Scalar-control table comparisons use the original_b32 metric rows (budget 32).
New training produces fresh fitted laws; historical timing is hardware dependent.
No manuscript, prose generation, editorial or submission scripts are included.
"""
import argparse,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
STAGES=['datasets','train','sharpness','controlled','scalar-controls','regression','classification','stress','resolution','full-w2','predictive-diagnostics']

def commands(stage):
 if stage=='datasets':return [['-m','experiments.prepare_datasets']]
 if stage=='train':return [['-m','experiments.train_models','--datasets','mnist','fashion_mnist','optdigits','concrete','energy','--seeds','0','1','2'],['-m','experiments.classification_data']]
 if stage=='sharpness':
  prefix=[] if (ROOT/'results_sharpness_averaging/protocol.json').exists() else [['-m','experiments.synthetic_studies','freeze']]
  return prefix+[['-m','experiments.synthetic_studies','run','--phase',p] for p in ['scalar','covariance','depth']]
 if stage=='controlled':return [['-m','experiments.controlled_networks']+([] if (ROOT/'results_networks/controlled/protocol.json').exists() else ['--freeze'])+['--run']]
 if stage=='scalar-controls':return [['-m','experiments.scalar_controls']]
 if stage=='regression':return [['-m','experiments.regression_benchmark']]
 if stage=='classification':return [['-m','experiments.classification_benchmark',p] for p in ['verify','freeze','validation','test','timing']]
 if stage=='stress':return [['-m','experiments.classification_benchmark','stress'],['-m','experiments.classification_selected_stress']]
 if stage=='resolution':return [['-m','experiments.classification_benchmark','resolution']]
 if stage=='full-w2':return [['-m','experiments.classification_full_w2','--workers','1']]
 if stage=='predictive-diagnostics':return [['-m','experiments.predictive_diagnostics']]

def check():
 import ast,importlib
 for folder in ['gaussian_snn','experiments']:
  for path in sorted((ROOT/folder).glob('*.py')):
   ast.parse(path.read_text(encoding='utf-8'));importlib.import_module(folder+'.'+path.stem)
 from experiments.controlled_networks import self_checks
 from experiments.synthetic_studies import structural_checks
 from experiments.classification_full_w2 import solver_checks
 from experiments.predictive_diagnostics import self_check
 self_checks();structural_checks();solver_checks();self_check()
 print('All module imports and numerical self-checks passed.')

def main():
 parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 parser.add_argument('stage',choices=['all','check',*STAGES,*[str(i) for i in range(1,12)]])
 parser.add_argument('--dry-run',action='store_true',help='Print commands without downloading, training or running experiments.')
 args=parser.parse_args()
 if args.stage=='check':
  if args.dry_run:print('Import modules and run numerical self-checks; no datasets required.')
  else:check()
  return
 stage=STAGES[int(args.stage)-1] if args.stage.isdigit() else args.stage
 for name in (STAGES if stage=='all' else [stage]):
  print(f'\n{STAGES.index(name)+1:02d} {name}',flush=True)
  for cmd in commands(name):
   print('python '+' '.join(cmd),flush=True)
   if not args.dry_run:subprocess.run([sys.executable,*cmd],cwd=ROOT,check=True)

if __name__=='__main__':main()
