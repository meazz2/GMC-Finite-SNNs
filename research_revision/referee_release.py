"""Build a self-contained numerical-replay supplement for referee revision 1.1.0."""
from pathlib import Path
import json,shutil,zipfile
import numpy as np
from research_revision.data import ROOT,OUT,DATASETS,SEEDS,sha,dump,balanced_indices,TEST_SUBSET_SEED,model_folder

VERSION='1.1.0'

def prepare_inputs():
    p=json.loads((OUT/'protocol.json').read_text());dest=OUT/'repro_inputs';dest.mkdir(exist_ok=True)
    for name in DATASETS:
        source=(ROOT/'results_paper/datasets' if name in DATASETS[:3] else OUT/'datasets')/name
        with np.load(source/'processed.npz') as d:
            xv=d['x_val'];yv=d['y_val'];xt=d['x_test'];yt=d['y_test'];indices=d['test_indices']
        if len(yt)>1000:
            take=balanced_indices(yt,100,TEST_SUBSET_SEED);xt=xt[take];yt=yt[take];indices=indices[take]
        positions=np.array(p['positions'][name]['validation'])
        for s in SEEDS:
            with np.load(OUT/'test'/f'{name}_{s}'/'probabilities.npz') as a:assert np.array_equal(yt,a['labels'])
        np.savez_compressed(dest/f'{name}.npz',x_validation=xv[positions],y_validation=yv[positions],
          validation_positions=positions,x_test=xt,y_test=yt,source_test_indices=indices,
          fidelity_positions=np.array(p['positions'][name]['fidelity']))
    name='mnist';s=0;position=min(p['positions'][name]['fidelity'])
    archive=OUT/'test'/f'{name}_{s}'/f'fidelity_{position:04d}.npz'
    dump(dest/'smoke_case.json',dict(dataset=name,seed=s,position=position,
      archive=str(archive.relative_to(ROOT)).replace('\\','/'),archive_sha256=sha(archive)))

def files_for_release():
    files=set()
    for directory in (ROOT/'research_revision',ROOT/'rank_adaptive_snn'):
        files.update(directory.glob('*.py'))
    files.add(ROOT/'research_revision/requirements.txt')
    files.update(p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.json','.csv') and '.pending' not in p.name and p.name!='delivery_manifest.json')
    for name in DATASETS:
        for s in SEEDS:
            files.add(OUT/'test'/f'{name}_{s}'/'probabilities.npz')
            for filename in ('posterior.npz','metadata.json','history.json'):files.add(model_folder(name,s)/filename)
        files.add(OUT/'repro_inputs'/f'{name}.npz')
        if name in DATASETS[:3]:files.add(ROOT/'results_paper/datasets'/name/'metadata.json')
    smoke=json.loads((OUT/'repro_inputs/smoke_case.json').read_text());files.add(ROOT/smoke['archive'])
    inherited=[ROOT/'results_jmlr/controlled/grid_results.csv',ROOT/'results_jmlr/controlled/run_manifest.json',
       ROOT/'results_jmlr/regression/metrics.json',ROOT/'results_jmlr/regression/protocol.json',ROOT/'results_paper/simulations/metrics.json']
    inherited += [ROOT/'results_sharpness_averaging'/n for n in ('width_population.csv','width_resolution.csv','noise_population.csv','noise_resolution.csv','covariance_results.csv','covariance_resolution.csv','depth_results.csv','depth_resolution.csv','protocol.json','manifest.json')]
    files.update(inherited)
    for folder,names in [(ROOT/'output/paper/gmc_full_experiments_jmlr',('gmc_full_experiments_jmlr.tex','references.bib','jmlr2e.sty')),
       (ROOT/'output/paper/gmc_jmlr_five_datasets',('gmc_jmlr_five_datasets.tex','references.bib','gmc_jmlr_five_datasets.bbl','jmlr2e.sty')),
       (ROOT/'paper/gmc_wasserstein_jmlr_v2',('references.bib',))]:
        files.update(folder/n for n in names)
    files.update((ROOT/'output/paper/gmc_jmlr_five_datasets/figures').glob('*.pdf'))
    files.add(ROOT/'output/pdf/gmc_jmlr_five_datasets.pdf')
    return sorted(files)

README='''Gaussian moment closure reproducibility supplement
Version 1.1.0 dated 19 October 2026

This self-contained supplement contains the fifteen fitted classifier
parameter laws, all five fixed evaluation subsets, the original numerical
implementation, selections, validation records, test summaries, inputwise
predictive diagnostics, and sources producing the manuscript tables.

Use Python 3.12 and the pinned packages in research_revision/requirements.txt.
From the extracted supplement root, run these commands in order:

  python -m research_revision.reproduce --verify
  python -m research_revision.reproduce --tables
  python -m research_revision.reproduce --smoke
  python -m research_revision.reproduce --validation --dataset mnist --seed 0 --points 1

Verification checks the SHA256 manifest. Table replay recomputes the referee
diagnostics and rebuilds the complete manuscript source and four vector
figures from the saved numerical records. It does not rerun model training,
network-reference sampling, or machine-dependent timing. The smoke check
constructs all five selected approximations from the retained MNIST network
and fixed input, compares their law arrays against a retained example, and
recomputes its sliced-distance and predictive metrics. It uses the same
declared seeds and numerical settings as the reported experiment.
The validation check independently reconstructs all 23 configurations and
both network-reference streams for the chosen fixed validation input, then
compares the scores with their saved rows. Set --points 30 and choose each
dataset and training seed to check the complete saved validation grid.
This command checks scoring, not historical hardware-dependent runtimes.

To compile the manuscript, change to output/paper/gmc_jmlr_five_datasets,
then run pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX on gmc_jmlr_five_datasets.
The official unmodified jmlr2e style and compiled bibliography are included.

The original 14-pair Adams comparison implements the grid-signature branch
and means-only Lloyd compression, with numerical choices and departures
documented in Appendix H. It is our NumPy reimplementation. Grid preprocessing
and reused layer constants are excluded from warm construction timings.
All 115 evaluated dataset/configuration entries, including settings over
100 ms, are retained. The cross-shaped alternative is not part of this grid.

Probability and margin calculations are plug-in diagnostics of ideal bounds.
The allowances and predictive integrals are ordinary floating-point results,
not interval-enclosed certificates. Predictive conditions with a rigorously
bounded integration error use the additional allowance stated in the paper.

Saved metrics are sufficient to reproduce all reported tables and figures.
The supplement includes one complete retained law/reference example for the
fresh-construction check. The remaining large per-input reference archives,
raw downloads, and optimizer states are omitted. Fixed evaluation inputs and
trained parameter laws allow independent fresh sampling via the included
network functions; fresh draws and timings need not equal saved measurements.
Dataset origins, splits, normalization and source checksums are in the dataset
metadata and manuscript. The examples use public MNIST, Fashion-MNIST,
Optdigits, KMNIST, and CIFAR-10 data; the two retained regression result tables
use Concrete and Energy as described in the paper.

Implementation and input snapshots are identified by FILE_MANIFEST.json.
No credentials, private app settings, or training optimizer checkpoints are
included. This supplement accompanies the manuscript; it does not claim a
public repository or archival DOI.
'''

def build():
    prepare_inputs()
    stage=ROOT/'output/supplements'/f'gmc_reproducibility_{VERSION}'
    stage.mkdir(parents=True,exist_ok=True)
    files=files_for_release()
    for source in files:
        assert source.exists(),source
        dest=stage/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    (stage/'README.txt').write_text(README,encoding='utf-8')
    manifest=dict(version=VERSION,date='2026-10-19',files={str(p.relative_to(stage)).replace('\\','/'):sha(p) for p in [stage/f.relative_to(ROOT) for f in files]+[stage/'README.txt']})
    dump(stage/'FILE_MANIFEST.json',manifest)
    archive=stage.with_suffix('.zip')
    # A dotted version is part of the directory name, not a filename suffix.
    archive=stage.parent/(stage.name+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(stage.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(stage))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('Versioned supplement:',archive,'files',len(manifest['files']),'bytes',archive.stat().st_size,flush=True)

if __name__=='__main__':build()
