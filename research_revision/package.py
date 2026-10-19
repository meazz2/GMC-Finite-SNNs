"""Package verified LaTeX and compact scientific records after compilation."""
from pathlib import Path
import json,hashlib,zipfile,shutil,re
from research_revision.data import ROOT,OUT,DATASETS,SEEDS,sha,dump,model_folder

def run():
    source=ROOT/'output/paper/gmc_jmlr_five_datasets'
    pdf=ROOT/'output/pdf/gmc_jmlr_five_datasets.pdf'
    logfile=pdf.with_suffix('.log')
    log=logfile.read_text(encoding='utf-8',errors='replace')
    assert not re.search(r'Overfull|undefined|multiply defined|LaTeX Warning|Package natbib Warning|^!',log,re.M)
    assert pdf.exists() and pdf.stat().st_size>100000
    tex=(source/'gmc_jmlr_five_datasets.tex').read_text(encoding='utf-8')
    figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',tex)
    assert len(figures)==4 and all((source/p).exists() for p in figures)
    assert sha(source/'jmlr2e.sty')==sha(ROOT/'output/paper/gmc_full_experiments_jmlr/jmlr2e.sty')
    shutil.copy2(pdf.with_suffix('.bbl'),source/'gmc_jmlr_five_datasets.bbl')
    audit=json.loads((OUT/'audit_final.json').read_text())
    full_audit=json.loads((OUT/'full_w2_manifest.json').read_text())
    assert full_audit['rows']==2250 and full_audit['selected_laws_unchanged']
    assert full_audit['code_sha256']==sha(ROOT/'research_revision/full_w2.py')
    assert full_audit['protocol_sha256']==sha(OUT/'full_w2_protocol.json')
    for name,value in full_audit['files'].items():assert sha(ROOT/name)==value
    (source/'README.txt').write_text('''JMLR manuscript: consolidated experiments and five classification datasets
========================================================================
Main source: gmc_jmlr_five_datasets.tex
Compile using pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX; or latexmk -pdf.
The compiled .bbl, bibliography database, official unmodified jmlr2e.sty,
and all four vector figures are included.

This uses the official JMLR preprint/manuscript option. For acceptance,
remove [preprint] and fill the editor-supplied publication metadata.
The supplied three-author list and corresponding-author details are retained.
A fourth-author block remains commented at the end of the author list.
Author-supplied funding and conflict declarations remain marked in the source.

Five classification datasets: MNIST, Fashion-MNIST, Optdigits, KMNIST,
CIFAR-10. Two retained regression tasks: Concrete and Energy.
The new benchmark uses 15 trained posterior networks, 1000 test inputs per
network, five approximation families, and validation-only configuration
choices. Controlled sharpness and covariance studies are consolidated.

The full ten-dimensional empirical W2 follow-up uses ten class-balanced
inputs per posterior network, all five selected approximation families,
and 512, 1024, and 2048 samples. It solves unregularized squared-Euclidean
linear assignment, with independent reference-repeat distances and a
sample-resolution appendix. The numerical audit verifies 2250 score rows.

Removed overlapping Gaussian/rectification controls, the old allowance-only
rate sweep, the exact scalar switching experiment and its signature appendix,
and the correlated switching/fallback study. Kept distinct folded-support and
Gaussian-product failure cases. All original results remain in the workspace.

Corrections include single-pass GMC timing, explicit timing-subset eligibility,
predictive versus distributional scope, contrast-logit fidelity, independent
reference scales, uncertainty perturbations, and repeated scoring diagnostics.
Scalar population calculations are distinguished from empirical sliced scores;
ordinary numerical bounds are not described as interval certificates.
''',encoding='utf-8')
    files=[source/'gmc_jmlr_five_datasets.tex',source/'references.bib',source/'gmc_jmlr_five_datasets.bbl',source/'jmlr2e.sty',source/'README.txt',*[source/p for p in figures]]
    response=source/'gmc_response_to_referee.tex'
    if response.exists():files.append(response)
    manifest=dict(format='Official unmodified JMLR jmlr2e manuscript/preprint style',
      authors=['Mohammed El-Amine Azz','Antonello Maruotti','Emilio Porcu'],
      datasets=list(DATASETS),posterior_networks=15,test_method_input_records=75000,
      full_empirical_w2_records=2250,full_empirical_w2_maximum_samples=2048,
      full_empirical_w2_protocol_sha256=sha(OUT/'full_w2_protocol.json'),
      pdf_sha256=sha(pdf),report_sha256=sha(ROOT/'research_revision/report.py'),
      files={str(p.relative_to(source)).replace('\\','/'):sha(p) for p in files})
    dump(source/'manifest.json',manifest);files.append(source/'manifest.json')
    zipname=ROOT/'output/paper/gmc_jmlr_five_datasets_latex.zip'
    with zipfile.ZipFile(zipname,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(source))
    with zipfile.ZipFile(zipname) as z:assert z.testzip() is None
    # Retain all numerical tables and run hashes; leave large sample archives local.
    recordfiles=sorted(p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.csv','.json') and '.pending' not in p.name and p.name!='delivery_manifest.json')
    recordfiles+=sorted((ROOT/'research_revision').glob('*.py'))+sorted((ROOT/'rank_adaptive_snn').glob('*.py'))
    recordfiles.append(ROOT/'research_revision/requirements.txt')
    for name in DATASETS:
        for seed in SEEDS:
            recordfiles.extend([model_folder(name,seed)/'posterior.npz',model_folder(name,seed)/'metadata.json',model_folder(name,seed)/'history.json'])
    inherited=[ROOT/'results_jmlr/controlled/grid_results.csv',ROOT/'results_jmlr/controlled/run_manifest.json',
       ROOT/'results_jmlr/regression/metrics.json',ROOT/'results_jmlr/regression/protocol.json',ROOT/'results_paper/simulations/metrics.json']
    inherited += [ROOT/'results_sharpness_averaging'/n for n in ('width_population.csv','width_resolution.csv','noise_population.csv','noise_resolution.csv','covariance_results.csv','covariance_resolution.csv','depth_results.csv','depth_resolution.csv','protocol.json','manifest.json')]
    recordfiles+=inherited
    recordfiles=sorted(set(recordfiles))
    recordmanifest={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in recordfiles}
    dump(OUT/'delivery_manifest.json',dict(files=recordmanifest,large_samples='Retained locally; not included in compact records archive',
       code_state='Registered scientific sources preserved; reporting and packaging hashes recorded separately'))
    archive=OUT/'experiment_records.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in recordfiles+[OUT/'delivery_manifest.json']:z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('Verified LaTeX:',zipname)
    print('Verified compact records:',archive)

if __name__=='__main__':run()
