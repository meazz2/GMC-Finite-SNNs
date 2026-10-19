"""Generate the audited, consolidated JMLR manuscript from completed experiments."""
from pathlib import Path
import json,re,shutil,zipfile,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_revision.data import ROOT,OUT,DATASETS,SEEDS,sha,dump
from rank_adaptive_snn.paper_evaluation import expected_calibration_error

DEST=ROOT/'output/paper/gmc_jmlr_five_datasets'
OLD=ROOT/'output/paper/gmc_full_experiments_jmlr'
NAMES={'mnist':'MNIST','fashion_mnist':'Fashion-MNIST','optdigits':'Optdigits','kmnist':'KMNIST','cifar10':'CIFAR-10'}
METHODS={'gmc':'GMC','adams':'Adams GMM','rb':'Conditional Sobol','fit':'Fitted Gaussian','mc':'Direct MC','reference':'Target reference'}

def tab(caption,label,columns,rows,alignment,size='small'):
    return ('\\begin{table}[!htbp]\n\\centering\\'+size+'\n\\begin{tabular}{'+alignment+'}\n\\toprule\n'+
      ' & '.join(columns)+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+
      '\n\\bottomrule\n\\end{tabular}\n\\caption{'+caption+'}\\label{'+label+'}\n\\end{table}\n')

def pm(values,digits=3,mult=1.):
    values=np.asarray(values,dtype=float)*mult
    return '$'+f'{values.mean():.{digits}f}'+r'\pm'+f'{values.std(ddof=1):.{digits}f}'+'$'

def efficiency_summary(per):
    """Ranges of dataset-level means and baseline/GMC ratios for manuscript prose."""
    means=per.groupby(['dataset','family']).mean(numeric_only=True)
    base=means.xs('gmc',level='family')
    facts={}
    for family in ('adams','rb','fit','mc'):
        ratios=means.xs(family,level='family')/base
        for column in ('raw_sw2','construction_ms','integration_ms','compact_bytes'):
            v=ratios[column]
            facts[family+'_'+column]=f'{v.min():.1f}--{v.max():.1f}'
    for column in ('construction_ms','integration_ms'):
        v=base[column]
        facts['gmc_'+column]=f'{v.min():.2f}--{v.max():.2f}'
    return facts

def full_w2_results():
    manifest=json.loads((OUT/'full_w2_manifest.json').read_text())
    assert manifest['rows']==2250 and manifest['selected_laws_unchanged']
    for name,value in manifest['files'].items():assert sha(ROOT/name)==value
    return pd.read_csv(OUT/'full_w2_per_seed.csv')

def full_w2_facts():
    per=full_w2_results()
    means=per[per['count']==2048].groupby(['dataset','family']).mean(numeric_only=True)
    g=means.xs('gmc',level='family');a=means.xs('adams',level='family');ratio=a.full_w2/g.full_w2
    return dict(full_count=str(int((g.full_w2<a.full_w2).sum())),
      full_ratio=f'{ratio.min():.2f}--{ratio.max():.2f}',
      full_mnist_gmc=f'{g.loc["mnist","full_w2"]:.3f}',full_mnist_adams=f'{a.loc["mnist","full_w2"]:.3f}')

def scalar_tables():
    a=ROOT/'results_sharpness_averaging'
    return {name:pd.read_csv(a/(name+'.csv')) for name in ('width_population','noise_population','covariance_results','depth_results')}

def summarize():
    test=pd.concat([pd.read_csv(OUT/'test'/f'{name}_{s}'/'metrics.csv') for name in DATASETS for s in SEEDS],ignore_index=True)
    timing=pd.concat([pd.read_csv(p) for p in sorted((OUT/'timing_test').glob('*.csv'))],ignore_index=True)
    stress=pd.concat([pd.read_csv(p) for p in sorted((OUT/'stress_selected').glob('*.csv'))],ignore_index=True)
    resolution=pd.concat([pd.read_csv(p) for p in sorted((OUT/'resolution').glob('*.csv'))],ignore_index=True)
    assert len(test)==75000 and int(test.fidelity.sum())==7500
    rows=[]
    for (name,s,f),g in test.groupby(['dataset','seed','family']):
        fid=g[g.fidelity];timeg=timing[(timing.dataset==name)&(timing.seed==s)&(timing.family==f)]
        with np.load(OUT/'test'/f'{name}_{s}'/'probabilities.npz') as prob:
            ece=expected_calibration_error(prob[f],prob['labels'])
        row=dict(dataset=name,seed=int(s),family=f,ece=ece,**{c:float(g[c].mean()) for c in ('nll','accuracy','brier','probability_l1','mean_error','covariance_error','storage_bytes','compact_bytes','reference_probability_repeat_l1')},
           **{c:float(fid[c].mean()) for c in ('raw_sw2','contrast_sw2','raw_reference_repeat','contrast_reference_repeat')},
           construction_ms=float(timeg.construction_ms.mean()),integration_ms=float(timeg.integration_ms.mean()))
        rows.append(row)
    per=pd.DataFrame(rows);per.to_csv(OUT/'summary_per_seed.csv',index=False)
    refs=[]
    for name in DATASETS:
        for s in SEEDS:
            with np.load(OUT/'test'/f'{name}_{s}'/'probabilities.npz') as p:
                a=p['reference'];y=p['labels'];correct=(a.argmax(1)==y)
                refs.append(dict(dataset=name,seed=s,nll=float(-np.log(a[np.arange(len(y)),y]).mean()),
                    accuracy=float(correct.mean()),brier=float(np.mean(np.sum((a-np.eye(10)[y])**2,axis=1))),
                    ece=expected_calibration_error(a,y)))
    refs=pd.DataFrame(refs);refs.to_csv(OUT/'reference_per_seed.csv',index=False)
    stress['normalized_raw']=stress.raw_sw2/stress.raw_output_scale
    stress['normalized_contrast']=stress.contrast_sw2/stress.contrast_output_scale
    stats={'classifiers':15,'classification_datasets':5,'classification_test_inputs_per_model':1000,
        'test_method_input_records':len(test),'fidelity_records':int(test.fidelity.sum()),
        'gmc_lower_raw_distance_than_adams_datasets':int(sum(per[(per.dataset==n)&(per.family=='gmc')].raw_sw2.mean()<per[(per.dataset==n)&(per.family=='adams')].raw_sw2.mean() for n in DATASETS)),
        'gmc_lower_raw_distance_than_rb_datasets':int(sum(per[(per.dataset==n)&(per.family=='gmc')].raw_sw2.mean()<per[(per.dataset==n)&(per.family=='rb')].raw_sw2.mean() for n in DATASETS))}
    stats['probability_error_gmc']={n:float(per[(per.dataset==n)&(per.family=='gmc')].probability_l1.mean()) for n in DATASETS}
    stats['test_construction_ms']={n:{f:float(per[(per.dataset==n)&(per.family==f)].construction_ms.mean()) for f in METHODS if f!='reference'} for n in DATASETS}
    stats['reference_accuracy']={n:float(refs[refs.dataset==n].accuracy.mean()) for n in DATASETS}
    stats['stress_gmc_normalized_contrast']={n:{str(scale):float(g.normalized_contrast.mean()) for scale,g in stress[(stress.dataset==n)&(stress.family=='gmc')].groupby('std_scale')} for n in DATASETS}
    dump(OUT/'summary.json',stats)
    return test,per,refs,timing,stress,resolution,stats

def figures(sc,stress):
    plt.rcParams.update({'font.family':'serif','font.size':9,'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':9,
      'ytick.labelsize':9,'legend.fontsize':9,'pdf.fonttype':42,'mathtext.fontset':'cm'})
    fig,axs=plt.subplots(1,2,figsize=(6,3.0),layout='constrained')
    w=sc['width_population'];axs[0].loglog(w.width,w.population_w2_high,'o-',markersize=3,label='Numerical distance')
    axs[0].loglog(w.width,w.conditional,'s--',markersize=3,label='Conditional allowance')
    axs[0].axhline(np.sqrt(2),color='0.4',ls=':',label='Residual allowance')
    axs[0].set(xlabel='Width $n$',ylabel='Distance or allowance',title='(a) Independent averaging');axs[0].legend(loc='lower left')
    for name,label,mark in [('identity','Identity','o'),('positive_relu','Margin ReLU','s'),('boundary','Threshold','^')]:
        n=sc['noise_population'];g=n[n['case']==name]
        if g.empty and name=='positive_relu':g=n[n['case']=='positive_margin_relu']
        assert len(g)>0,(name,n['case'].unique())
        axs[1].loglog(g.epsilon,g.population_w2_high,mark+'-',markersize=3,label=label)
    axs[1].set(xlabel=r'Noise scale $\epsilon$',ylabel='Numerical population $W_2$',title='(b) Actual small-noise error');axs[1].legend()
    for ax in axs:ax.grid(alpha=.2)
    fig.savefig(DEST/'figures/sharpness.pdf');plt.close(fig)
    grid=pd.read_csv(ROOT/'results_jmlr/controlled/grid_results.csv');depth=sc['depth_results']
    fig,axs=plt.subplots(1,2,figsize=(6,3.15),layout='constrained')
    for tau,g in grid.groupby('tau'):
        axs[0].loglog(g.error_over_sd,g.bound_over_sd,'o',markersize=2.6,alpha=.65,label=rf'$\tau={tau:g}$',ls='')
    axs[0].plot([1e-3,1],[1e-3,1],color='0.5',ls=':')
    axs[0].set(xlabel='Empirical scalar $W_2$/SD',ylabel='Refined allowance/SD',title='(a) Multilayer propagation');axs[0].legend()
    for activation,color in [('identity','C0'),('mixed','C1')]:
        g=depth[depth.activation==activation].copy()
        for metric,ls,label in [('combined_analytic_upper','--','analytic'),('combined_plugin_estimate','-','estimated')]:
            g['reduction']=100*(1-g[metric]/g.refined)
            v=g.groupby('depth').reduction.median()
            axs[1].plot(v.index,v.values,marker='o',markersize=3,ls=ls,color=color,label=f'{activation}: {label}')
    axs[1].set(xlabel='Closure maps',ylabel='Median reduction (%)',title='(b) Same-Gaussian refinement');axs[1].legend()
    for ax in axs:ax.grid(alpha=.2)
    fig.savefig(DEST/'figures/propagation.pdf');plt.close(fig)
    if stress is None:return
    fig,axs=plt.subplots(1,2,figsize=(6,3.1),layout='constrained')
    for name in DATASETS:
        g=stress[(stress.dataset==name)&(stress.family=='gmc')].groupby('std_scale').normalized_contrast.mean()
        axs[0].plot(g.index,g.values,'o-',markersize=3,label=NAMES[name])
    axs[0].set_xscale('log',base=4);axs[0].set_xticks([.25,1,4],['0.25','1','4'])
    axs[0].set(xlabel='Parameter SD multiplier',ylabel='Contrast SW$_2$/output scale',title='(a) GMC under perturbation');axs[0].legend()
    g=stress[stress.std_scale==4]
    xs=np.arange(5)
    for j,(family,label) in enumerate([('gmc','GMC'),('adams','Adams'),('rb','Conditional Sobol'),('repeat','Reference repeat')]):
        if family=='repeat':
            means=[g[(g.dataset==n)&(g.family=='gmc')].reference_probability_repeat_l1.mean() for n in DATASETS]
        else:
            means=[g[(g.dataset==n)&(g.family==family)].probability_l1.mean() for n in DATASETS]
        axs[1].bar(xs+(j-1.5)*.19,means,.18,label=label,color='0.6' if family=='repeat' else None)
    axs[1].set_yscale('log')
    axs[1].set_ylim(top=4)
    axs[1].set_xticks(xs,['M','F','O','K','C']);axs[1].set(ylabel='Probability $\\ell_1$ error',xlabel='Dataset',title='(b) Fourfold uncertainty');axs[1].legend(ncol=2,handlelength=1.2,columnspacing=.8,handletextpad=.4)
    for ax in axs:ax.grid(alpha=.2,axis='y')
    fig.savefig(DEST/'figures/uncertainty_stress.pdf');plt.close(fig)

def experiment_section(original,test,per,refs,timing,stress,resolution,stats,sc):
    selection=json.loads((OUT/'selection.json').read_text())
    s=r'''\section{Experiments}\label{sec:experiments}
We examine three questions: when the local bounds detect Gaussian approximation, how conservative their depth propagation is, and what accuracy--cost tradeoff GMC offers on trained networks. Controlled scalar studies use full one-dimensional Wasserstein distance. Classification uses both full ten-dimensional empirical $W_2$ and empirical sliced distances, together with predictive metrics. A floating-point evaluation of a bound formula is distinguished throughout from a numerically certified upper bound.

\subsection{Sharpness and averaging}\label{sec:sharpness-experiments}
We evaluate the identity, positive-margin ReLU, and threshold families from Section~\ref{sec:sharpness} at $\epsilon=2^{-j}$, $j=1,\ldots,8$. The averaging family uses widths $n\in\{1,2,4,8,16,32,64,128,256,1024\}$. Scalar population distances are evaluated by numerical CDF inversion and quantile integration, with orders 512 and 1024. Independent samples provide a separate resolution check; they are not used to infer rates below their sampling scale. Appendix~\ref{app:scalar-numerics} gives the integration details.

Figure~\ref{fig:sharpness-revised}(b) gives a fitted numerical distance exponent of 1.9994 over $\epsilon\leq1/16$ for both quadratic families and one for the threshold family, matching Proposition~\ref{prop:quadratic-sharpness} and Corollary~\ref{cor:relu-quadratic-sharpness}. At $\epsilon=1/256$, the identity distance is $7.193\times10^{-6}$ and its ratio to $\epsilon^2$ is 0.4714; the positive-margin result agrees to the reported precision. The independent reference-repeat distance averages $1.731\times10^{-5}$ at that scale, exceeding the numerical population distance. Appendix~\ref{app:scalar-numerics} gives the integration and sampling checks.

For width averaging, Figure~\ref{fig:sharpness-revised}(a) shows that the numerical distance decreases from 0.3095 at $n=1$ to $5.965\times10^{-4}$ at $n=1024$, while both residual allowances remain $\sqrt2$. The fitted log--log slope over $n\geq32$ is $-0.9842$. The conditional gamma-ratio allowance decreases to 0.0221, detecting averaging while remaining conservative. The largest relative distance change when doubling the integration order is 0.073\%. Thus accurate Gaussian closure can coexist with a large residual allowance.

\begin{figure}[!htbp]
\centering\includegraphics[width=\textwidth]{figures/sharpness.pdf}
\caption{Scalar sharpness and averaging. Left: numerical population distance and the two types of allowance for the same variance-one averaging law. Right: numerical population distances for the three small-noise families. Integration-order checks are numerical diagnostics, not interval certificates.}\label{fig:sharpness-revised}
\end{figure}

\subsection{Local covariance concentration and depth propagation}\label{sec:controlled}
The conditional formula is tested on seven identity-layer families at widths 4, 16, and 64, with three numerical seeds: independent isotropic weights, nonzero input and parameter means, within-layer weight--bias correlation, anisotropic covariance, rank-two input covariance, and fully or partially shared weight factors. Output dimensions are one, two, or four. The conditional expectation is estimated by three independently scrambled Sobol integrations at 512, 2,048, and 8,192 parameter draws. Its target covariance is computed analytically. These estimates are compared with the explicit covariance-fluctuation upper bound in Proposition~\ref{prop:covariance-fluctuation-upper}; an estimated expectation is not itself guaranteed to be an upper bound.
'''
    labels={'isotropic':'Independent isotropic','nonzero_mean':'Nonzero means','weight_bias_correlation':'Weight--bias correlation','anisotropic_vector':'Anisotropic covariance','singular_input':'Rank-two input','shared_factor':'Common factor','partial_factor':'Partial common factor'}
    rows=[]
    for name,label in labels.items():
        g=sc['covariance_results'];g=g[(g['case']==name)&(g.width==64)]
        rows.append([label,int(g.output_dim.iloc[0]),*[f'{g[c].mean():.3f}' for c in ('refined','conditional_estimate','conditional_analytic_upper','distance')]])
    s+=tab('Conditional covariance study at input width 64, averaged over three numerical seeds. Residual, conditional, and fluctuation columns concern the same moment Gaussian. The score is empirical full scalar $W_2$ for scalar output and a 16-direction empirical sliced distance for vector output. The conditional column estimates an expectation; the fluctuation column evaluates an analytic upper-bound formula in ordinary floating point.','tab:conditional-revised',
      ['Family','$r$','Residual','Conditional','Fluctuation','Score'],rows,'lrrrrr','footnotesize')
    s+=r'''
Table~\ref{tab:conditional-revised} reports the width-64 results. The isotropic conditional estimate decreases from 0.3464 at width 4 to 0.0884 at width 64, compared with the constant residual allowance $\sqrt2$. A fully shared scalar factor retains a conditional estimate near 0.636 and empirical distance near 0.310 as width grows. A low-rank input and persistent shared weight uncertainty likewise need not concentrate. Width alone is insufficient; effective independent averaging and the input covariance structure matter. The largest conditional-allowance change from 2,048 to 8,192 integration points is 0.00241. Appendix~\ref{app:new-experiment-protocol} specifies the covariance families and integration checks.

We distinguish depth amplification from this local mechanism. An all-ReLU scalar-output grid has widths $h\in\{4,8\}$, closure counts $K\in\{1,2,4,8\}$, uncertainty scales $\tau\in\{0.02,0.15,0.5\}$, common-factor correlations $\rho\in\{0,0.5,1\}$, and three mean-network seeds, giving 216 networks. Mean weight matrices have operator norm 0.8; marginal weight and bias standard deviations are $\tau/\sqrt d$ and $0.2\tau$. Fresh layer blocks are independent, with within-layer correlation generated by one common Gaussian factor. Two 65,536-draw streams are compared directly with the continuous GMC Gaussian using~\eqref{eq:controlled-quantile}. Figure~\ref{fig:propagation-revised}(a) and Table~\ref{tab:controlled-grid} show that the normalized refined allowance ranges from 0.0200 to 41.19 and is below one output standard deviation in 117 of 216 networks. The largest reference-resolution change is 0.587 output standard deviations in a strongly correlated tail-sensitive case. Appendix~\ref{app:controlled-protocol} gives the construction and resolution checks.

A second grid isolates the complementary bound: widths 4 and 16, closure counts 1, 2, and 4, identity or alternating identity--ReLU activations, uncertainty 0.05 or 0.3, the same three correlations, and three seeds. These 216 networks compare allowances along the same GMC trajectory. Figure~\ref{fig:propagation-revised}(b) shows that the cheap analytic combination improves 43 allowances, with zero median improvement over all networks. Substituting the numerical conditional-expectation estimate improves 180 allowances, with median reduction 17.4\%. The analytic branch has no gain on the mixed-activation networks in this grid. Tightening moment quadrature changes the final Gaussian by at most $1.10\times10^{-13}$ in Gaussian $W_2$. Appendix~\ref{app:new-experiment-protocol} describes both grids; the estimated combination includes expectation-estimation error.

\begin{figure}[!htbp]
\centering\includegraphics[width=\textwidth]{figures/propagation.pdf}
\caption{Distinct sources of conservatism. Left: the all-ReLU grid compares the accumulated allowance with empirical scalar distance using the same output scale. Right: identity and mixed networks compare the conditional combinations along an unchanged Gaussian trajectory; medians include zero gains. ``Estimated'' uses a numerical conditional expectation.}\label{fig:propagation-revised}
\end{figure}
'''
    # Keep the distinct covariance ablation, but remove its duplicate scatter figure.
    a=original.index('\\subsection{Regression: covariance preservation and propagation slack}')
    b=original.index('\\subsection{A bound-driven representation choice}',a)
    reg=original[a:b]
    reg=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', '', reg,flags=re.S)
    start=reg.index('Concrete distances are full scalar')
    end=reg.index('\\begin{table}',start)
    reg=reg[:start]+r'''Concrete uses full scalar $W_2$; Energy averages its two scalar marginal distances, without asserting full joint two-dimensional distance. Gaussian scores use the empirical-to-continuous quantile formula~\eqref{eq:controlled-quantile}. All comparisons retain reference sampling error. Energy has 552 fitting, 62 validation, and 154 test rows.

'''+reg[end:]
    # The table and observable comparison contain the useful independent evidence.
    s+=reg
    s+=classification_section(per,refs,stats)
    s+=full_w2_section()
    s+=stress_section(stress,resolution)
    return s

def classification_section(per,refs,stats):
    e=efficiency_summary(per)
    s=r'''
\subsection{Five-dataset classification benchmark}\label{sec:classification-five}
We compare MNIST~\citep{lecun1998}, Fashion-MNIST~\citep{fashion2017}, KMNIST~\citep{clanuwat2018}, Optdigits~\citep{optdigits1998}, and CIFAR-10~\citep{krizhevsky2009}. The classification study uses three independently trained mean-field Gaussian posterior networks per dataset. Table~\ref{tab:five-data} gives their sizes and data splits. The study spans handwritten digits, clothing, historical Japanese characters, writer-separated low-resolution digit features, and natural RGB images.

All networks have two hidden ReLU layers and ten outputs. Hidden width is 64 except for the existing width-32 Optdigits posteriors. MNIST, Fashion-MNIST, and KMNIST use $28\times28$ grayscale pixels; CIFAR-10 retains $32\times32$ RGB pixels, flattened in channel-first order; Optdigits has 64 block-count features. Pixels are divided by 255, and Optdigits features by 16. No image augmentation is used. Official test data are kept separate from a stratified 10\% validation split of the official training data. Each evaluation uses a fixed class-balanced 1,000-input official-test subset. Previously inspected MNIST, Fashion-MNIST, and Optdigits data make this an exploratory cross-dataset revision; KMNIST and CIFAR-10 are newly trained and evaluated under the fixed protocol.
'''
    rows=[]
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name in DATASETS:
        oldname=ROOT/'results_paper/datasets'/name/'metadata.json'
        meta=json.loads((oldname if name in DATASETS[:3] else OUT/'datasets'/name/'metadata.json').read_text())
        widths=protocol['models'][name+'/0']['architecture'];counts=meta['counts']
        rows.append([NAMES[name],widths[0],widths[1],f"{counts['train']:,}",f"{counts['val']:,}",'1,000'])
    s+=tab('Classification datasets and network sizes. Every network has two hidden layers of the stated width and ten outputs. Fit and validation sets are drawn only from official training data; test counts refer to the common class-balanced evaluation subsets.','tab:five-data',
      ['Dataset','Inputs','Hidden','Fit','Validation','Test'],rows,'lrrrrr')
    s+=r'''
The new KMNIST and CIFAR-10 posteriors use the same training design as MNIST and Fashion-MNIST: expected classification NLL plus $\mathrm{KL}(q\Vert p)/N$, local reparameterization, Adam with learning rate $10^{-3}$, batches of 512, and at most 40 epochs. Validation predictive NLL with 32 draws, evaluated every two epochs, selects each checkpoint. Optdigits retains its earlier width-32, batch-128, at-most-200-epoch training design. Approximation methods receive identical parameter laws and inputs within each trained network.

The comparison includes GMC, Adams GMM, a conditional scrambled-Sobol mixture, a Gaussian fitted to network samples, and direct MC. The conditional Sobol baseline samples hidden Gaussian transitions with scrambled Sobol nodes~\citep{owen1997} and integrates the final affine Gaussian layer analytically, returning a mixture with diagonal conditional covariance. It retains variation between hidden states rather than Gaussianizing each hidden law. This mixture baseline is distinct from the identity-layer conditional bound, which assesses one unchanged Gaussian. The fitted Gaussian uses the full empirical output covariance; direct MC retains its actual samples with implicit equal weights.

For each dataset and method family, one configuration minimizes mean validation raw-logit empirical sliced distance subject to at most 100\,ms mean warm construction time on a fixed timing subset. Thirty common validation inputs, three per class, are shared across training seeds for fidelity scoring. Timing eligibility uses the first three of these inputs, with three warm serial repetitions per posterior; the same subset is used for every method. The candidate sets comprise the 14 Adams signature/compression pairs in Appendix~\ref{app:repro}, Sobol mixture sizes $16,64,256,1024$, and source counts $512,2048$ for each sampling control; GMC has one fixed procedure. All selections are saved before test evaluation. This common eligibility criterion does not imply equal tuning cost or a hard per-input deadline. Actual test times and selected resolutions are reported separately.

Prediction is evaluated on 1,000 inputs per network and sliced-distance fidelity on 100 class-balanced common inputs. Each input has two independent 4,096-draw exact pointwise network references. A continuous candidate supplies 4,096 integration draws; direct MC uses its actual retained support without resampling. Predictive probabilities average softmax over output draws, rather than applying softmax to the output mean. The reported label metrics are NLL, accuracy, multiclass Brier score, and 15-bin equal-width confidence ECE. Predictive-probability discrepancy is the $\ell_1$ distance from the concatenated reference streams.

For fixed unit directions $\theta_j$, we report
\begin{equation}\label{eq:sw}
 \widehat{\mathrm{SW}}_2(P_n,Q_m)
 =\left\{\frac1{64}\sum_{j=1}^{64}
 W_2^2\bigl((\theta_j^\top)_\#P_n,(\theta_j^\top)_\#Q_m\bigr)\right\}^{1/2}.
\end{equation}
The empirical quantile integral handles unequal sample counts exactly in real arithmetic. Raw-logit directions are 64 fixed normalized Gaussian vectors. We additionally evaluate contrast-logit directions $\widetilde\theta_j=P\theta_j/\|P\theta_j\|$, where $P=I-\mathbf1\mathbf1^\top/10$, because a common logit shift leaves softmax unchanged. The two candidate-to-reference distances are averaged; independent reference-repeat distances are reported without subtraction. These are empirical sliced statistics, distinct from population full-dimensional $W_2$.

Construction and predictive integration are timed separately in randomized, warm, serial measurements on three test inputs per posterior, with three repetitions and one BLAS thread. GMC computes its moment path and both allowances in one forward pass. Fitting times include source generation. Reference generation, data loading, scoring, and training are excluded. Storage counts retained float64 law arrays, with exact diagonal packing reported when applicable and $1\,\mathrm{KiB}=1024$ bytes; it excludes working memory and process resident memory. The processor is an AMD Ryzen 7 5800U; software versions are Python 3.12.4, NumPy 1.26.4, SciPy 1.13.1, and CPU PyTorch 2.4.1 for training.
'''
    rows=[]
    for name in DATASETS:
        for k,f in enumerate(('gmc','adams','rb','fit','mc')):
            g=per[(per.dataset==name)&(per.family==f)]
            rows.append([NAMES[name] if k==0 else '',METHODS[f],pm(g.raw_sw2,3),pm(g.probability_l1,3),pm(g.construction_ms,1),f'{g.compact_bytes.mean()/1024:.2f}'])
        if name!=DATASETS[-1]:rows.append(['\\midrule']+['']*5)
    # Rule rows are inserted as whole LaTeX lines, not cells.
    t=tab('Five-dataset approximation and resource comparison under validation-only selection. Sliced distances average 100 test inputs per posterior; probability errors average 1,000. Values with $\\pm$ are means and sample standard deviations of three posterior-level means. Times include native bound work; exact diagonal packing is used for the displayed retained size. This is a mean budget, not a per-input deadline.','tab:five-main',
      ['Dataset','Method','Raw SW$_2$','Prob. $\\ell_1$','Build (ms)','KiB'],rows,'llrrrr','footnotesize')
    t=t.replace('\\midrule &  &  &  &  &  \\\\', '\\midrule')
    s+=t
    rows=[]
    for name in DATASETS:
        for k,f in enumerate(('gmc','adams','rb','fit','mc','reference')):
            g=refs[refs.dataset==name] if f=='reference' else per[(per.dataset==name)&(per.family==f)]
            rows.append([NAMES[name] if k==0 else '',METHODS[f],pm(g.nll,3),pm(g.accuracy,2,100),pm(g.brier,3),pm(g.ece,3)])
        if name!=DATASETS[-1]:rows.append(['\\midrule']+['']*5)
    t=tab('Predictive metrics on 1,000 common inputs per posterior. All candidate configurations are selected for validation fidelity, without test-label tuning. Entries are mean $\\pm$ sample standard deviation over three posterior networks; accuracy is percent. The target reference concatenates two independent 4,096-draw streams. ECE is descriptive and depends on the stated 15-bin convention.','tab:five-prediction',
      ['Dataset','Method','NLL','Accuracy','Brier','ECE'],rows,'llrrrr','footnotesize')
    s+=t.replace('\\midrule &  &  &  &  &  \\\\', '\\midrule')
    s+='\n\n'
    count=stats['gmc_lower_raw_distance_than_adams_datasets'];countrb=stats['gmc_lower_raw_distance_than_rb_datasets']
    scores={n:per[(per.dataset==n)&(per.family=='gmc')].raw_sw2.mean() for n in DATASETS}
    s+=f"Table~\\ref{{tab:five-main}} shows GMC's accuracy and efficiency advantage over the selected Adams mixtures. GMC's mean empirical raw-logit sliced $W_2$ scores are {scores['mnist']:.4f} on MNIST, {scores['fashion_mnist']:.4f} on Fashion-MNIST, {scores['optdigits']:.4f} on Optdigits, {scores['kmnist']:.4f} on KMNIST, and {scores['cifar10']:.4f} on CIFAR-10. They are lower on all {count} datasets, by factors of {e['adams_raw_sw2']}. GMC also has a lower mean raw sliced score than the conditional Sobol mixture on {countrb} datasets and than both sampling controls on all five. Ratios compare dataset-level means at the validation-selected configurations in Table~\\ref{{tab:selection-new}}.\n\n"
    s+=f"GMC constructs its Gaussian and evaluates both allowances in {e['gmc_construction_ms']}\\,ms, making it {e['adams_construction_ms']} times faster than Adams and {e['rb_construction_ms']} times faster than the conditional Sobol mixture (Table~\\ref{{tab:five-main}}). Its retained law occupies 888 bytes (0.87\\,KiB), compared with 10.5--24.3\\,KiB for Adams, 168\\,KiB for conditional Sobol, and 160\\,KiB for direct MC. Thus GMC uses {e['adams_compact_bytes']} times less retained storage than Adams, 193.7 times less than conditional Sobol, and 184.5 times less than direct MC. The fitted Gaussian has the same storage as GMC. These sizes count the returned law arrays.\n\n"
    s+=f"The appendix results extend the efficiency comparison to predictive integration. Table~\\ref{{tab:contrast-integration}} reports GMC integration times of {e['gmc_integration_ms']}\\,ms, compared with 3.72--6.19\\,ms for Adams and 28.07--28.32\\,ms for conditional Sobol. GMC also has the lowest mean contrast-logit sliced score on all five datasets. Direct MC integrates faster by averaging its retained points; on Optdigits, direct MC and the fitted Gaussian also construct faster than GMC (3.10 and 3.37\\,ms versus 3.78\\,ms). Appendix~\\ref{{app:five-protocol}} gives the timing, scoring, and storage details.\n\n"
    for name in DATASETS:
        gg=per[(per.dataset==name)&(per.family=='gmc')].raw_sw2.mean()
        rr=per[(per.dataset==name)&(per.family=='rb')].raw_sw2.mean()
        if rr<gg:
            s+=f"On {NAMES[name]}, conditional Sobol has the lower mean raw sliced score ({rr:.4f}, compared with {gg:.4f} for GMC). Table~\\ref{{tab:five-repeat}} and the resolution study in Section~\\ref{{sec:stress-new}} place this small difference in its sampling context.\n\n"
    probs=list(stats['probability_error_gmc'].values());acc=list(stats['reference_accuracy'].values())
    s+=f"GMC's mean predictive-probability discrepancy ranges from {min(probs):.4f} to {max(probs):.4f} across datasets (Table~\\ref{{tab:five-main}}). In Table~\\ref{{tab:five-prediction}}, its mean accuracies differ from the target reference by at most 0.07 percentage points. Adams has lower label NLL on all five datasets despite its larger sliced distances. Label prediction and fidelity to the supplied posterior law therefore give different rankings; the reference accuracies range from {100*min(acc):.2f}\\% to {100*max(acc):.2f}\\%.\n\n"
    bounds=pd.concat([pd.read_csv(OUT/'test'/f'{n}_{s}'/'bounds.csv') for n in DATASETS for s in SEEDS])
    rows=[]
    for name in DATASETS:
        g=bounds[bounds.dataset==name].groupby('seed')[['basic','refined']].mean()
        rows.append([NAMES[name],pm(g.basic,3),pm(g.refined,3),f'{100*(1-g.refined.mean()/g.basic.mean()):.1f}'])
    s+=tab('Same-law allowance refinement, averaged over 1,000 inputs per posterior. The basic and Bures calculations return identical Gaussian laws. Entries evaluate ideal-moment formulas in floating point; the percentage is the reduction in the dataset mean. These full-$W_2$ allowances are not divided by empirical sliced scores to claim tightness.','tab:five-bounds',
      ['Dataset','Basic','Bures','Reduction (\\%)'],rows,'lrrr')
    s+=r'''Table~\ref{tab:five-bounds} reports a 28.1--29.1\% reduction in the mean allowance from Bures refinement across the five datasets. This improvement comes from the coupling calculation and retains the same Gaussian representation and storage.

'''
    s+='\\FloatBarrier\n'
    return s

def full_w2_section():
    per=full_w2_results();facts=full_w2_facts()
    main=per[per['count']==2048]
    s=r'''
\subsection{Full-dimensional classification Wasserstein distance}\label{sec:full-w2-new}
We also evaluate full $W_2$ in the original ten-dimensional logit space, using a fixed class-balanced subset of ten inputs per posterior network. These are the first inputs in each class of the existing 100-input fidelity subset, ordered by evaluation index. The follow-up keeps all validation-selected approximation laws fixed. For equally weighted empirical measures $P_n=n^{-1}\sum_i\delta_{x_i}$ and $Q_n=n^{-1}\sum_i\delta_{y_i}$, we solve
\begin{equation}\label{eq:empirical-full-w2}
 W_2^2(P_n,Q_n)=\frac1n\min_{\pi\in\mathfrak S_n}
 \sum_{i=1}^n\|x_i-y_{\pi(i)}\|_2^2.
\end{equation}
The squared Euclidean assignment uses all ten coordinates, with no projection or entropy regularization. We use $n=512,1024,2048$ and average each candidate's distances to two independent network-reference clouds. At $n=2048$, direct MC uses its complete retained support; continuous candidates supply 2,048 independent samples. The smaller counts use nested prefixes, with MC points drawn without replacement from its support. Appendix~\ref{app:full-w2-protocol} gives the numerical protocol and resolution results.

'''
    rows=[]
    for name in DATASETS:
        g=main[main.dataset==name]
        rows.append([NAMES[name],*[pm(g[g.family==f].full_w2,3) for f in ('gmc','adams','rb','fit','mc')],pm(g[g.family=='gmc'].reference_repeat,3)])
    t=tab('Full ten-dimensional empirical $W_2$ on ten class-balanced inputs per posterior network, with 2,048 samples per distribution. Entries are mean $\\pm$ sample standard deviation of three posterior-level means. Each candidate is scored against two independent references; the last column compares those references. All methods retain the configurations selected for the primary benchmark.','tab:full-w2-main',
      ['Dataset','GMC','Adams','Sobol','Fitted','MC','Ref. repeat'],rows,'lrrrrrr','footnotesize')
    s+=t.replace(r'\centering\footnotesize',r'\centering\footnotesize\setlength{\tabcolsep}{3pt}')
    means=main.groupby(['dataset','family']).full_w2.mean().unstack('family')
    g=means.gmc;a=means.adams
    if facts['full_count']=='5':
        s+=f"\nTable~\\ref{{tab:full-w2-main}} gives GMC lower mean full empirical $W_2$ than Adams on all five datasets, by factors of {facts['full_ratio']}. "
    else:
        s+=f"\nTable~\\ref{{tab:full-w2-main}} gives GMC lower mean full empirical $W_2$ than Adams on {facts['full_count']} of five datasets. The Adams/GMC score ratios range from {facts['full_ratio']}. "
    s+=f"On MNIST, the scores are {facts['full_mnist_gmc']} for GMC and {facts['full_mnist_adams']} for Adams. "
    # State the resolution effect and reference scale quantitatively rather than treating the empirical score as a population error.
    low=per[(per['count']==512)&(per.family=='gmc')].groupby('dataset').full_w2.mean()
    decrease=100*(1-g/low)
    repeat=main[main.family=='gmc'].groupby('dataset').reference_repeat.mean()
    relative=g/repeat
    s+=f"GMC's scores decrease by {decrease.min():.1f}--{decrease.max():.1f}\\% between 512 and 2,048 samples, and its 2,048-sample scores are {relative.min():.2f}--{relative.max():.2f} times the reference-repeat distances (Table~\\ref{{tab:full-w2-resolution}}). Full empirical transport therefore retains substantial finite-sample variation; these scores are reported alongside the reference scale rather than identified with population $W_2$.\n\n"
    s+='\\FloatBarrier\n'
    return s

def full_w2_appendix():
    per=full_w2_results()
    s=r'''
\FloatBarrier
\subsection{Full-dimensional empirical transport}\label{app:full-w2-protocol}
The full-distance follow-up uses the first evaluation-array position in each class among the retained fidelity inputs. The ten inputs are shared across methods and training seeds within each dataset. We sample each retained continuous law independently, using seed sequences $(20261014,8402,\text{dataset},\text{training seed},\text{input position},\text{method})$. Direct MC uses a seeded random permutation of its 2,048 original support points. Candidate clouds have size 2,048, and the smaller counts are their prefixes; reference clouds use the corresponding prefixes of each independent 4,096-draw network stream. Thus the 2,048-point MC calculation evaluates the complete empirical MC law, while the smaller MC clouds restrict its support without replacement. Neither the approximation parameters nor mixture sizes are fitted again.

SciPy's square linear-assignment solver minimizes the full squared Euclidean cost matrix. We take the square root after dividing the optimal total cost by $n$, then average the two candidate-to-reference distances. Solver checks compare a seven-point problem with all permutations, verify zero cost for permuted identical clouds, recover the norm of a translation, and verify invariance under orthogonal coordinate transformations. For every scored cloud pair, the assignment is a permutation and its cost agrees with directly summing matched squared distances. Sliced distances computed on the same clouds are no larger than the full distances. These checks use ordinary double-precision arithmetic. Transport scoring is separate from the law-construction and predictive-integration timings in Tables~\ref{tab:five-main} and~\ref{tab:contrast-integration}.

Table~\ref{tab:full-w2-resolution} gives the sample-count sensitivity for GMC, Adams, and the independent references, using the same inputs and approximation laws throughout. The exact empirical assignment removes projection and entropy-regularization effects; finite sampling of the underlying distributions remains.

'''
    rows=[]
    for name in DATASETS:
        for j,f in enumerate(('gmc','adams','repeat')):
            row=[NAMES[name] if j==0 else '',{'gmc':'GMC','adams':'Adams','repeat':'Reference repeat'}[f]]
            for n in (512,1024,2048):
                g=per[(per.dataset==name)&(per['count']==n)&(per.family==('gmc' if f=='repeat' else f))]
                row.append(pm(g.reference_repeat if f=='repeat' else g.full_w2,3))
            rows.append(row)
        if name!=DATASETS[-1]:rows.append(['\\midrule']+['']*4)
    t=tab('Full empirical $W_2$ resolution on the same ten inputs per posterior network. The sample clouds are nested across counts. Entries average inputs within each posterior and report mean $\\pm$ sample standard deviation across the three posteriors. The reference-repeat row compares independent network samples at the same count.','tab:full-w2-resolution',
      ['Dataset','Comparison','$n=512$','$n=1024$','$n=2048$'],rows,'llrrr','footnotesize')
    return s+t.replace('\\midrule &  &  &  &  \\\\', '\\midrule')+'\n\\FloatBarrier\n'

def stress_section(stress,resolution):
    s=r'''
\subsection{Uncertainty stress test and numerical resolution}\label{sec:stress-new}
To test whether conclusions depend on a narrow posterior-uncertainty regime, we preserve each trained mean network and multiply every parameter standard deviation by $0.25$, $1$, or $4$. These are deliberately perturbed network laws, not newly fitted Bayesian posteriors. The study fixes 20 class-balanced test inputs per network and compares GMC, Adams, and the conditional Sobol mixture using the same nominal validation-selected configurations as in the primary benchmark (Table~\ref{tab:selection-new}). These settings are carried across perturbations without retuning against stress-test outcomes. Each case uses two independent 16,384-draw references and the same candidate integration count. The nominal 100\,ms eligibility rule is not asserted after perturbation. For empirical covariance $\widehat C$ of the concatenated references, the vector output scales are $s_{\rm raw}=\sqrt{\tr\widehat C}$ and $s_{\rm contrast}=\sqrt{\tr(P\widehat C P)}$. Raw and contrast sliced distances are divided by their respective scales.

\begin{figure}[!htbp]
\centering\includegraphics[width=\textwidth]{figures/uncertainty_stress.pdf}
\caption{Prespecified uncertainty perturbations. Left: GMC contrast-logit empirical sliced distance divided by the target contrast output scale, averaged equally over inputs and three posteriors. Right (log scale): predictive-probability discrepancies at fourfold parameter standard deviation, with the independent reference-repeat scale. Dataset labels M, F, O, K, and C denote MNIST, Fashion-MNIST, Optdigits, KMNIST, and CIFAR-10. Modified laws are evaluated against their own exact-network references.}\label{fig:stress-new}
\end{figure}
'''
    rows=[]
    for name in DATASETS:
        row=[NAMES[name]]
        for scale in (.25,1.,4.):
            g=stress[(stress.dataset==name)&(stress.family=='gmc')&(stress.std_scale==scale)]
            v=g.groupby('seed').normalized_contrast.mean()
            repeat_mean=float((g.contrast_reference_repeat/g.contrast_output_scale).mean())
            row.append(pm(v,3)+f' $[{repeat_mean:.3f}]$')
        rows.append(row)
    s+=tab('GMC sensitivity to parameter uncertainty: contrast-logit empirical sliced distance divided by sampled contrast output scale. Each entry gives mean $\\pm$ sample standard deviation of three posterior-level means over 20 inputs; brackets give the mean independent reference-repeat distance divided by the same scale. Values near the repeat scale are sampling-limited. No monotonicity claim is imposed.','tab:stress-new',
      ['Dataset','SD $\\times0.25$','SD $\\times1$','SD $\\times4$'],rows,'lrrr','footnotesize')
    high=stress[(stress.family=='gmc')&(stress.std_scale==4)].groupby('dataset').normalized_contrast.mean()
    nonmonotone=sum(bool(np.any(np.diff(stress[(stress.family=='gmc')&(stress.dataset==n)].groupby('std_scale').normalized_contrast.mean().values)<0)) for n in DATASETS)
    trend=(f'The normalized GMC contrast distance is nonmonotone in the multiplier on {nonmonotone} of five datasets.' if nonmonotone else 'The normalized GMC contrast distance increases across the tested multipliers on all five datasets.')
    s+=f"Table~\\ref{{tab:stress-new}} and Figure~\\ref{{fig:stress-new}}(a) show mean normalized GMC contrast distances of {high.min():.3f}--{high.max():.3f} at fourfold parameter standard deviation. {trend}\n\n"
    perturbed=stress[stress.std_scale==4].groupby(['dataset','family']).probability_l1.mean()
    gp=perturbed.xs('gmc',level='family');ap=perturbed.xs('adams',level='family');rp=perturbed.xs('rb',level='family')
    s+=f"At this perturbation, GMC's mean predictive-probability discrepancy ranges from {gp.min():.3f} to {gp.max():.3f}, compared with {ap.min():.3f}--{ap.max():.3f} for Adams and {rp.min():.3f}--{rp.max():.3f} for conditional Sobol (Figure~\\ref{{fig:stress-new}}(b)). The mixture configurations remain those selected at nominal uncertainty; Appendix~\\ref{{app:five-protocol}} describes the follow-up evaluations.\n\n"
    s+=r'''A separate resolution study uses 20 fixed inputs per posterior, nested reference and mixture-integration counts $1,024$, $4,096$, and $16,384$, and three independent constructions for each stochastic family at the highest count. Direct MC always retains its selected support size; increasing the scoring-reference count does not create additional MC support points. Continuous Gaussian candidates are also compared directly with empirical projected laws by integrating Gaussian quantiles, eliminating candidate-Gaussian sampling. Construction repeats are scored separately rather than pooled into a larger mixture or empirical law.
'''
    rows=[]
    r=resolution[(resolution.family=='gmc')&(resolution.construction_repetition==0)]
    for name in DATASETS:
        row=[NAMES[name]]
        for n in (1024,4096,16384):
            g=r[(r.dataset==name)&(r['count']==n)].groupby('seed').raw_sw2.mean();row.append(pm(g,3))
        g=r[(r.dataset==name)&(r['count']==16384)].groupby('seed').raw_continuous_gaussian_sw2.mean();row.append(pm(g,3));rows.append(row)
    s+=tab('GMC sampling-resolution diagnostic on the same 20 inputs per posterior. The first three columns sample both the Gaussian candidate and exact-network reference; the last integrates the Gaussian projection quantile against the 16,384-draw empirical reference. Changing the scoring rule is a diagnostic, not a correction of the main comparison. Neither calculation removes target-law sampling error.','tab:resolution-new',
      ['Dataset','1,024','4,096','16,384','Continuous Gaussian'],rows,'lrrrr','footnotesize')
    hi=r[r['count']==16384].groupby('dataset')[['raw_sw2','raw_continuous_gaussian_sw2']].mean()
    changes=100*(1-hi.raw_continuous_gaussian_sw2/hi.raw_sw2)
    s+=f"Table~\\ref{{tab:resolution-new}} shows that increasing the sample count from 1,024 to 16,384 reduces GMC's measured raw sliced scores on every dataset. At the largest reference size, integrating the Gaussian candidate quantiles reduces the dataset mean score by a further {changes.min():.1f}--{changes.max():.1f}\\% without changing the approximation law. Table~\\ref{{tab:five-repeat}} reports independent reference-repeat scales, and Table~\\ref{{tab:stochastic-spread}} reports repeated construction-and-scoring variability. The latter median normalized score standard deviations are 0.00043 for conditional Sobol, 0.00116 for the fitted Gaussian, and 0.00094 for direct MC. These checks identify sampling sensitivity in small between-method differences.\n\n"
    s+=r'''
Two scalar controls compare representation accuracy: $s|T|$ from opposed gates and $sUV$, for independent standard normals $T,U,V$. Each of five fixed seeds $(11,23,37,53,71)$ sets $s=\exp(\xi)$ with $\xi\sim\N(0,0.15^2)$. Each law uses 30,000 independent draws per reference and candidate stream, and Adams signature budget 32 with compression cap 5. These fixed-resolution controls test representation capacity rather than equal running time; the threshold family is already characterized in the sharpness study.
'''
    raw=pd.DataFrame(json.loads((ROOT/'results_paper/simulations/metrics.json').read_text()))
    rows=[]
    for family,label in [('opposed_gates','Folded Gaussian'),('random_weight_product','Gaussian product')]:
        a=raw[(raw.family==family)&(raw.method=='original_b32')];g=raw[(raw.family==family)&(raw.method=='gaussian')]
        assert len(a)==5 and len(g)==5,(family,len(a),len(g))
        rows.append([label,pm(a.empirical_w2,3),pm(g.empirical_w2,3),pm(g.mc_repeat_w2,3)])
    s+=tab('Distinct non-Gaussian scalar controls. Entries are mean $\\pm$ sample standard deviation across five fixed output-scale seeds. The scalar score is empirical $W_2$, with an independent target-repeat distance. These are different target structures, not repeated representations of the same scalar law.','tab:scalar-counterexamples',
      ['Target','Adams $B=32$','GMC','Reference repeat'],rows,'lrrr')
    s+=r'''Table~\ref{tab:scalar-counterexamples} shows that Adams improves the measured scalar $W_2$ from 0.176 to 0.053 for the folded Gaussian and from 0.324 to 0.030 for the Gaussian product. Folding restricts support, while the product has standardized fourth moment nine. These cases favor the mixture representation, reversing the trained-network ranking.
'''
    return s

def run():
    DEST.mkdir(parents=True,exist_ok=True);(DEST/'figures').mkdir(exist_ok=True)
    test,per,refs,timing,stress,resolution,stats=summarize();sc=scalar_tables();figures(sc,stress)
    original=(OLD/'gmc_full_experiments_jmlr.tex').read_text(encoding='utf-8')
    start=original.index('\\section{Experiments}');end=original.index('\\section{Discussion}',start)
    content=experiment_section(original,test,per,refs,timing,stress,resolution,stats,sc)
    s=original[:start]+content+'\n'+original[end:]
    s=s.replace(r'\usepackage[preprint]{jmlr2e}',r'\PassOptionsToPackage{hyperfootnotes=false}{hyperref}'+'\n'+r'\usepackage[preprint]{jmlr2e}')
    # Narrow the discussion to the actual retained evidence.
    a=s.index('\\section{Discussion}');b=s.index('% Before submission, insert the verified declarations here:',a)
    s=s[:a]+r'''\FloatBarrier
\section{Discussion}\label{sec:discussion}
The classification benchmark gives GMC an accuracy--cost advantage over the validation-selected Adams mixtures. Its mean empirical raw-logit sliced $W_2$ scores are lower by factors of @@adams_raw_sw2@@ across all five datasets, while construction is @@adams_construction_ms@@ times faster and retained storage is @@adams_compact_bytes@@ times smaller (Table~\ref{tab:five-main}). This comparison includes the cost of evaluating both GMC allowances. Against conditional Sobol, GMC constructs laws @@rb_construction_ms@@ times faster and uses 193.7 times less storage, with lower raw sliced scores on four datasets. CIFAR-10 is the exception: conditional Sobol scores 0.0189 against GMC's 0.0193. The contrast-logit results in Table~\ref{tab:contrast-integration} favor GMC on all five datasets. Table~\ref{tab:selection-new} and Appendix~\ref{app:five-protocol} specify the selected resolutions and evaluation protocol.

The full ten-dimensional empirical transport comparison also gives GMC lower mean $W_2$ than Adams on @@full_count@@ of five datasets, using 2,048 points per distribution on ten class-balanced inputs per posterior (Table~\ref{tab:full-w2-main}). The Adams/GMC score ratios are @@full_ratio@@; on MNIST the respective scores are @@full_mnist_adams@@ and @@full_mnist_gmc@@. This comparison uses unregularized optimal assignment in the original logit coordinates. The reference-repeat and sample-count results in Table~\ref{tab:full-w2-resolution} quantify the finite-sample contribution; Appendix~\ref{app:full-w2-protocol} gives the protocol.

GMC retains one 888-byte Gaussian law rather than a mixture or empirical support. This also reduces predictive-integration time relative to both mixture baselines: GMC takes @@gmc_integration_ms@@\,ms, compared with 3.72--6.19\,ms for Adams and 28.07--28.32\,ms for conditional Sobol (Table~\ref{tab:contrast-integration}). Direct MC integrates its existing support faster, and its Optdigits construction is also faster; the fitted Gaussian matches GMC's storage.

The regression ablation connects GMC's distributional accuracy to covariance preservation. Keeping the full covariance reduces the Concrete scalar $W_2$ from 0.01927 to 0.00366 and the Energy mean marginal distance from 0.00470 to 0.00316 (Table~\ref{tab:regression-new}). Bures refinement separately reduces the classification allowances by 28.1--29.1\% while returning the same Gaussian (Table~\ref{tab:five-bounds}). In the controlled depth study, the analytic conditional combination improves 43 of 216 allowances with zero median gain, whereas substituting the estimated conditional expectation improves 180 with a 17.4\% median reduction (Figure~\ref{fig:propagation-revised}(b)). Figure~\ref{fig:propagation-revised}(a) and Table~\ref{tab:controlled-grid} show the remaining depth-propagation slack; Appendices~\ref{app:controlled-protocol} and~\ref{app:new-experiment-protocol} give the constructions and numerical checks.

The sharpness and averaging studies explain different mechanisms behind these results. The measured small-noise exponent 1.9994 agrees with the quadratic theory, while the threshold family has first-order error (Figure~\ref{fig:sharpness-revised}(b)). Width averaging reduces the numerical population distance to $5.965\times10^{-4}$ at width 1024 despite a constant residual allowance $\sqrt2$; the conditional allowance falls to 0.0221 (Figure~\ref{fig:sharpness-revised}(a)). Table~\ref{tab:conditional-revised} further separates independent averaging from persistent common-factor variation. The integration details are in Appendices~\ref{app:new-experiment-protocol} and~\ref{app:scalar-numerics}.

The uncertainty perturbations preserve GMC's large fidelity advantage over the nominally selected Adams mixtures (Figure~\ref{fig:stress-new}(b)), while the resolution study shows why close comparisons require more care. Increasing reference and candidate counts lowers the measured GMC scores, and continuous Gaussian quantile integration lowers them further by 10.6--26.2\% (Table~\ref{tab:resolution-new}). The independent-repeat and stochastic-spread results in Tables~\ref{tab:five-repeat} and~\ref{tab:stochastic-spread} quantify this numerical variation.

Distributional fidelity and label prediction give different rankings. GMC's accuracies track the supplied posterior reference within 0.07 percentage points, whereas Adams has lower label NLL despite its larger distributional errors (Table~\ref{tab:five-prediction}). Mixtures also perform better on the folded-Gaussian and Gaussian-product controls, reducing scalar $W_2$ from 0.176 to 0.053 and from 0.324 to 0.030, respectively (Table~\ref{tab:scalar-counterexamples}).

\section{Conclusion}
Full-covariance Gaussian moment closure admits finite-network Wasserstein bounds from an explicit stochastic-layer residual and orthogonal Gaussian transport. The analysis permits correlated parameter blocks, singular covariance, depth propagation, and numerical moment discrepancies. Scalar constructions establish an attained quadratic small-noise order and an averaging regime detected by a complementary conditional covariance bound. Across five classification datasets, GMC combines lower full and sliced empirical Wasserstein error than the selected Adams mixtures with faster construction and smaller retained representations. Regression, uncertainty, and resolution studies connect these gains to covariance preservation and quantify the numerical variation in close comparisons.

'''+s[b:]
    # Remove the exact scalar switching experiment's now-unused technical appendix.
    a=s.index('\\section{Analytic signature error and switching protocol}')
    b=s.index('\\section{Controlled-network protocol}',a);s=s[:a]+s[b:]
    a=s.index('\\paragraph{Small-noise controls.}',s.index('\\section{Controlled-network protocol}'))
    b=s.index('\\section{Protocol for the sharpness and averaging studies}',a);s=s[:a]+s[b:]
    s=s.replace('Exact-network reference streams and empirical fallbacks use independent NumPy seed sequences;', 'Exact-network reference streams use independent NumPy seed sequences;')
    s=re.sub(r'Timing and memory measurements are separate from reference generation, scoring, file output, and population quantile calculations\..*?(?=\\section\{Mixture baseline)', '', s, flags=re.S)
    # Replace the superseded two-dataset conclusion about the selected mixture size.
    s=s.replace('The primary policy selects $B=64,C=1$, producing 64 output components.', 'Selections are dataset-specific and appear in Table~\\ref{tab:selection-new}.')
    s=s.replace('Completed scalar, regression, and image studies assess approximation fidelity and bound conservatism; additional scalar, covariance, depth, and representation studies assess the sharpness and averaging results and quantify conditional-bound evaluation cost.', 'Controlled sharpness and covariance studies, two regression tasks, and five classification datasets assess approximation fidelity, propagation slack, predictive metrics, and computational cost. A conditional scrambled-Sobol mixture and fixed uncertainty perturbations broaden the comparison, with independent-reference and resolution diagnostics.')
    s=re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}', lambda m:r'''\begin{abstract}
Gaussian moment closure (GMC) represents each layer of a finite stochastic neural network by its mean and full covariance. We derive Wasserstein bounds for independent Gaussian parameter blocks, allowing within-layer correlation and singular covariance. An orthogonal activation projection separates a Gaussian component from nonlinear activation variation and random-weight interaction. Gaussian covariance transport gives the local squared allowance $\tr R+d_{\mathrm B}^2(K_0,K_0+R)$, with propagation through depth and numerical moment discrepancies. The refinement is exact for scalar rectification. At fixed architecture, smooth bounded-curvature activations and ReLU gates with nonzero deterministic margins admit second-order small-noise bounds. Scalar examples attain this order, while a threshold example has first-order error. A width-averaging construction approaches a Gaussian despite constant residual allowances; conditional covariance transport detects this averaging for identity layers. Controlled studies and two regression tasks examine sharpness and covariance preservation. Across five classification datasets, GMC achieves @@adams_raw_sw2@@-fold lower mean empirical raw-logit sliced-Wasserstein scores than the validation-selected Adams signature mixtures, with @@adams_construction_ms@@-fold faster construction and @@adams_compact_bytes@@-fold smaller retained representations. Full ten-dimensional empirical transport also gives GMC lower mean $W_2$ than Adams on @@full_count@@ of five datasets. Conditional-mixture comparisons, uncertainty perturbations, and resolution checks assess the scope of these gains.
\end{abstract}''',s,count=1,flags=re.S)
    a=s.index('The experiments address distinct implications of these results.')
    b=s.index('\n\nSections~',a)
    s=s[:a]+r'''The experiments address distinct implications of these results. Scalar population-distance calculations examine sharpness and averaging, while controlled multilayer networks expose propagation slack. Concrete and Energy regression tasks isolate covariance preservation. Five image-classification datasets---MNIST, Fashion-MNIST, KMNIST, Optdigits, and CIFAR-10---compare distributional fidelity, predictive metrics, construction time, and storage against signature, conditional-mixture, and sampling baselines. Fixed uncertainty perturbations and resolution studies probe the scope of the trained-network conclusions. All such comparisons condition on the fitted parameter laws and evaluate forward approximation, rather than the quality of posterior inference.'''+s[b:]
    s=s.replace('Section~\\ref{sec:experiments} reports completed experiments, and Section~\\ref{sec:sharpness-experiments} reports additional sharpness, averaging, covariance, decision, and resource studies.', 'Section~\\ref{sec:experiments} reports the consolidated controlled studies and five-dataset benchmark.')
    # Appendix material and bibliography are generated from the retained protocol.
    appendix=protocol_appendix(sc)
    s=s.replace('\\bibliography{references}',appendix+'\n\\bibliography{references}')
    for key,value in {**efficiency_summary(per),**full_w2_facts()}.items():
        s=s.replace('@@'+key+'@@',value)
    assert '@@' not in s,'Unexpanded prose statistic'
    from research_revision.referee_text import revise,ANTONOV_BIB
    s=revise(s,DEST,efficiency_summary(per),full_w2_facts())
    labels=re.findall(r'\\label\{([^}]+)\}',s);refsused=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',s)
    assert len(labels)==len(set(labels)),'Duplicate labels'
    assert not set(refsused)-set(labels),set(refsused)-set(labels)
    assert not re.search(r'results[_\\]|\.json|\.csv|\.py(?:\}|\s)|\\path\{',s),'Internal result paths in manuscript'
    (DEST/'gmc_jmlr_five_datasets.tex').write_text(s,encoding='utf-8')
    shutil.copy2(OLD/'jmlr2e.sty',DEST/'jmlr2e.sty')
    bibliography=(OLD/'references.bib').read_text(encoding='utf-8')
    oldbib=(ROOT/'paper/gmc_wasserstein_jmlr_v2/references.bib').read_text(encoding='utf-8')
    for key in ('optdigits1998','owen1997'):
        m=re.search(r'@\w+\{'+key+r',.*?\n\}',oldbib,flags=re.S);assert m is not None
        bibliography+='\n\n'+m.group(0)
    bibliography+=r'''

@misc{clanuwat2018,
 author={Clanuwat, Tarin and Bober-Irizar, Mikel and Kitamoto, Asanobu and Lamb, Alex and Yamamoto, Kazuaki and Ha, David},
 title={Deep Learning for Classical {Japanese} Literature},year={2018},
 note={NeurIPS Workshop on Machine Learning for Creativity and Design},
 url={https://arxiv.org/abs/1812.01718}
}
@techreport{krizhevsky2009,
 author={Krizhevsky, Alex},title={Learning Multiple Layers of Features from Tiny Images},
 institution={University of Toronto},year={2009},
 url={https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf}
}
'''
    (DEST/'references.bib').write_text(bibliography+'\n'+ANTONOV_BIB,encoding='utf-8')
    print('Generated consolidated paper:',DEST,flush=True)

def protocol_appendix(sc):
    s=r'''
\section{Additional experimental details}\label{app:five-protocol}
\subsection{Scalar population integration}\label{app:scalar-numerics}
For the width family, the CDF is $F_n(y)=\E\Phi(y/\sqrt{V_n})$, with $nV_n\sim\chi_n^2$. A Gauss--Legendre rule integrates in log variance between chi-squared quantiles at probabilities $10^{-14}$ and $1-10^{-14}$. For normalized identity output $(Y_\epsilon-1)/\epsilon$, conditioning on $T=t$ gives mean $t$ and variance $(1+\epsilon t)^2+1$; its CDF uses Gauss--Hermite integration. The positive-margin ReLU CDF is split at $t=-1/\epsilon$, includes the negative-input probability analytically, and integrates the positive part on $|t|\leq12$. Inverse-CDF bisection uses 46 iterations, and quantile squared differences use Gauss--Legendre orders 512 and 1024, with the same CDF integration orders. The threshold distance is analytic. These computations include truncation, integration, and inversion error; order doubling is a diagnostic rather than interval certification.

The three seed identifiers 101, 202, and 303 produce independent Monte Carlo reference streams of 1,048,576 draws, with nested prefixes of 16,384, 65,536, and 262,144 draws. Identity and positive-margin ReLU use paired random streams. A seed changes the numerical sample, not the analytic scalar target law. Rate summaries use the numerical population distances, with the stated sampling diagnostics retained.
'''
    grid=pd.read_csv(ROOT/'results_jmlr/controlled/grid_results.csv');rows=[]
    for (tau,rho),g in grid.groupby(['tau','rho']):
        rows.append([f'{tau:.2f}',f'{rho:.1f}',f'{g.error_over_sd.median():.4f}',f'{(g.reference_repeat_w2/g.gmc_sd).median():.4f}',f'{g.bound_over_sd.median():.3f}',f'[{g.bound_over_sd.min():.3f},{g.bound_over_sd.max():.2f}]'])
    s+=tab('Complete all-ReLU scalar-output grid, with 24 networks per row: two widths, four closure counts, and three mean-network seeds. Numeric columns use each network\'s GMC output standard deviation; displayed summaries are medians except for the final range. Tail-sensitive cases remain included.','tab:controlled-grid',
      ['$\\tau$','$\\rho$','Distance/SD','Repeat/SD','Bound/SD','Bound range'],rows,'rrrrrr','footnotesize')
    s+=r'''
\subsection{Classifier training, selection, and scoring}
All three seed identifiers are 0, 1, and 2. Training and validation splits use seed 20260913; class-balanced official-test subsets use seed 20260914. Within those arrays, benchmark validation, fidelity, and stress subsets use seeds 202610141, 202610142, and 202610143, respectively. Validation and test source-index namespaces are separate, and no test label or test approximation score selects a method configuration. Stochastic evaluation seeds are generated by NumPy seed sequences containing $(20261014,\text{dataset},\text{training seed},\text{split},\text{input position},\text{stream},\text{repetition})$. Reference streams, construction draws, and scoring draws use distinct stream identifiers. The two sample-based families share their construction seed at a given source count; counts across separate network-sampling calls are not asserted to be nested.

Training uses independent zero-mean Gaussian priors, with weight prior standard deviation $\sqrt{2/d}$ and bias prior standard deviation one. Posterior standard deviations are softplus-transformed parameters with floor $10^{-6}$ and initialized at 0.05 times the weight-prior scale (bias standard deviation 0.05). A single local-reparameterization likelihood draw per example gives the training objective; the validation generator is reset separately and does not consume training random numbers. The chosen checkpoint minimizes predictive validation NLL; training stops after ten nonimproving validation checks or the epoch limit. Optdigits validates every five epochs, and the other datasets every two. Dataset-native pixels and labels are retained. KMNIST resources are checksum-verified copies of the official IDX files; CIFAR-10 uses losslessly decoded creator-organization dataset copies with recorded content checksums. The existing three-dataset training posteriors are preserved.
'''
    sel=json.loads((OUT/'selection.json').read_text());rows=[]
    for name in DATASETS:
        a=sel[name]['adams'];pair=re.search(r'b(\d+)_c(\d+)',a).groups()
        rows.append([NAMES[name],'('+','.join(pair)+')',sel[name]['rb'].split('n')[-1],sel[name]['fit'].split('n')[-1],sel[name]['mc'].split('n')[-1]])
    s+=tab('Saved validation-only choices for the five classifier datasets. The Adams columns give signature budget and compression cap; other columns give conditional mixture size or source-draw count. Actual final component counts can exceed the Adams compression cap.','tab:selection-new',
      ['Dataset','Adams $(B,C)$','Sobol','Gaussian fit','MC'],rows,'lrrrr')
    s+=r'''
The benchmark evaluates 23 configurations per dataset: one GMC, 14 Adams pairs, four conditional Sobol sizes, and two source counts for each sampling control. Fidelity averages 30 validation inputs per trained seed. Eligibility time averages three prespecified validation inputs with three repetitions per seed. Both criteria weight the three trained seeds equally. Ties use time followed by configuration identifier. Stochastic choices are evaluated once per test input, while the separate resolution study assesses repeated stochastic construction and scoring with additional independent repeats. Three posterior-level standard deviations are descriptive; they are not confidence intervals or significance tests.

GMC evaluates activation moments, residual covariance, and Bures refinement in one pass. On one fixed validation input for each of the 15 posteriors, its mean, covariance, and basic allowance are compared against the existing propagation implementation; a tighter ReLU moment rule provides an additional numerical check. These checks concern equality and sensitivity of numerical implementations, without providing an interval guarantee. Warm timing initializes quantizers and reused parameter-dependent constants first; both construction and output integration are then measured serially in randomized order. Training, reference generation, scoring, and disk operations are outside these timing regions.

For contrast scoring, projecting raw Gaussian directions onto the orthogonal complement of $\mathbf1$ and renormalizing gives unit directions in that nine-dimensional subspace. Each reported empirical sliced score uses the same directions across methods and references. The scalar Gaussian quantile formula applies separately to each projected Gaussian in the continuous-candidate diagnostic. Reference counts and candidate integration counts are nested only within a fixed resolution-study construction; independent stochastic constructions are never combined into an ensemble for scoring.

All classifier references sample exact one-input marginal transitions by local Gaussian reparameterization. Different inputs use independent noise, so the experiment evaluates within-input activation and output covariance. It does not evaluate the joint-input function-path extension in Appendix~\ref{app:process}.

The exploratory robustness follow-up freezes the already-selected nominal configurations before its method evaluations. Identical recorded Gaussian and mixture cases can be reused only when their configuration, input, parameter law, reference streams, and scoring resolution coincide. Remaining conditional-mixture and signature cases are evaluated at their nominal selected sizes, without retuning under the uncertainty perturbation.

\FloatBarrier
\subsection{Additional classifier summaries}
\suppressfloats[t]
Tables~\ref{tab:contrast-integration}--\ref{tab:stochastic-spread} supplement the main benchmark with contrast-logit fidelity, predictive-integration cost, native storage, independent reference-repeat scales, and repeated stochastic scoring. They use the same selected approximation laws and document the combined effect of stochastic construction and numerical scoring.
'''
    per=pd.read_csv(OUT/'summary_per_seed.csv');rows=[]
    for name in DATASETS:
        for i,f in enumerate(('gmc','adams','rb','fit','mc')):
            g=per[(per.dataset==name)&(per.family==f)]
            rows.append([NAMES[name] if i==0 else '',METHODS[f],pm(g.contrast_sw2,3),pm(g.integration_ms,2),f'{g.storage_bytes.mean()/1024:.2f}'])
    s+=tab('Contrast-logit fidelity, predictive-integration cost, and native dense-array storage for the same selected classifier laws. Integrating direct MC averages its existing points; it draws no replacement support. Exact diagonal packing, when applicable, is the smaller size shown in Table~\\ref{tab:five-main}.','tab:contrast-integration',
      ['Dataset','Method','Contrast SW$_2$','Integrate (ms)','Dense KiB'],rows,'llrrr','footnotesize')
    rows=[]
    for name in DATASETS:
        g=per[(per.dataset==name)&(per.family=='gmc')]
        rows.append([NAMES[name],pm(g.raw_reference_repeat,3),pm(g.contrast_reference_repeat,3),pm(g.reference_probability_repeat_l1,4)])
    s+=tab('Independent exact-network reference-repeat scales. Distances average the fidelity subset and probability discrepancy averages the full prediction subset. These diagnostics are reported without subtraction from candidate scores.','tab:five-repeat',
      ['Dataset','Raw SW$_2$','Contrast SW$_2$','Probability $\\ell_1$'],rows,'lrrr')
    resolution=pd.concat([pd.read_csv(p) for p in sorted((OUT/'resolution').glob('*.csv'))],ignore_index=True)
    r=resolution[(resolution['count']==16384)&resolution.family.isin(['rb','fit','mc'])].copy()
    r['normalized_raw']=r.raw_sw2/r.raw_output_scale
    rows=[]
    for family in ('rb','fit','mc'):
        g=r[r.family==family].groupby(['dataset','seed','position'])[['normalized_raw','probability_l1']].std(ddof=1)
        assert len(g)==300
        rows.append([METHODS[family],f'{g.normalized_raw.median():.5f}',f'{g.normalized_raw.quantile(.9):.5f}',f'{g.probability_l1.median():.5f}'])
    s+=tab('Repeated stochastic construction and scoring at the 16,384-draw reference resolution. Each of 300 fixed posterior/input pairs has three independent repetitions. Columns summarize within-pair sample standard deviations: median and 90th percentile of raw sliced distance divided by the fixed target vector output scale, then median predictive-probability discrepancy spread. Candidate integration is repeated as well, so these values include both construction and scoring randomness; they do not isolate pure construction variance.','tab:stochastic-spread',
      ['Method','Median SW/scale SD','90th pct. SD','Median prob. SD'],rows,'lrrr','footnotesize')
    return s+'\n'+full_w2_appendix()+'\n\\FloatBarrier\n'

if __name__=='__main__':run()
