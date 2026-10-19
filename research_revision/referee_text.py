"""Manuscript additions responding to the October 2026 referee report."""
import json,re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from research_revision.data import ROOT,OUT,DATASETS,sha

NAMES={'mnist':'MNIST','fashion_mnist':'Fashion-MNIST','optdigits':'Optdigits','kmnist':'KMNIST','cifar10':'CIFAR-10'}

def records():
    directory=OUT/'referee_revision'
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['analysis_source_sha256']==sha(ROOT/'research_revision/referee_revision.py')
    for name,value in {**manifest['inputs'],**manifest['outputs']}.items():assert sha(ROOT/name)==value
    return pd.read_csv(directory/'predictive_summary.csv').set_index('dataset'),pd.read_csv(directory/'validation_grid.csv')

def validation_figure(destination):
    _,grid=records()
    colors={'gmc':'C0','adams':'C1','rb':'C2','fit':'C3','mc':'C4'}
    names={'gmc':'GMC','adams':'Adams grid','rb':'Conditional Sobol','fit':'Fitted Gaussian','mc':'Direct MC'}
    fig,axes=plt.subplots(2,3,figsize=(6.6,4.5),layout='constrained')
    for ax,name in zip(axes.flat,DATASETS):
        for family in ('gmc','adams','rb','fit','mc'):
            g=grid[(grid.dataset==name)&(grid.family==family)]
            ax.scatter(g.mean_construction_ms,g.validation_sw2,s=17,color=colors[family],alpha=.8,zorder=3)
            frontier=g[g.pareto_within_family].sort_values('mean_construction_ms')
            ax.plot(frontier.mean_construction_ms,frontier.validation_sw2,lw=.8,color=colors[family],alpha=.8)
            chosen=g[g.selected]
            ax.scatter(chosen.mean_construction_ms,chosen.validation_sw2,s=65,marker='*',facecolor=colors[family],edgecolor='black',linewidth=.5,zorder=5)
        ax.axvline(100,color='0.45',ls='--',lw=.8)
        ax.set(xscale='log',yscale='log',title=NAMES[name],xlabel='Construction (ms)',ylabel='Validation SW$_2$')
        ax.tick_params(labelsize=8);ax.grid(alpha=.15)
    legend=axes.flat[-1];legend.set_axis_off()
    handles=[Line2D([],[],color=colors[f],marker='o',ls='-',markersize=4,label=names[f]) for f in colors]
    handles.extend([Line2D([],[],marker='*',markerfacecolor='white',markeredgecolor='black',ls='',markersize=9,label='Selected configuration'),Line2D([],[],color='0.45',ls='--',label='100 ms mean cap')])
    legend.legend(handles=handles,loc='center',frameon=False,fontsize=8.5)
    fig.savefig(destination/'figures/validation_tradeoff.pdf');plt.close(fig)

def predictive_section():
    p,_=records()
    s=r'''
\subsection{Predictive usefulness of the ideal bound}\label{sec:predictive-diagnostics}
We evaluate the conditions in Proposition~\ref{use:predictive} at all 1,000 test inputs of each posterior. Write $\widehat\delta_i=\widehat B_i/(2\sqrt2)$ for the saved refined allowance and $\widehat\pi_i$ for the 4,096-draw Gaussian predictive average. The decision diagnostic is $\widehat\pi_{i,(1)}-\widehat\pi_{i,(2)}>2\widehat\delta_i$, where $(1)$ and $(2)$ denote the two largest coordinates. The NLL diagnostic is $\widehat\pi_{i,y_i}>\widehat\delta_i$, with reported limit $\log\{\widehat\pi_{i,y_i}/(\widehat\pi_{i,y_i}-\widehat\delta_i)\}$. These are plug-in diagnostics of the ideal bound: the floating-point allowances and predictive integration errors have not been rigorously enclosed. A guarantee for computed probabilities requires the additional integration allowance in~\eqref{use:eq:computed-probability}.

\begin{table}[!htbp]
\centering\footnotesize
\begin{tabular}{lrrrrr}
\toprule
Dataset & Decision (\%) & Finite NLL (\%) & Median $\widehat\delta$ & 90th pct. & Median NLL limit\\
\midrule
'''
    for name in DATASETS:
        r=p.loc[name]
        s+=f"{NAMES[name]} & {r.decision_percent:.1f} & {r.nll_percent:.1f} & {r.median_delta:.3f} & {r.q90_delta:.3f} & {r.median_finite_nll:.3f} \\\\\n"
    s+=r'''\bottomrule
\end{tabular}
\caption{Plug-in predictive diagnostics over 3,000 evaluations per dataset: 1,000 common inputs under each of the three posterior networks. Decision and finite-NLL percentages count their respective strict inequalities. Probability limits are per class and are shown without clipping at one. The last column is conditional on a finite NLL diagnostic. These are diagnostics of the ideal formulas, not numerical certificates.}\label{tab:predictive-diagnostics}
\end{table}

'''
    rates=', '.join(f'{p.loc[n,"decision_percent"]:.1f}\\%' for n in DATASETS)
    finite=', '.join(f'{p.loc[n,"nll_percent"]:.1f}\\%' for n in DATASETS)
    s+=f"Table~\\ref{{tab:predictive-diagnostics}} gives decision-diagnostic rates of {rates} on MNIST, Fashion-MNIST, Optdigits, KMNIST, and CIFAR-10, respectively. The corresponding finite-NLL rates are {finite}. Optdigits is the main regime in which the decision condition is informative; the other four qualify on at most 11.3\\% of inputs. The per-class probability limits are much larger than the observed predictive discrepancies in Table~\\ref{{tab:five-main}}. Thus the predictive theorem gives sufficient conditions whose practical reach is limited by the propagated allowance. Appendix~\\ref{{app:predictive-diagnostics}} gives counts and threshold diagnostics.\n\n\\FloatBarrier\n"
    return s

def validation_appendix():
    _,g=records()
    s=r'''
\paragraph{Validation error and time for the evaluated grid.}
Figure~\ref{fig:validation-tradeoff} displays all 23 configurations per dataset, including settings outside the 100\,ms selection cap. Table~\ref{tab:validation-grid} gives every Adams pair together with GMC; the accompanying supplement includes the complete 115-row grid for all families. Each displayed score averages the same 30 validation inputs within each of three posterior networks, and each time averages three fixed inputs with three warm repetitions per network. A point is dominated within its family when another evaluated setting has no larger score or time and improves at least one. The lines in the figure connect the nondominated evaluated settings; they do not interpolate unevaluated configurations.

\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrr}
\toprule
Setting & MNIST & Fashion & Optdigits & KMNIST & CIFAR-10\\
\midrule
'''
    configs=['gmc']+[f'adams_b{b}_c{c}' for b,c in ((1,1),(4,1),(4,5),(10,1),(10,5),(16,1),(16,5),(16,32),(32,1),(32,5),(64,1),(64,5),(128,1),(128,5))]
    for config in configs:
        label='GMC' if config=='gmc' else '('+','.join(re.search(r'b(\d+)_c(\d+)',config).groups())+')'
        cells=[]
        for name in DATASETS:
            r=g[(g.dataset==name)&(g.config==config)].iloc[0]
            value=f'{r.validation_sw2:.3f} ({r.mean_construction_ms:.1f})'
            if r.selected:value=r'\textbf{'+value+'}'
            cells.append(value)
        s+=label+' & '+' & '.join(cells)+' \\\\\n'
    return s+r'''\bottomrule
\end{tabular}
\caption{Validation mean raw-logit empirical sliced $W_2$ with mean construction time in milliseconds in parentheses. Adams settings are $(B,C)$; bold entries are selected under the 100\,ms cap within their family. All evaluated Adams configurations are retained, including ineligible ones. Fashion denotes Fashion-MNIST.}\label{tab:validation-grid}
\end{table}
\FloatBarrier

'''

def implementation_text():
    return r'''
\paragraph{Versioned grid-signature implementation.}
The experiments use our NumPy implementation of the grid-signature and means-clustering construction in Algorithms~1--3 of \citet{adams2026}, released in the accompanying supplement as version 1.1.0. The following numerical choices fix the implementation used for every reported configuration.

For a component $\mathcal N(m,\Sigma)$, write $\Sigma=V\operatorname{diag}(\lambda)V^\top$ with eigenvalues in descending order. Each one-dimensional standard-normal grid of size $n\leq128$ starts at the mid-quantiles $\Phi^{-1}\{(j-1/2)/n\}$. We update its nodes to the Gaussian conditional means of their midpoint Voronoi cells, symmetrize the nodes, and stop at maximum node change below $10^{-12}$ or 2,000 iterations. Gaussian CDF and density differences give the cell probabilities and squared distortions $d_n$ by interval integration. The finite iteration is not assumed to establish global grid optimality.

For a per-component budget $B$, integer dynamic programming minimizes $\sum_j\lambda_jd_{n_j}$ subject to $\prod_jn_j\leq B$. At each budget state it examines $n_j=1,\ldots,b$, takes the first minimum, and passes residual budget $\lfloor b/n_j\rfloor$ to the next axis. This at-most-$B$ convention can use fewer than $B$ Cartesian points, rather than requiring the product to equal $B$. Nodes are transformed by $m+V\operatorname{diag}(\sqrt\lambda)z$, and their weights are products of the one-dimensional cell probabilities times the component weight. Zero eigenvalues are omitted; positive eigenvalues are retained without rank truncation. Repeated eigenspaces use NumPy's eigenvector convention.

Compression starts at the first component mean and successively adds the mean farthest from the selected centers, with first-index tie resolution. Euclidean Lloyd iterations assign means to their nearest centers and update unweighted centers, stopping at unchanged assignments or 50 iterations. Empty clusters retain their previous centers during iteration and are omitted from the returned mixture. Each occupied cluster is then replaced by its probability-weighted mean and total covariance, including the between-mean term. Compression occurs before each signature; the final affine mixture is retained without another compression.

These choices specify our implementation of the grid branch. The published cross-shaped alternative is outside this comparison. Our reported baseline allowance uses the feasible original-component-to-assigned-cluster Gaussian coupling cost, instead of solving the component-transport linear program, and the factor $\sqrt{\lambda_{\max}(\E W^\top W)}$ from Lemma~\ref{lem:propagation}. These choices affect the evaluated allowance and its computation; the cluster moments and signature construction determine the returned mixture law.

Reported warm construction times exclude one-time construction and caching of the one-dimensional grids and initialization of reused layer-parameter constants. Every candidate is warmed before timing. Covariance decomposition, grid allocation, compression, signature propagation, and the native allowance work for each input remain inside the construction timer. Data loading, training, reference generation, and scoring are separate. This timing scope is shared by the validation cap and the test-time comparisons.

'''

def predictive_appendix():
    p,_=records()
    s=r'''
\FloatBarrier
\subsection{Inputwise predictive diagnostics}\label{app:predictive-diagnostics}
Each diagnostic pairs the saved refined allowance and Gaussian predictive vector at the same evaluation input. Positions, labels, and seed identifiers are checked before applying the strict inequalities. The decision condition can only hold when $\widehat B<\sqrt2$, because a probability margin is at most one. The finite-NLL condition additionally depends on the true-label probability. No reference-repeat distance is subtracted from an allowance or score. A probability limit at least one is vacuous; Table~\ref{tab:predictive-counts} reports the fraction below one. Integration and moment errors are not interval-enclosed, so all counts are plug-in diagnostics rather than certificates for computed predictions.

\begin{table}[!htbp]
\centering\footnotesize
\begin{tabular}{lrrrr}
\toprule
Dataset & Decision count & Finite NLL count & $\widehat B<\sqrt2$ (\%) & $\widehat\delta<1$ (\%)\\
\midrule
'''
    for name in DATASETS:
        r=p.loc[name]
        s+=f'{NAMES[name]} & {int(r.decision_count)}/3000 & {int(r.nll_count)}/3000 & {r.necessary_decision_percent:.1f} & {r.nonvacuous_probability_percent:.1f} \\\\\n'
    return s+r'''\bottomrule
\end{tabular}
\caption{Inputwise counts underlying Table~\ref{tab:predictive-diagnostics}. Necessary threshold conditions alone do not imply the decision or NLL condition.}\label{tab:predictive-counts}
\end{table}
\FloatBarrier
'''

def revise(s,destination,efficiency,full):
    validation_figure(destination)
    s=s.replace('The Gaussian covariance transport formula is classical~\\citep{dowson1982}.',r'''The Gaussian covariance transport formula is classical~\citep{dowson1982}. Related applications include generalized Wasserstein barycenters for combining Gaussian prior information and investor views~\citep{antonov2024}. That distributional aggregation problem provides context for Gaussian transport geometry; the closure error considered here comes from stochastic network layers.''')
    # Narrow close comparisons and distinguish fidelity from label prediction.
    s=s.replace("GMC's accuracy and efficiency advantage over the selected Adams mixtures", "GMC's distributional-fidelity and efficiency advantage over the selected Adams grid-signature mixtures for the supplied parameter laws")
    s=re.sub(r'GMC also has a lower mean raw sliced score than the conditional Sobol mixture on \d datasets and than both sampling controls on all five\.', 'GMC, conditional Sobol, and the sampling controls have comparable empirical raw-logit sliced scores at the tested resolutions.',s)
    s=s.replace('GMC also has the lowest mean contrast-logit sliced score on all five datasets.', 'The contrast-logit scores are also close among GMC, conditional Sobol, and the sampling controls. These close empirical orderings are descriptive; the reported resolution checks do not establish paired population-approximation advantages.')
    s=s.replace('The classification benchmark gives GMC an accuracy--cost advantage over the validation-selected Adams mixtures.', 'For the supplied parameter laws, the classification benchmark gives GMC a distributional-fidelity--cost advantage over the validation-selected Adams grid-signature mixtures in our implementation.')
    s=s.replace('with lower raw sliced scores on four datasets. CIFAR-10 is the exception: conditional Sobol scores 0.0189 against GMC\'s 0.0193. The contrast-logit results in Table~\\ref{tab:contrast-integration} favor GMC on all five datasets.', 'with comparable raw-logit empirical sliced distances at the tested resolutions. The close orders in Tables~\\ref{tab:five-main} and~\\ref{tab:contrast-integration} do not establish a population ranking among GMC, conditional Sobol, and sampling controls.')
    s=s.replace('Across five classification datasets, GMC combines lower full and sliced empirical Wasserstein error than the selected Adams mixtures with faster construction and smaller retained representations.', 'For the supplied parameter laws and evaluated grid-signature implementation, GMC combines lower full and sliced empirical Wasserstein scores than the selected Adams mixtures with faster construction and smaller retained representations. These gains concern fidelity to fixed network laws; label NLL gives a different ranking.')
    # Make computed-probability guarantees explicit without presenting the diagnostics as certification.
    old=r'''For a computed Gaussian predictive average, an additional integration
error bound can be added to $\delta$. The distributional error bound $B$ includes
numerical moment discrepancies through~\eqref{th:eq:numrecurrence}.'''
    new=r'''For a computed predictive vector $\widehat\pi^Q$ with a rigorously valid uniform integration allowance $\rho$, the triangle inequality gives
\begin{equation}\label{use:eq:computed-probability}
 \max_c|\pi_c^P-\widehat\pi_c^Q|\leq\delta+\rho.
\end{equation}
The decision and NLL statements then use $\widehat\pi^Q$ and $\delta+\rho$. The distributional allowance $B$ must also include the numerical moment discrepancies in~\eqref{th:eq:numrecurrence}. The empirical diagnostics below evaluate these ideal-bound formulas without claiming interval-enclosed computed-probability guarantees.'''
    assert old in s;s=s.replace(old,new)
    s=s.replace('The comparison includes GMC, Adams GMM,',r'The comparison includes GMC, our NumPy reimplementation of the Adams grid-signature GMM (Algorithms~1--3 in \citealp{adams2026}; Appendix~\ref{app:repro}),')
    marker='Prediction is evaluated on 1,000 inputs per network'
    idx=s.index(marker)
    tradeoff=r'''\paragraph{Validation error--time tradeoff.}
Figure~\ref{fig:validation-tradeoff} displays all 23 evaluated configurations per dataset, including those outside the 100\,ms cap. Increasing the Adams grid budget can improve its mean validation score, although the improvement beyond the selected setting is small on this grid. The best unrestricted Adams scores are 0.594, 0.558, 0.215, 0.701, and 0.317 for MNIST, Fashion-MNIST, Optdigits, KMNIST, and CIFAR-10, respectively; their mean construction times are 165.9, 163.5, 77.0, 166.1, and 192.2\,ms. Thus the observed gap is present across the evaluated Adams tradeoff, rather than being created solely by discarding settings above 100\,ms. Table~\ref{tab:validation-grid} gives every evaluated Adams pair, and the supplement includes all 115 family/configuration/dataset results. These statements concern this candidate grid and implementation.

\begin{figure}[!htbp]
\centering\includegraphics[width=\textwidth]{figures/validation_tradeoff.pdf}
\caption{Validation error--time results for all evaluated configurations. Stars mark the family-wise choices under the 100\,ms mean construction cap. Points retain settings outside the cap; lines connect within-family nondominated evaluated settings. Scores and times average the same three trained posteriors, with the sampling and timing subsets specified in Appendix~\ref{app:five-protocol}.}\label{fig:validation-tradeoff}
\end{figure}

'''
    s=s[:idx]+tradeoff+s[idx:]
    idx=s.index('\\subsection{Full-dimensional classification Wasserstein distance}')
    s=s[:idx]+predictive_section()+s[idx:]
    # Appendix H records numerical choices and the evaluated central baseline grid.
    idx=s.index('The complete Adams validation candidate set is')
    s=s[:idx]+implementation_text()+s[idx:]
    idx=s.index('\\section{Additional experimental details}')
    s=s[:idx]+validation_appendix()+s[idx:]
    s=s.replace('\\bibliography{references}',predictive_appendix()+'\n\\bibliography{references}')
    discussion_marker='The sharpness and averaging studies explain different mechanisms behind these results.'
    idx=s.index(discussion_marker)
    summary=r'''The predictive diagnostics show the practical limits of the current allowances. The decision condition qualifies on only 1.0\% of MNIST inputs, 0.3\% of Fashion-MNIST, 11.3\% of KMNIST, and 2.1\% of CIFAR-10, compared with 87.8\% on Optdigits (Table~\ref{tab:predictive-diagnostics}). Finite-NLL diagnostics occur more often, but the associated limits can be large. The theorem supplies sufficient conditions; these calculations do not certify the computed predictions because moment and predictive-integration errors have not been rigorously enclosed. Table~\ref{tab:predictive-counts} gives the inputwise counts.

'''
    s=s[:idx]+summary+s[idx:]
    # Availability is independent of the paper's results narrative and contains no internal result paths.
    idx=s.index('% Before submission, insert the verified declarations here:')
    availability=r'''\section*{Reproducibility and availability}
A versioned reproducibility supplement (version 1.1.0, 19 October 2026) accompanies this manuscript. It contains the numerical implementation, fifteen trained Gaussian parameter laws, fixed evaluation inputs, saved configuration selections, per-input numerical records, and the complete validation error--time grid. Executable analysis and manuscript builders reproduce the tables and figures from the saved records. A fresh-construction check verifies all five approximation families against a retained example. Source and input checksums, pinned dependencies, and instructions distinguish table replay from fresh timing or network sampling.

'''
    s=s[:idx]+availability+s[idx:]
    a=s.index('Across five classification datasets, GMC achieves',s.index('\\begin{abstract}'))
    b=s.index('\\end{abstract}',a)
    s=s[:a]+f'''For the supplied parameter laws, GMC has {efficiency['adams_raw_sw2']}-fold lower mean empirical raw-logit sliced-Wasserstein scores than the validation-selected Adams grid-signature mixtures in our implementation, with {efficiency['adams_construction_ms']}-fold faster warm construction and {efficiency['adams_compact_bytes']}-fold smaller retained representations. Full ten-dimensional empirical transport also favors GMC over those selected mixtures on all five datasets. Relative to validation-selected conditional Sobol mixtures, GMC reduces construction time by factors of {efficiency['rb_construction_ms']} and retained storage by a factor of 193.7, with comparable empirical raw-logit sliced distances at the tested resolutions. Plug-in decision-bound diagnostics qualify 87.8\\% of Optdigits inputs and 0.3--11.3\\% on the other datasets.
'''+s[b:]
    return s

ANTONOV_BIB=r'''
@misc{antonov2024,
 author={Antonov, Alexandre V. and Balasubramanian, Koushik and Lipton, Alexander and Lopez de Prado, Marcos},
 title={A Geometric Approach to Asset Allocation with Investor Views},
 year={2024},eprint={2406.01199},archivePrefix={arXiv},primaryClass={q-fin.MF},
 doi={10.48550/arXiv.2406.01199},url={https://arxiv.org/abs/2406.01199}
}
'''
