"""Create a concise point-by-point response using final manuscript references."""
import re
from research_revision.data import ROOT,OUT
from research_revision.referee_text import records

def run():
    aux=(ROOT/'output/pdf/gmc_jmlr_five_datasets.aux').read_text(encoding='utf-8',errors='replace')
    def number(label):
        found=re.search(r'\\newlabel\{'+re.escape(label)+r'\}\{\{([^}]+)\}\{([^}]+)\}',aux)
        assert found is not None,label
        return found.group(1)
    p,_=records()
    s=r'''\documentclass[11pt,letterpaper]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,booktabs}
\usepackage[margin=1in]{geometry}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setlength{\emergencystretch}{2em}
\title{Response to referee comments}
\author{}
\date{19 October 2026}
\begin{document}
\maketitle
\noindent Manuscript: \emph{Wasserstein Error Bounds for Gaussian Moment Closure in Finite Stochastic Neural Networks}.

We addressed the report by expanding implementation and validation documentation, narrowing close-ranking claims, reporting inputwise predictive-bound diagnostics, and adding the suggested related work. The trained parameter laws and original configuration selections are unchanged. The new analyses use the saved numerical results.

\section*{1 Mixture comparison and reproducibility}
\textbf{Comment.} Identify the mixture implementation, specify its numerical choices and departures from the published method, provide executable artifacts, and report the evaluated validation tradeoff.

\textbf{Response.} Appendix H now identifies our NumPy grid-signature reimplementation of Algorithms 1--3 of Adams et al. and specifies one-dimensional grid initialization and Lloyd stopping, Gaussian cell probabilities and distortion integration, integer-product grid allocation and tie resolution, covariance eigenspace conventions, deterministic farthest-point compression initialization, unweighted Lloyd centers, weighted moment matching, empty clusters, and the final uncompressed affine mixture.

The documented departures include an at-most-$B$ product budget, finite-iteration computed univariate grids, an assigned-cluster feasible transport cost in the evaluated allowance, and our layer propagation factor. The cross-shaped alternative is outside the evaluated candidate grid. The warm-timing description explicitly excludes grid preprocessing and reused parameter-constant initialization while retaining inputwise decomposition, allocation, compression, propagation, and native allowance work.

Figure @@frontier@@ displays all 23 evaluated configurations per dataset, including settings above the 100 ms cap. Table @@grid@@ gives every Adams pair and GMC; the complete 115-row grid is in the supplement. The best unrestricted Adams validation scores remain above GMC on all five supplied parameter laws. The revised comparison is explicitly conditional on this implementation, candidate grid, and the supplied posterior laws.

The accompanying version 1.1.0 reproducibility supplement contains all fifteen fitted parameter laws, fixed evaluation inputs, selections, numerical records, implementation sources, pinned dependencies, and executable table and figure builders. A checksum manifest identifies the snapshot. A clean extraction was tested for checksum verification, complete table replay, and fresh reconstruction of all five approximation families against a retained example. The reconstructed law arrays match the retained example with zero maximum difference in the tested environment. An independent reconstruction of all 23 configurations for one validation input also matched the saved scores within $9\times10^{-16}$. The supplement distinguishes replay of saved measurements from fresh sampling or machine-dependent timing.

\section*{2 Decisive gaps and close empirical rankings}
\textbf{Comment.} Reference-repeat distances are not error bars on paired differences. Narrow close Sobol and sampling-control rankings unless additional paired uncertainty is established, and distinguish fidelity from label accuracy.

\textbf{Response.} We chose the suggested narrowing rather than presenting a new paired uncertainty claim. The abstract now describes GMC and conditional Sobol as having comparable empirical raw-logit sliced distances at the tested resolutions while retaining the measured time and storage savings. We removed the four-of-five raw and all-five contrast ranking headlines from the experiments and discussion. The manuscript explicitly states that the reported resolution and repeat diagnostics do not establish paired population-approximation advantages for these close comparisons.

The Adams comparison remains conditional on the selected grid-signature configurations, our implementation, and the supplied parameter laws. We now use ``distributional fidelity'' where ``accuracy'' could be interpreted as label prediction. The abstract and conclusion preserve this meaning, and the results discussion retains the fact that Adams has lower label NLL on all five datasets. No reference-repeat score is subtracted from any distance.

\section*{3 Informative predictive conditions}
\textbf{Comment.} Report fractions satisfying the decision-margin and finite-NLL conditions, probability-limit sizes, and the role of predictive-integration error. Treat unverified calculations as diagnostics of the ideal bound.

\textbf{Response.} Section @@predictsec@@ and Table @@predicttable@@ apply the strict conditions to all 1,000 test inputs for each of the three posterior networks per dataset. Table @@counts@@ reports the corresponding counts and necessary threshold conditions. Each dataset therefore has 3,000 equally weighted diagnostic evaluations of 1,000 common inputs under three posteriors.

\begin{center}
\begin{tabular}{lrr}
\toprule
Dataset & Decision condition (\%) & Finite NLL condition (\%)\\
\midrule
'''
    for name,label in [('mnist','MNIST'),('fashion_mnist','Fashion-MNIST'),('optdigits','Optdigits'),('kmnist','KMNIST'),('cifar10','CIFAR-10')]:
        r=p.loc[name];s+=f'{label} & {r.decision_percent:.1f} & {r.nll_percent:.1f} \\\\\n'
    s+=r'''\bottomrule
\end{tabular}
\end{center}

Table @@predicttable@@ also reports the median and 90th percentile of the per-class probability allowance $\widehat\delta=\widehat B/(2\sqrt2)$ and the median finite NLL limit. Median probability allowances range from 0.231 to 1.130; values at least one are vacuous. Conditional finite-NLL medians range from 0.298 to 1.702. We state plainly that the decision condition is broadly informative only on Optdigits in these experiments; the other four datasets qualify on at most 11.3\% of inputs.

These are plug-in diagnostics based on ordinary floating-point refined allowances and saved 4,096-draw Gaussian predictive averages. They are not certificates for computed predictions. Equation @@integration@@ explicitly gives the computed-probability bound with an additional rigorously valid uniform integration allowance $\rho$; the decision and NLL conditions then use $\delta+\rho$. Numerical moment discrepancies must also be enclosed for a rigorous numerical guarantee. This addresses the requested interpretation without claiming an interval-arithmetic implementation.

\section*{4 Related Gaussian distribution geometry}
\textbf{Response.} We verified the suggested reference and added Antonov, Balasubramanian, Lipton, and Lopez de Prado (2024), \emph{A Geometric Approach to Asset Allocation with Investor Views}, \mbox{arXiv:2406.01199}, in Section 2 immediately after the classical Gaussian transport formula. The new text describes its generalized Gaussian barycenter application as related context. The classical transport references remain the foundation for the covariance formula, and no stochastic-layer closure result is attributed to the asset-allocation paper.

\end{document}
'''
    labels={'frontier':'fig:validation-tradeoff','grid':'tab:validation-grid','predictsec':'sec:predictive-diagnostics',
      'predicttable':'tab:predictive-diagnostics','counts':'tab:predictive-counts','integration':'use:eq:computed-probability'}
    for key,label in labels.items():s=s.replace('@@'+key+'@@',number(label))
    assert '@@' not in s
    path=ROOT/'output/paper/gmc_jmlr_five_datasets/gmc_response_to_referee.tex'
    path.write_text(s,encoding='utf-8')
    print(path)

if __name__=='__main__':run()
