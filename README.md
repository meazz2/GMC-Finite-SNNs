# Gaussian Moment Closure for Stochastic Neural Networks

Simulation and dataset code for studying Gaussian moment closure (GMC) in finite stochastic neural networks. The experiments compare distributional approximation error, error bounds, predictive performance, construction time, and retained storage.

The repository contains dataset preparation, model training, controlled simulations, and numerical evaluation. Datasets, trained checkpoints, and saved experimental results are generated when the code runs.

## Installation

Package versions are pinned in [requirements.txt](requirements.txt).

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Quick start

Check module imports and run numerical self-checks without downloading datasets or training models:

```bash
python run_simulations.py check
```

Preview every experiment command without executing it:

```bash
python run_simulations.py all --dry-run
```

Run the complete pipeline, including dataset downloads and training:

```bash
python run_simulations.py all
```

Individual stages can be run by name or number, as described below.

## Experiments

| Stage | Command name | Study | Prerequisites |
| --- | --- | --- | --- |
| 1 | `datasets` | Download and prepare the seven benchmark datasets | Internet access |
| 2 | `train` | Train three Bayesian networks per dataset | Stage 1 |
| 3 | `sharpness` | Scalar sharpness, averaging, conditional covariance concentration, and depth propagation | None |
| 4 | `controlled` | Controlled all-ReLU network grid and numerical-resolution checks | None |
| 5 | `scalar-controls` | Folded-Gaussian and Gaussian-product approximation controls | None |
| 6 | `regression` | Covariance preservation and propagation error on Concrete and Energy | Stage 2 |
| 7 | `classification` | Five-dataset validation selection, test evaluation, and construction timing | Stage 2 |
| 8 | `stress` | Parameter-uncertainty perturbations and selected-configuration comparisons | Stage 7 |
| 9 | `resolution` | Sampling resolution and repeated stochastic construction | Stage 7 |
| 10 | `full-w2` | Full-dimensional empirical Wasserstein comparisons for classification | Stage 7 |
| 11 | `predictive-diagnostics` | Decision and negative log-likelihood allowances from generated probabilities and bounds | Stage 7 |

For example, run the synthetic studies without downloading datasets:

```bash
python run_simulations.py sharpness
python run_simulations.py controlled
python run_simulations.py scalar-controls
```

Or prepare, train, and evaluate the dataset models:

```bash
python run_simulations.py datasets
python run_simulations.py train
python run_simulations.py regression
python run_simulations.py classification
```

Numbers are equivalent to names. For example, `python run_simulations.py 3` runs the sharpness studies.

Use `python run_simulations.py --help` for the complete command description. Individual study modules can also be invoked with `python -m experiments.<module>`; the dry-run output shows the commands used by the launcher.

## Datasets

| Task | Datasets | Targets |
| --- | --- | --- |
| Classification | MNIST, Fashion-MNIST, Optdigits, KMNIST, CIFAR-10 | Ten classes per dataset |
| Regression | Concrete Compressive Strength | Compressive strength |
| Regression | Energy Efficiency | Heating and cooling loads |

Dataset preparation is implemented in [experiments/prepare_datasets.py](experiments/prepare_datasets.py), [experiments/download_datasets.py](experiments/download_datasets.py), [experiments/classification_data.py](experiments/classification_data.py), and [gaussian_snn/datasets.py](gaussian_snn/datasets.py). These modules record source information and file hashes, apply the prescribed splits, and prepare the model inputs.

Dataset models use training seeds **0, 1, and 2**, giving 21 fitted networks. The synthetic studies use their own fixed seeds and grids.

## Approximation methods and evaluation

The experiments include:

- Full-covariance Gaussian moment closure.
- Adams signature-based Gaussian mixtures.
- Conditional Sobol Gaussian mixtures.
- Sample-fitted Gaussian approximations.
- Direct Monte Carlo approximations.
- Diagonal Gaussian closure in the regression comparison.

The classification benchmark selects configurations using validation distributional error under a mean construction-time cap of 100 ms. Test labels do not determine those selections. Predictive probabilities integrate softmax over logit draws; metrics include accuracy, negative log-likelihood, Brier score, and calibration error.

The primary classification distributional comparison uses empirical sliced Wasserstein distance. The separate `full-w2` stage computes full-dimensional empirical transport distances. Regression evaluates scalar Wasserstein distances; Energy results summarize its two output marginals.

The scalar-control comparisons used in the study are the **`original_b32`** rows, which use signature budget 32 and compression cap 5. The module also records the budget-10 comparison.

## Repository structure

```text
run_simulations.py          Numbered experiment launcher and self-checks
requirements.txt           Pinned Python dependencies
gaussian_snn/
    distributions.py       Gaussian layers, mixtures, signatures, transport
    moments.py             Gaussian moment propagation
    error_bounds.py        Local and propagated error-bound calculations
    conditional_sobol.py   Conditional Sobol mixture approximation
    sampling.py            Network marginal sampling and projection distances
    datasets.py            Dataset loading, splits, and preprocessing
    training.py            Variational Bayesian network training
    metrics.py             Predictive and distributional evaluation
experiments/
    ...                    Dataset preparation and individual study modules
```

