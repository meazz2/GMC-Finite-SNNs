"""Fresh, fixed-design scalar-marginal checks on frozen regression posteriors.

No training, data split, old result, or numerical-library file is modified.
Two independent reference streams separate sampling scale from closure error.
Gaussian scores integrate empirical-to-Gaussian quantile transport exactly in
real arithmetic; this does not certify population Wasserstein distance.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from threadpoolctl import threadpool_limits
from gaussian_snn.training import load_posterior
from gaussian_snn.sampling import sample_pointwise_marginals
from gaussian_snn.moments import relu_gaussian_moments, affine_gaussian_moments
from gaussian_snn.error_bounds import layer_closure_estimates

OUT = ROOT / "results_networks/regression"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def seed(dataset, training_seed, position, stream):
    return int(np.random.SeedSequence([20260929, dataset, training_seed, position, stream]).generate_state(1)[0])


def gaussian_empirical_w2(samples, mean, variance):
    """Exact quantile-bin integral, not Gaussian candidate sampling."""
    x = np.sort(np.asarray(samples, float).reshape(-1)) - mean
    z = ndtri(np.arange(len(x) + 1, dtype=float) / len(x))
    phi = np.exp(-z*z/2) / np.sqrt(2*np.pi)
    integral_z = phi[:-1] - phi[1:]
    squared = np.mean(x*x) + variance - 2*np.sqrt(max(0, variance))*np.dot(x, integral_z)
    return float(np.sqrt(max(0, squared)))


def empirical_w2(first, second):
    """Exact 1d empirical quantile integration for divisible sample counts."""
    a, b = np.sort(first), np.sort(second)
    if len(a) > len(b):
        a, b = b, a
    if len(b) % len(a):
        raise ValueError("Sample counts must divide for this implementation")
    return float(np.sqrt(np.mean((np.repeat(a, len(b)//len(a))-b)**2)))


def abs_normal(mean, variance, target):
    sd = np.sqrt(max(0, variance))
    if sd == 0:
        return float(abs(mean-target))
    a = (mean-target)/sd
    return float(2*sd*np.exp(-a*a/2)/np.sqrt(2*np.pi) + (mean-target)*(2*ndtr(a)-1))


def gmc(layers, point, high=False):
    mean, covariance = layers[0].conditional(point[None, :])
    basic = refined = 0.0
    diagnostics = []
    options = dict(quadrature_order=32 if high else 16,
                   max_quadrature_order=256 if high else 128,
                   quadrature_atol=1e-12 if high else 1e-10,
                   quadrature_rtol=1e-10 if high else 1e-8)
    for k, layer in enumerate(layers[1:], 1):
        e = layer_closure_estimates(layer, mean, covariance, **options)
        basic = layer.lipschitz*basic + e.estimates.simple_estimate
        refined = layer.lipschitz*refined + e.estimates.refined_estimate
        diagnostics.append(dict(layer=k, lipschitz=layer.lipschitz,
            activation_residual_trace=float(np.trace(e.residual_covariance)),
            basic=basic, refined=refined, **asdict(e.estimates),
            activation=None if e.activation_diagnostics is None else asdict(e.activation_diagnostics)))
        mean, covariance = e.mean, e.covariance
    return mean, covariance, basic, refined, diagnostics


def diagonal_closure(layers, point):
    """Ablation: discard off-diagonal preactivation covariance after each layer."""
    mean, covariance = layers[0].conditional(point[None, :])
    covariance = np.diag(np.diag(covariance))
    for layer in layers[1:]:
        if layer.activation == "relu":
            a = relu_gaussian_moments(mean, covariance)
            mean, covariance = a.mean, a.covariance
        mean, covariance = affine_gaussian_moments(layer, mean, covariance)
        covariance = np.diag(np.diag(covariance))
    return mean, covariance


def protocol():
    files = ["experiments/regression_benchmark.py", "gaussian_snn/distributions.py",
             "gaussian_snn/moments.py", "gaussian_snn/error_bounds.py",
             "gaussian_snn/training.py", "gaussian_snn/sampling.py"]
    return dict(version=1, date="2026-09-29", datasets=["concrete", "energy"],
        training_seeds=[0, 1, 2], points_per_checkpoint=24,
        point_selection="24 equally spaced positions from the fixed test arrays, rounded down; no outcome selection",
        source="Frozen 8-32-32-output variational posteriors; no new training. Existing test sets previously inspected; exploratory follow-up.",
        reference_counts=[8192, 32768], streams=2, source_fit_draws=2048,
        seed_formula="SeedSequence([20260929,dataset_index,training_seed,test_position,stream]); reference streams 0/1; fitting stream 2",
        methods=["gmc_full", "gmc_diagonal", "sample_fitted_gaussian", "direct_mc"],
        distance="Full scalar W2 for concrete; each scalar marginal W2 for two-output energy, never called full joint W2. Gaussian candidates have exact empirical-reference quantile integrals.",
        units="All distances and expected absolute losses in training-standardized target units.",
        numerical_guarantee=False, timing="No performance comparison; concurrent experiments may run.",
        code_sha256={f:sha(ROOT/f) for f in files},
        sources_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p)
            for dataset in ["concrete", "energy"]
            for p in [ROOT/f"results_paper/datasets/{dataset}/processed.npz"]+
                [ROOT/f"results_paper/models/{dataset}/seed_{s}/posterior.npz" for s in [0,1,2]]},
        python=sys.version, numpy=np.__version__, platform=platform.platform())


def run(smoke=False):
    destination = OUT / "smoke" if smoke else OUT
    destination.mkdir(parents=True, exist_ok=True)
    settings = protocol()
    settings["smoke"] = smoke
    existing = destination / "protocol.json"
    if existing.exists() and json.loads(existing.read_text()) != settings:
        raise ValueError("Protocol or code changed: use a new output directory, never mix runs")
    dump(existing, settings)  # Saved before evaluating any cell.
    all_rows = []
    for di, dataset in enumerate(settings["datasets"][:1] if smoke else settings["datasets"]):
        data = np.load(ROOT/f"results_paper/datasets/{dataset}/processed.npz")
        positions = np.linspace(0, len(data["x_test"])-1, 24, dtype=int)
        if smoke:
            positions = positions[:1]
        for training_seed in ([0] if smoke else settings["training_seeds"]):
            directory = destination / dataset / f"seed_{training_seed}"
            directory.mkdir(parents=True, exist_ok=True)
            completed = directory / "complete.json"
            if completed.exists():
                manifest = json.loads(completed.read_text())
                if manifest["protocol_sha256"] != sha(existing):
                    raise ValueError("Completed run protocol mismatch")
                for name, value in manifest["files_sha256"].items():
                    assert sha(directory/name) == value
                all_rows += json.loads((directory/"metrics.json").read_text())
                continue
            layers, task, noise = load_posterior(ROOT/f"results_paper/models/{dataset}/seed_{training_seed}/posterior.npz")
            assert task == "regression"
            records, details = [], []
            started = time.perf_counter()
            count = 4096 if smoke else 32768
            for position in positions:
                point, target = data["x_test"][position], data["y_test"][position]
                gm, gc, basic, refined, diag = gmc(layers, point)
                hm, hc, hb, hr, _ = gmc(layers, point, high=True)
                dm, dc = diagonal_closure(layers, point)
                refs = [sample_pointwise_marginals(layers, point[None], count,
                        seed(di, training_seed, int(position), stream))[:, 0, :] for stream in [0,1]]
                fit = sample_pointwise_marginals(layers, point[None], 2048,
                        seed(di, training_seed, int(position), 2))[:, 0, :]
                fm, fv = np.mean(fit, axis=0), np.var(fit, axis=0)
                np.savez_compressed(directory/f"point_{position:03d}.npz", reference=refs[0],
                    reference_repeat=refs[1], source_fit=fit, gmc_mean=gm, gmc_covariance=gc,
                    diagonal_mean=dm, diagonal_covariance=dc, input=point, target=target)
                details.append(dict(position=int(position), layers=diag))
                for output in range(len(gm)):
                    target_value = float(target[output])
                    repeated = empirical_w2(refs[0][:,output], refs[1][:,output])
                    target_sd = float(np.mean([r[:,output].std() for r in refs]))
                    for method, mean, variance in [
                        ("gmc_full", gm[output], gc[output,output]),
                        ("gmc_diagonal", dm[output], dc[output,output]),
                        ("sample_fitted_gaussian", fm[output], fv[output]),
                        ("direct_mc", fm[output], fv[output])]:
                        scores, low_scores, abs_errors, nll_errors = [], [], [], []
                        for reference in refs:
                            r = reference[:,output]
                            nlow = 2048 if smoke else 8192
                            if method == "direct_mc":
                                scores.append(empirical_w2(fit[:,output], r))
                                low_scores.append(empirical_w2(fit[:,output], r[:nlow]))
                                absolute = float(np.mean(abs(fit[:,output]-target_value)))
                                residual = (fit[:,output]-target_value)/noise[output]
                                nll = -float(logsumexp(-residual*residual/2)-np.log(len(fit))-np.log(noise[output]*np.sqrt(2*np.pi)))
                            else:
                                scores.append(gaussian_empirical_w2(r, mean, variance))
                                low_scores.append(gaussian_empirical_w2(r[:nlow], mean, variance))
                                absolute = abs_normal(mean, variance, target_value)
                                pv = variance + noise[output]**2
                                nll = float(.5*(np.log(2*np.pi*pv)+(mean-target_value)**2/pv))
                            abs_errors.append(abs(absolute-float(np.mean(abs(r-target_value)))))
                            residual = (r-target_value)/noise[output]
                            rnll = -float(logsumexp(-residual*residual/2)-np.log(len(r))-np.log(noise[output]*np.sqrt(2*np.pi)))
                            nll_errors.append(abs(nll-rnll))
                        records.append(dict(dataset=dataset, training_seed=training_seed,
                            position=int(position), test_index=int(data["test_indices"][position]),
                            output=output, method=method, scalar_w2=float(np.mean(scores)),
                            scalar_w2_low_resolution=float(np.mean(low_scores)),
                            reference_repeat_w2=repeated, reference_sd=target_sd,
                            bound_basic=basic if method=="gmc_full" else None,
                            bound_refined=refined if method=="gmc_full" else None,
                            bound_to_reference_sd=refined/target_sd if method=="gmc_full" and target_sd>0 else None,
                            expected_absolute_loss_error=float(np.mean(abs_errors)),
                            predictive_nll_discrepancy=float(np.mean(nll_errors)),
                            mean_error=float(np.mean([abs(mean-r[:,output].mean()) for r in refs])),
                            variance=float(variance),
                            quadrature_mean_difference=float(np.linalg.norm(gm-hm)),
                            quadrature_covariance_difference=float(np.linalg.norm(gc-hc)),
                            quadrature_bound_difference=abs(refined-hr),
                            numerical_certificate=False))
                print(f"{dataset} seed={training_seed} position={position}: B={refined:.5g}", flush=True)
            dump(directory/"metrics.json", records)
            dump(directory/"diagnostics.json", details)
            dump(completed, dict(protocol_sha256=sha(existing), elapsed_seconds=time.perf_counter()-started,
                files_sha256={p.name:sha(p) for p in directory.iterdir() if p.is_file() and p.name!="complete.json"}))
            all_rows.extend(records)
    dump(destination/"metrics.json", all_rows)
    summaries=[]
    for dataset in sorted(set(r["dataset"] for r in all_rows)):
        for method in settings["methods"]:
            rows=[r for r in all_rows if r["dataset"]==dataset and r["method"]==method]
            summary=dict(dataset=dataset, method=method, n_marginals=len(rows))
            for key in ["scalar_w2", "scalar_w2_low_resolution", "reference_repeat_w2", "reference_sd", "bound_basic", "bound_refined", "bound_to_reference_sd", "expected_absolute_loss_error", "predictive_nll_discrepancy", "mean_error"]:
                means=[np.mean([r[key] for r in rows if r["training_seed"]==s and r[key] is not None])
                       for s in sorted(set(r["training_seed"] for r in rows))]
                if means and np.isfinite(means).all():
                    summary[key]=float(np.mean(means))
                    summary[key+"_seed_sd"]=float(np.std(means,ddof=1)) if len(means)>1 else 0.
            summaries.append(summary)
    dump(destination/"summary.json", summaries)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.smoke)
