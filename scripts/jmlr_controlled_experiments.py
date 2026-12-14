"""Frozen scalar-output checks of finite-network Gaussian closure error.

All evaluated distances are full one-dimensional W2. A finite reference sample
is compared directly to the continuous GMC Gaussian by integrating Gaussian
quantiles over empirical probability bins. No candidate Gaussian is sampled.
The numerical bound evaluations and Monte Carlo comparisons are not population
certificates. Run --freeze once before --run; --summarize only regenerates assets.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from scipy.special import ndtri
from rank_adaptive_snn.core import GaussianAffine
from rank_adaptive_snn.paper_theory import layer_closure_estimates, scalar_relu_gaussian_w2_squared

OUT = ROOT / "results_jmlr" / "controlled"
PAPER = ROOT / "paper" / "gmc_wasserstein_jmlr"
SOURCES = [Path(__file__), ROOT / "rank_adaptive_snn" / "core.py",
           ROOT / "rank_adaptive_snn" / "gaussian_moments.py",
           ROOT / "rank_adaptive_snn" / "paper_theory.py"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    if path.exists():
        raise RuntimeError("Protocol already frozen; refusing to overwrite")
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Fresh controlled, scalar full-W2 checks; every grid outcome retained",
        "widths": [4, 8], "closure_depths": [1, 2, 4, 8],
        "parameter_sd_scales": [0.02, 0.15, 0.5],
        "common_factor_correlations": [0.0, 0.5, 1.0],
        "network_seeds": [101, 202, 303], "mean_weight_operator_norm": 0.8,
        "mean_bias_sd": 0.15, "bias_sd_scale": 0.2,
        "reference_samples_per_stream": 65536,
        "nested_reference_resolutions": [4096, 16384, 65536],
        "reference_streams": 2, "stream_seed_prefix": 904119,
        "small_noise_epsilons": [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625],
        "small_noise_cases": ["boundary_relu", "positive_relu", "positive_identity"],
        "small_noise_samples_per_stream": 262144,
        "base_quadrature": {"quadrature_order": 16, "max_quadrature_order": 128,
                            "quadrature_atol": 1e-10, "quadrature_rtol": 1e-8},
        "check_quadrature": {"quadrature_order": 64, "max_quadrature_order": 512,
                             "quadrature_atol": 1e-13, "quadrature_rtol": 1e-11},
        "network_construction": "Input x=1. Initial affine width h, then d-1 h-to-h ReLU-affine layers, then one h-to-1 ReLU-affine layer. Every mean weight matrix is normalized to spectral norm 0.8; mean biases are independent N(0,0.15^2). Parameter marginal SD is tau/sqrt(fan_in) for each weight and 0.2*tau for each bias. Covariance is diag(s)[(1-rho)I+rho*11^T]diag(s), including weight-bias correlations. rho=1 is rank one. Parameter blocks are independent across layers. Same mean network for all tau/rho at given width/depth/seed.",
        "sampling": "Fresh conditional Gaussian affine draws, using the exact common-factor covariance. Equal to one-input network marginal without storing random weight matrices. Independent streams; nested prefixes only for resolution controls.",
        "distance": "Exact floating-point quantile-bin integral between scalar empirical reference and continuous GMC Gaussian. Independent empirical-reference W2 repeat is reported without subtraction. Full population W2 is not certified.",
        "small_noise_definition": "Z=m+eps*T. boundary_relu: m=0,Y=ReLU(Z). positive_relu: m=1,Y=(1+eps*U)ReLU(Z)+eps*V. positive_identity: m=1,Y=(1+eps*U)Z+eps*V. T,U,V independent standard normals. 3 frozen seeds and two independent streams per case.",
        "reporting": "Retain all cells and samples, including large allowances. Normalize descriptive bounds/errors by GMC output SD (not a universal trivial upper bound). Report quadrature trajectory differences as diagnostics, not certified integration errors. No timing comparisons.",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in SOURCES},
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "blas_threads": 1,
    }
    dump_json(path, protocol)
    print(f"Frozen {path}; grid=216; raw target streams=2 x 65536 per cell", flush=True)


@lru_cache(maxsize=8)
def normal_bins(n):
    edges = ndtri(np.linspace(0, 1, n + 1))
    density = np.exp(-edges * edges / 2) / np.sqrt(2 * np.pi)
    bin_means = n * (density[:-1] - density[1:])
    within = max(0.0, 1 - float(np.mean(bin_means * bin_means)))
    return bin_means, within


def empirical_gaussian_w2(samples, mean, variance):
    values = np.sort(np.asarray(samples, float))
    z, within = normal_bins(len(values))
    sd = np.sqrt(max(0.0, variance))
    # Conditional-mean decomposition avoids subtracting nearly equal moments.
    squared = np.mean((values - mean - sd * z) ** 2) + variance * within
    return float(np.sqrt(max(0.0, squared)))


def reference_repeat_w2(a, b):
    assert len(a) == len(b)
    return float(np.sqrt(np.mean((np.sort(a) - np.sort(b)) ** 2)))


def self_checks():
    assert abs(empirical_gaussian_w2(np.array([2.0]), 0, 9) - np.sqrt(13)) < 1e-12
    assert abs(empirical_gaussian_w2(np.array([1.0, 3.0]), 2, 0) - 1) < 1e-12
    z, within = normal_bins(4096)
    assert abs(empirical_gaussian_w2(z, 0, 1) ** 2 - within) < 1e-14
    known = np.sqrt(1 - 1/np.pi - np.sqrt(0.5 - 1/(2*np.pi)))
    assert abs(scalar_relu_gaussian_w2_squared(0, 1) ** 0.5 - known) < 1e-12
    # Validate conditional factor sampling moments at a deterministic input.
    layer, sd = make_layer(np.array([[0.7, -0.1], [0.2, 0.4]]), np.array([0.1, -0.2]), 0.3, 0.5, "identity")
    x = np.array([[0.5, -1.2]])
    m, c = layer.conditional(x)
    rng = np.random.default_rng(813)
    values = np.repeat(x, 131072, axis=0)
    drawn = sample_affine(layer, sd, values, 0.5, rng)
    assert np.max(np.abs(drawn.mean(0) - m)) < 0.008
    assert np.max(np.abs(np.cov(drawn, rowvar=False) - c)) < 0.005
    print("Analytic quantile-bin and correlated-affine sampling checks passed", flush=True)


def make_layer(weight, bias, tau, rho, activation):
    q, d = weight.shape
    sd = np.r_[np.full(q * d, tau / np.sqrt(d)), np.full(q, 0.2 * tau)]
    covariance = (1 - rho) * np.diag(sd ** 2) + rho * np.outer(sd, sd)
    layer = GaussianAffine(weight, bias, parameter_covariance=covariance, activation=activation)
    layer._controlled_rho = rho
    return layer, sd


def network(width, depth, tau, rho, seed, protocol):
    rng = np.random.default_rng(np.random.SeedSequence([seed, width, depth, 419]))
    dims = [1] + [width] * depth + [1]
    result = []
    for k, (d, q) in enumerate(zip(dims[:-1], dims[1:])):
        weight = rng.standard_normal((q, d))
        weight *= protocol["mean_weight_operator_norm"] / np.linalg.norm(weight, 2)
        bias = protocol["mean_bias_sd"] * rng.standard_normal(q)
        result.append(make_layer(weight, bias, tau, rho, "identity" if k == 0 else "relu"))
    return result


def sample_affine(layer, sd, value, rho, rng):
    activated = layer.activate(value)
    q, d = layer.weight_mean.shape
    weight_sd = sd[:q*d].reshape(q, d)
    bias_sd = sd[q*d:]
    variance = (activated * activated) @ (weight_sd * weight_sd).T + bias_sd * bias_sd
    shared = activated @ weight_sd.T + bias_sd
    result = activated @ layer.weight_mean.T + layer.bias_mean
    result += np.sqrt((1 - rho) * variance) * rng.standard_normal(result.shape)
    result += np.sqrt(rho) * shared * rng.standard_normal((len(value), 1))
    return result


def simulate(layers, n, rng):
    value = np.ones((n, layers[0][0].in_features))
    for layer, sd in layers:
        value = sample_affine(layer, sd, value, layer._controlled_rho, rng)
    return value[:, 0] if value.shape[1] == 1 else value


def propagate(layers, options):
    mean, covariance = layers[0][0].conditional(np.ones((1, layers[0][0].in_features)))
    bound, basic = 0.0, 0.0
    diagnostics = []
    for k, (layer, _) in enumerate(layers[1:], 1):
        step = layer_closure_estimates(layer, mean, covariance, **options)
        bound = layer.lipschitz * bound + step.estimates.refined_estimate
        basic = layer.lipschitz * basic + step.estimates.simple_estimate
        diagnostics.append({"layer": k, "propagation_factor": layer.lipschitz,
            "mean": step.mean.tolist(), "covariance": step.covariance.tolist(),
            "refined_bound": bound, "basic_bound": basic,
            "residual_trace": step.estimates.residual_trace,
            "local_bound": step.estimates.refined_estimate,
            "moment_decomposition_error": step.moment_decomposition_error_frobenius,
            "bound_diagnostics": asdict(step.estimates),
            "quadrature_diagnostics": asdict(step.activation_diagnostics) if step.activation_diagnostics else None})
        mean, covariance = step.mean, step.covariance
    return float(mean[0]), float(covariance[0, 0]), float(bound), float(basic), diagnostics


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_protocol(protocol):
    for name, digest in protocol["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise RuntimeError(f"Source changed after protocol freeze: {name}")


def run():
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    verify_protocol(protocol)
    self_checks()
    samples_dir = OUT / "samples"
    samples_dir.mkdir(exist_ok=True)
    rows, resolution_rows, layer_records = [], [], []
    start = time.monotonic()
    total = 216
    for width in protocol["widths"]:
      for depth in protocol["closure_depths"]:
       for tau_i, tau in enumerate(protocol["parameter_sd_scales"]):
        for rho_i, rho in enumerate(protocol["common_factor_correlations"]):
         for seed in protocol["network_seeds"]:
            cell = f"w{width}_d{depth}_t{tau_i}_r{rho_i}_s{seed}"
            layers = network(width, depth, tau, rho, seed, protocol)
            mean, variance, bound, basic, diagnostic = propagate(layers, protocol["base_quadrature"])
            cm, cv, cb, _, checked = propagate(layers, protocol["check_quadrature"])
            stream_seed = [protocol["stream_seed_prefix"], width, depth, tau_i, rho_i, seed]
            targets = [simulate(layers, protocol["reference_samples_per_stream"],
                       np.random.default_rng(np.random.SeedSequence(stream_seed + [stream]))) for stream in range(2)]
            arrays = {"target_0": targets[0], "target_1": targets[1]}
            for k, (layer, sd) in enumerate(layers):
                arrays[f"mean_weight_{k}"] = layer.weight_mean
                arrays[f"mean_bias_{k}"] = layer.bias_mean
                arrays[f"parameter_sd_{k}"] = sd
            np.savez_compressed(samples_dir / f"{cell}.npz", **arrays)
            error = [empirical_gaussian_w2(t, mean, variance) for t in targets]
            repeat = reference_repeat_w2(*targets)
            sigma = np.sqrt(variance)
            quadrature_distance = float(np.hypot(mean - cm, sigma - np.sqrt(cv)))
            row = {"cell": cell, "width": width, "depth": depth, "tau": tau, "rho": rho, "seed": seed,
                "gmc_mean": mean, "gmc_variance": variance, "gmc_sd": sigma,
                "refined_bound": bound, "basic_bound": basic, "w2_stream0": error[0], "w2_stream1": error[1],
                "w2_mean": float(np.mean(error)), "reference_repeat_w2": repeat,
                "bound_over_sd": bound / sigma, "error_over_sd": float(np.mean(error)) / sigma,
                "bound_over_empirical_error": bound / float(np.mean(error)),
                "quadrature_gaussian_w2": quadrature_distance, "quadrature_bound_difference": abs(bound - cb),
                "min_propagation_factor": min(r["propagation_factor"] for r in diagnostic),
                "max_propagation_factor": max(r["propagation_factor"] for r in diagnostic),
                "base_unconverged_pairs": sum((r["quadrature_diagnostics"] or {}).get("unconverged_pairs", 0) for r in diagnostic),
                "check_unconverged_pairs": sum((r["quadrature_diagnostics"] or {}).get("unconverged_pairs", 0) for r in checked),
                "sample_path": f"samples/{cell}.npz", "seed_sequence": json.dumps(stream_seed),
            }
            rows.append(row)
            layer_records.append({"cell": cell, "base": diagnostic, "check": checked})
            for n in protocol["nested_reference_resolutions"]:
                values = [empirical_gaussian_w2(t[:n], mean, variance) for t in targets]
                resolution_rows.append({"cell": cell, "width": width, "depth": depth, "tau": tau,
                    "rho": rho, "seed": seed, "samples": n, "w2_stream0": values[0], "w2_stream1": values[1],
                    "w2_mean": float(np.mean(values)), "reference_repeat_w2": reference_repeat_w2(targets[0][:n], targets[1][:n])})
            # Checkpoints preserve every completed result if interrupted.
            write_csv(OUT / "grid_results.csv", rows)
            write_csv(OUT / "resolution_results.csv", resolution_rows)
            if len(rows) % 18 == 0:
                print(f"grid {len(rows)}/{total}; elapsed {time.monotonic()-start:.1f}s", flush=True)
    dump_json(OUT / "layer_diagnostics.json", layer_records)
    small_noise(protocol)
    dump_json(OUT / "run_manifest.json", {"completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha(OUT / "protocol.json"), "rows": len(rows),
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in SOURCES},
        "result_sha256": {p.name: sha(p) for p in OUT.glob("*.csv")},
        "sample_sha256": {p.name: sha(p) for p in samples_dir.glob("*.npz")},
        "scope": "Numerical estimates and empirical-law distances; no population certificates or timing comparisons"})
    print("Controlled study complete", flush=True)


def small_noise(protocol):
    rows = []
    for case_i, case in enumerate(protocol["small_noise_cases"]):
     for epsilon in protocol["small_noise_epsilons"]:
      for seed in protocol["network_seeds"]:
        m = 0.0 if case == "boundary_relu" else 1.0
        initial = GaussianAffine(np.array([[0.0]]), np.array([m]), weight_variance=0,
                                 bias_variance=epsilon**2, activation="identity")
        final = GaussianAffine(np.array([[1.0]]), np.array([0.0]),
            weight_variance=0 if case == "boundary_relu" else epsilon**2,
            bias_variance=0 if case == "boundary_relu" else epsilon**2,
            activation="identity" if case == "positive_identity" else "relu")
        step = layer_closure_estimates(final, np.array([m]), np.array([[epsilon**2]]), **protocol["check_quadrature"])
        mean, variance = step.mean[0], step.covariance[0, 0]
        samples = []
        eps_i = protocol["small_noise_epsilons"].index(epsilon)
        for stream in range(2):
            rng = np.random.default_rng(np.random.SeedSequence([904120, case_i, eps_i, seed, stream]))
            z = m + epsilon * rng.standard_normal(protocol["small_noise_samples_per_stream"])
            a = z if case == "positive_identity" else np.maximum(z, 0)
            if case == "boundary_relu":
                value = a
            else:
                value = (1 + epsilon * rng.standard_normal(len(z))) * a + epsilon * rng.standard_normal(len(z))
            samples.append(value)
        errors = [empirical_gaussian_w2(value, mean, variance) for value in samples]
        repeat = reference_repeat_w2(*samples)
        cell = f"noise_{case}_e{eps_i}_s{seed}"
        np.savez_compressed(OUT / "samples" / f"{cell}.npz", target_0=samples[0], target_1=samples[1])
        rows.append({"case": case, "epsilon": epsilon, "seed": seed, "gmc_mean": mean, "gmc_variance": variance,
                     "refined_bound": step.estimates.refined_estimate, "residual_trace": step.estimates.residual_trace,
                     "w2_mean": float(np.mean(errors)), "reference_repeat_w2": repeat,
                     "bound_over_epsilon": step.estimates.refined_estimate / epsilon,
                     "bound_over_epsilon_squared": step.estimates.refined_estimate / epsilon**2,
                     "exact_population_w2": np.sqrt(scalar_relu_gaussian_w2_squared(0, epsilon**2)) if case == "boundary_relu" else "",
                     "sample_path": f"samples/{cell}.npz"})
    write_csv(OUT / "small_noise_results.csv", rows)


def summarize():
    # Imported only for asset generation; all numerical outcomes stay in CSV.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (OUT / "grid_results.csv").open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    fields = [k for k in raw[0] if k not in ("cell", "sample_path", "seed_sequence")]
    rows = [{**r, **{k: float(r[k]) for k in fields}} for r in raw]
    with (OUT / "small_noise_results.csv").open(newline="", encoding="utf-8") as f:
        noise = list(csv.DictReader(f))
    (PAPER / "figures").mkdir(exist_ok=True)
    (PAPER / "tables").mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), constrained_layout=True)
    colors = {0.02: "#177E89", 0.15: "#C17D11", 0.5: "#993B65"}
    markers = {0.0: "o", 0.5: "s", 1.0: "^"}
    for tau in colors:
      for rho in markers:
        group = [r for r in rows if r["tau"] == tau and r["rho"] == rho]
        axes[0].scatter([r["error_over_sd"] for r in group], [r["bound_over_sd"] for r in group],
                        s=17, color=colors[tau], marker=markers[rho], alpha=0.7)
    limits = [min(r["error_over_sd"] for r in rows)*0.7, max(r["bound_over_sd"] for r in rows)*1.3]
    axes[0].plot(limits, limits, color="0.55", lw=0.8, ls=":")
    axes[0].set(xscale="log", yscale="log", xlabel="Empirical-to-GMC full $W_2$ / GMC SD", ylabel="Evaluated allowance / GMC SD", title="(a) All 216 networks")
    depths = [1, 2, 4, 8]
    for tau, color in colors.items():
        vals = [np.median([r["bound_over_sd"] for r in rows if r["tau"] == tau and r["depth"] == depth]) for depth in depths]
        axes[1].plot(depths, vals, "o-", color=color, label=fr"$\tau={tau}$")
    axes[1].axhline(1, color="0.6", lw=0.8, ls=":")
    axes[1].set(yscale="log", xlabel="Number of closure steps", ylabel="Median allowance / GMC SD", title="(b) Depth and parameter uncertainty", xticks=depths)
    axes[1].legend(frameon=False, fontsize=8)
    for case, color, label in [("boundary_relu", "#993B65", "ReLU at zero"), ("positive_relu", "#177E89", "ReLU at positive mean"), ("positive_identity", "#C17D11", "Identity at positive mean")]:
        eps = sorted({float(r["epsilon"]) for r in noise if r["case"] == case})
        vals = [np.mean([float(r["refined_bound"]) for r in noise if r["case"] == case and float(r["epsilon"]) == e]) for e in eps]
        axes[2].plot(eps, vals, "o-", ms=3, color=color, label=label)
    axes[2].set(xscale="log", yscale="log", xlabel=r"Parameter/input scale $\epsilon$", ylabel="Evaluated local allowance", title="(c) Boundary versus positive margin")
    axes[2].legend(frameon=False, fontsize=7)
    fig.savefig(PAPER / "figures" / "controlled_full_w2.pdf")
    fig.savefig(PAPER / "figures" / "controlled_full_w2.png", dpi=180)
    plt.close(fig)
    summary = {"cells": len(rows),
        "bound_over_sd_min": min(r["bound_over_sd"] for r in rows),
        "bound_over_sd_max": max(r["bound_over_sd"] for r in rows),
        "bound_over_sd_lt_one": sum(r["bound_over_sd"] < 1 for r in rows),
        "empirical_error_exceeds_bound": sum(r["w2_mean"] > r["refined_bound"] for r in rows),
        "max_quadrature_gaussian_w2": max(r["quadrature_gaussian_w2"] for r in rows),
        "max_quadrature_bound_difference": max(r["quadrature_bound_difference"] for r in rows),
        "base_unconverged_pairs": int(sum(r["base_unconverged_pairs"] for r in rows)),
        "check_unconverged_pairs": int(sum(r["check_unconverged_pairs"] for r in rows)),
    }
    table = [r"\begin{table}[tbp]", r"\centering\small", r"\caption{Fresh scalar-output controlled study. Each row summarizes 24 networks (two widths, four depths, three seeds). Distances are empirical-to-continuous-Gaussian full $W_2$. The first three numeric columns are medians after dividing each network's quantity by its GMC output standard deviation. The last column gives the range of normalized allowances; no large values are removed.}", r"\label{tab:controlled-grid}", r"\begin{tabular}{rrrrrr}", r"\toprule", r"$\tau$ & $\rho$ & $W_2$/SD & Repeat/SD & $B$/SD & Range of $B$/SD \\", r"\midrule"]
    groups = []
    for tau in [0.02, 0.15, 0.5]:
     for rho in [0.0, 0.5, 1.0]:
        g = [r for r in rows if r["tau"] == tau and r["rho"] == rho]
        item = {"tau": tau, "rho": rho, "median_error_over_sd": float(np.median([r["error_over_sd"] for r in g])),
                "median_repeat_over_sd": float(np.median([r["reference_repeat_w2"]/r["gmc_sd"] for r in g])),
                "median_bound_over_sd": float(np.median([r["bound_over_sd"] for r in g])),
                "min_bound_over_sd": min(r["bound_over_sd"] for r in g), "max_bound_over_sd": max(r["bound_over_sd"] for r in g)}
        groups.append(item)
        table.append(f"{tau:.2f} & {rho:.1f} & {item['median_error_over_sd']:.3g} & {item['median_repeat_over_sd']:.3g} & {item['median_bound_over_sd']:.3g} & [{item['min_bound_over_sd']:.3g}, {item['max_bound_over_sd']:.3g}] " + r"\\")
    table += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tables" / "controlled_grid.tex").write_text("\n".join(table)+"\n", encoding="utf-8")
    summary["groups"] = groups
    summary["small_noise_exponents"] = {}
    for case in ["boundary_relu", "positive_relu", "positive_identity"]:
        selected = [r for r in noise if r["case"] == case and float(r["epsilon"]) <= 0.125]
        slope = np.polyfit(np.log([float(r["epsilon"]) for r in selected]), np.log([float(r["refined_bound"]) for r in selected]), 1)[0]
        summary["small_noise_exponents"][case] = float(slope)
    dump_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    if args.self_check:
        self_checks()
    if args.run:
        run()
    if args.summarize:
        summarize()
