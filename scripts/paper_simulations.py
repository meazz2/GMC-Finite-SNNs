"""Frozen controlled simulations: original signatures versus Gaussian closure.

Preparation: ``python scripts/paper_simulations.py --phase protocol``.
Computation: ``... --phase simulate`` then ``... --phase quadrature``.
Presentation: ``... --phase render``; integrity: ``... --phase verify``.

Only existing numerical modules are used.  Model arrays and independent source,
repeat, and candidate scalar draws are saved for every configuration.  Recorded
construction times are descriptive and are NOT comparative performance claims:
the machine may have been running training or other work concurrently.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from rank_adaptive_snn.core import GaussianAffine, GaussianMixture, approximate_network, _sqrt_psd
from rank_adaptive_snn.gaussian_moments import approximate_gaussian_moments, relu_gaussian_moments


SEEDS = (11, 23, 37, 53, 71)
BASE = dict(width=16, hidden_layers=2, weight_sigma=0.05, initial_mean=0.0, initial_rho=0.5)
FACTORS = dict(width=(4, 16, 64, 128), hidden_layers=(1, 2, 4),
               weight_sigma=(0.0, 0.05, 0.2), initial_mean=(-2.0, 0.0, 2.0),
               initial_rho=(0.0, 0.5, 0.9))
STRESS = ("rectified_atom", "random_weight_product", "exact_gaussian", "rank_one_relu", "opposed_gates")
SOURCE_FILES = ("rank_adaptive_snn/core.py", "rank_adaptive_snn/gaussian_moments.py",
                "scripts/paper_simulations.py")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")


def csv_write(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def configuration_id(configuration):
    payload = {key: configuration[key] for key in ("family", "seed", *BASE)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"{configuration['family']}_s{configuration['seed']}_{hashlib.sha256(encoded).hexdigest()[:12]}"


def configurations():
    """155 preregistered configurations, including explicit interaction studies."""
    entries = {}
    def add(seed, parameters, study):
        record = dict(family="controlled", seed=seed, **parameters)
        key = configuration_id(record)
        if key not in entries:
            entries[key] = dict(id=key, **record, studies=[])
        if study not in entries[key]["studies"]:
            entries[key]["studies"].append(study)
    for seed in SEEDS:
        for factor, values in FACTORS.items():
            for value in values:
                add(seed, dict(BASE, **{factor: value}), "ofat_" + factor)
        for left, right in (("width", "initial_rho"), ("hidden_layers", "weight_sigma"),
                            ("initial_mean", "weight_sigma")):
            for a, b in product(FACTORS[left], FACTORS[right]):
                add(seed, dict(BASE, **{left: a, right: b}), f"interaction_{left}_{right}")
        for family in STRESS:
            width = 16 if family == "rank_one_relu" else 2 if family == "opposed_gates" else 1
            parameters = dict(BASE, width=width, hidden_layers=1)
            record = dict(family=family, seed=seed, **parameters)
            key = configuration_id(record)
            entries[key] = dict(id=key, **record, studies=["stress_" + family])
    return list(entries.values())


def frozen_protocol(samples=30000, batch_size=2048, signature_budget=10, max_components=5):
    return dict(version=1, seeds=list(SEEDS), base=BASE, factors=FACTORS,
        configurations=configurations(), samples=samples, mc_batch_size=batch_size,
        original_signature_budget=signature_budget, original_max_components=max_components,
        secondary_original_budget=32,
        secondary_original_scope="All 25 stress configurations plus the five controlled base configurations (30 additional rows).",
        gaussian_options=dict(quadrature_order=16, max_quadrature_order=128,
                              quadrature_atol=1e-10, quadrature_rtol=1e-8),
        code={name: digest(ROOT / name) for name in SOURCE_FILES},
        network_construction=("Controlled first hidden law is N(initial_mean*1, equicorrelation(initial_rho)). "
            "Later hidden affine mean weights are N(0,2/width), output mean weights N(0,1/width), "
            "with independent parameter variances weight_sigma^2/fan_in and bias variance weight_sigma^2. "
            "Later bias means are zero. initial_mean/rho control ONLY the first hidden Gaussian. "
            "hidden_layers counts this first Gaussian plus subsequent hidden affine maps. "
            "The scalar output applies ReLU before its random affine map."),
        stress_construction=("Five network seeds set modest output scale variation. rectified_atom is scaled ReLU(N(0,1)); "
            "random_weight_product is scaled product of two independent standard normals; exact_gaussian uses identity "
            "and fixed output weights; rank_one_relu averages 16 perfectly correlated ReLUs; opposed_gates sums "
            "ReLU(Z) and ReLU(-Z), giving a scaled folded normal."),
        sampling=("Independent exact pointwise marginals: sample first Gaussian, then conditional Gaussian output noise "
            "for independent parameter laws. Source and repeat use disjoint SeedSequence tags. Candidate mixture draws "
            "are independent of both. All four scalar streams are saved, with model and diagnostic arrays."),
        w2_scope=("In one dimension, sorted equal-length empirical samples give exact W2 between those empirical laws. "
            "This estimates distributional error and has Monte Carlo noise. The independent source-repeat W2 is a "
            "resolution diagnostic, not a proven error bound; empirical bound ratios do not validate theoretical upper bounds."),
        bound_scope=("Original analytic bounds and Gaussian ideal-moment closure estimates are separate fields. "
            "Gaussian error_bound is None: quadrature differences and floating point PSD repairs do not certify "
            "the numerical output's Wasserstein error."),
        timing_scope=("Construction seconds are incidental diagnostics only. Runs may overlap training or other work; "
            "these simulation times must not be used for relative performance claims."),
        python=platform.python_version(), numpy=np.__version__, platform=platform.platform(), thread_limit=1)


def ensure_protocol(output, requested):
    path = output / "protocol.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != json_safe(requested):
            raise ValueError("Existing simulation protocol/code differs. Use a new output directory; do not mix frozen runs.")
    else:
        dump(path, requested)
    return path


def gaussian_first(mean, covariance):
    """A deterministic scalar input mapped to the requested exact Gaussian law."""
    mean, covariance = np.asarray(mean, float), np.asarray(covariance, float)
    width = len(mean)
    law = np.zeros((2 * width, 2 * width))
    law[width:, width:] = covariance
    return GaussianAffine(np.zeros((width, 1)), mean, parameter_covariance=law)


def make_network(configuration):
    c = configuration
    rng = np.random.default_rng(c["seed"])
    family = c["family"]
    scale = float(np.exp(rng.normal(0, 0.15))) if family != "controlled" else 1.0
    if family == "rectified_atom":
        return [gaussian_first([0], [[1]]), GaussianAffine([[scale]], [0], activation="relu")]
    if family == "random_weight_product":
        return [gaussian_first([0], [[1]]), GaussianAffine([[0]], [0], weight_variance=scale ** 2)]
    if family == "exact_gaussian":
        return [gaussian_first([2], [[0.25 ** 2]]),
                GaussianAffine([[scale]], [0.2], bias_variance=0.05 ** 2)]
    if family == "rank_one_relu":
        return [gaussian_first(np.zeros(16), np.ones((16, 16))),
                GaussianAffine(np.full((1, 16), scale / 16), [0], activation="relu")]
    if family == "opposed_gates":
        return [gaussian_first([0, 0], [[1, -1], [-1, 1]]),
                GaussianAffine([[scale, scale]], [0], activation="relu")]
    if family != "controlled":
        raise ValueError("Unknown simulation family")
    width, sigma = c["width"], c["weight_sigma"]
    covariance = ((1 - c["initial_rho"]) * np.eye(width)
                  + c["initial_rho"] * np.ones((width, width)))
    layers = [gaussian_first(np.full(width, c["initial_mean"]), covariance)]
    for _ in range(c["hidden_layers"] - 1):
        layers.append(GaussianAffine(rng.normal(size=(width, width)) * np.sqrt(2 / width),
            np.zeros(width), weight_variance=sigma ** 2 / width,
            bias_variance=sigma ** 2, activation="relu"))
    layers.append(GaussianAffine(rng.normal(size=(1, width)) / np.sqrt(width), [0],
        weight_variance=sigma ** 2 / width, bias_variance=sigma ** 2, activation="relu"))
    return layers


def stream_rng(identifier, tag):
    hashed = hashlib.sha256(identifier.encode()).digest()
    words = np.frombuffer(hashed[:16], dtype="<u4").tolist()
    return np.random.default_rng(np.random.SeedSequence(words + [int(tag)]))


def sample_scalar_marginal(layers, samples, rng, batch_size=2048):
    """Exact individual output marginals, without materializing weight samples."""
    if samples < 1 or batch_size < 1 or layers[-1].out_features != 1:
        raise ValueError("Require positive samples/batch size and scalar output")
    if any(layer.parameter_covariance is not None for layer in layers[1:]):
        raise ValueError("Only the first layer may have a full parameter covariance")
    mean, covariance = layers[0].conditional(np.zeros((1, layers[0].in_features)))
    root = _sqrt_psd(covariance)
    result = np.empty(samples)
    for start in range(0, samples, batch_size):
        stop = min(samples, start + batch_size)
        values = mean + rng.normal(size=(stop - start, len(mean))) @ root.T
        for layer in layers[1:]:
            activated = layer.activate(values)
            conditional_mean = activated @ layer.weight_mean.T + layer.bias_mean
            conditional_variance = activated ** 2 @ layer.weight_variance.T + layer.bias_variance
            values = conditional_mean + np.sqrt(np.maximum(0.0, conditional_variance)) * rng.normal(size=conditional_mean.shape)
        result[start:stop] = values[:, 0]
    return result


def empirical_w2(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or b.shape != a.shape or not len(a):
        raise ValueError("Empirical W2 requires equal-size nonempty scalar samples")
    return float(np.sqrt(np.mean((np.sort(a) - np.sort(b)) ** 2)))


def mixture_probability(mixture, threshold, strict=False):
    """Exact scalar mixture P(X<threshold) or P(X<=threshold), including atoms."""
    if mixture.dimension != 1:
        raise ValueError("Only scalar mixtures are supported")
    means, variance = mixture.means[:, 0], mixture.covariances[:, 0, 0]
    sigma = np.sqrt(np.maximum(0.0, variance))
    z = np.divide(threshold - means, sigma, out=np.zeros_like(means), where=sigma > 0)
    constant = (means < threshold) if strict else (means <= threshold)
    probabilities = np.where(sigma > 0, ndtr(z), constant.astype(float))
    return float(mixture.weights @ probabilities)


def excess_kurtosis(samples):
    centered = samples - np.mean(samples)
    variance = float(np.mean(centered ** 2))
    return float(np.mean(centered ** 4) / variance ** 2 - 3) if variance > 0 else None


def metrics(configuration, method, mixture, candidate, reference, repeat, result,
            construction_seconds, budget):
    mean, covariance = mixture.moments()
    reference_mean, reference_variance = float(reference.mean()), float(reference.var(ddof=1))
    q01, q05, q50, q95, q99 = np.quantile(reference, [0.01, 0.05, 0.5, 0.95, 0.99])
    distance, floor = empirical_w2(reference, candidate), empirical_w2(reference, repeat)
    negative = mixture_probability(mixture, 0, strict=True)
    zero_atom = mixture_probability(mixture, 0) - negative
    is_original = method.startswith("original")
    original_bound = result.error_bound if is_original else None
    ideal_estimate = result.bound_estimate if method == "gaussian" else None
    row = dict(configuration_id=configuration["id"], family=configuration["family"],
        seed=configuration["seed"], **{name: configuration[name] for name in BASE},
        studies="|".join(configuration["studies"]), method=method,
        signature_budget=budget if is_original else None,
        output_components=mixture.n_components, samples=len(reference),
        empirical_w2=distance, mc_repeat_w2=floor,
        empirical_w2_to_mc_repeat_ratio=distance / floor if floor > 0 else None,
        reference_mean=reference_mean, reference_variance=reference_variance,
        approximation_mean=float(mean[0]), approximation_variance=float(covariance[0, 0]),
        absolute_mean_error=abs(float(mean[0]) - reference_mean),
        absolute_variance_error=abs(float(covariance[0, 0]) - reference_variance),
        reference_negative_probability=float(np.mean(reference < 0)),
        approximation_negative_probability=negative,
        reference_zero_atom_probability=float(np.mean(reference == 0)),
        approximation_zero_atom_probability=zero_atom,
        reference_lower_tail_probability=float(np.mean(reference < q01)),
        approximation_lower_tail_probability=mixture_probability(mixture, q01, strict=True),
        reference_upper_tail_probability=float(np.mean(reference > q99)),
        approximation_upper_tail_probability=1 - mixture_probability(mixture, q99),
        reference_q01=float(q01), reference_q05=float(q05), reference_q50=float(q50),
        reference_q95=float(q95), reference_q99=float(q99),
        reference_excess_kurtosis=excess_kurtosis(reference),
        approximation_sample_excess_kurtosis=excess_kurtosis(candidate),
        original_analytic_bound=original_bound,
        gaussian_ideal_moment_bound_estimate=ideal_estimate,
        original_bound_over_empirical_w2=(original_bound / distance if original_bound is not None and distance > 0 else None),
        gaussian_ideal_estimate_over_empirical_w2=(ideal_estimate / distance if ideal_estimate is not None and distance > 0 else None),
        incidental_construction_seconds=construction_seconds)
    for name, value in zip(("q01", "q05", "q50", "q95", "q99"), np.quantile(candidate, [0.01, 0.05, 0.5, 0.95, 0.99])):
        row["approximation_sample_" + name] = float(value)
    if method == "gaussian":
        numerics = [d.activation_moments for d in result.diagnostics if d.activation_moments is not None]
        row["quadrature_unconverged_pairs"] = sum(d.unconverged_pairs for d in numerics)
        row["quadrature_max_successive_difference"] = max((d.estimated_max_absolute_integration_difference for d in numerics), default=0.0)
        row["maximum_activation_psd_adjustment"] = max((d.output_psd_adjustment_frobenius for d in numerics), default=0.0)
    return row


def save_model(path, layers):
    arrays = {}
    activations = []
    for index, layer in enumerate(layers):
        prefix = f"layer_{index}_"
        arrays[prefix + "weight_mean"] = layer.weight_mean
        arrays[prefix + "bias_mean"] = layer.bias_mean
        if layer.parameter_covariance is not None:
            arrays[prefix + "parameter_covariance"] = layer.parameter_covariance
        else:
            arrays[prefix + "weight_variance"] = layer.weight_variance
            arrays[prefix + "bias_variance"] = layer.bias_variance
        activations.append(layer.activation)
    arrays["activations"] = np.asarray(activations)
    np.savez_compressed(path, **arrays)


def run_one(output, protocol, configuration, resume=True):
    case = output / "cases" / configuration["id"]
    manifest_path = case / "manifest.json"
    if resume and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["protocol_sha256"] != digest(output / "protocol.json"):
            raise ValueError(f"Protocol mismatch in {case}")
        for name, expected in manifest["artifacts"].items():
            if digest(case / name) != expected:
                raise ValueError(f"Artifact integrity mismatch in {case / name}")
        print(f"Reusing {configuration['id']}", flush=True)
        return
    case.mkdir(parents=True, exist_ok=True)
    layers = make_network(configuration)
    save_model(case / "model.npz", layers)
    samples, batch = protocol["samples"], protocol["mc_batch_size"]
    reference = sample_scalar_marginal(layers, samples, stream_rng(configuration["id"], 1101), batch)
    repeat = sample_scalar_marginal(layers, samples, stream_rng(configuration["id"], 2202), batch)
    streams = dict(reference=reference, repeat=repeat)
    diagnostics, rows, mixtures = {}, [], {}
    methods = ["original", "gaussian"]
    if configuration["family"] != "controlled" or all(configuration[name] == value for name, value in BASE.items()):
        methods.append("original_b32")
    for method in methods:
        budget = protocol["secondary_original_budget"] if method == "original_b32" else protocol["original_signature_budget"]
        start = perf_counter()
        if method.startswith("original"):
            result = approximate_network(layers, [0.0], signature_budget=budget,
                max_components=protocol["original_max_components"], compute_initial_lipschitz=False)
        else:
            result = approximate_gaussian_moments(layers, [0.0], **protocol["gaussian_options"])
        elapsed = perf_counter() - start
        candidate = result.mixture.sample(samples, rng=stream_rng(configuration["id"],
            {"original": 3303, "gaussian": 4404, "original_b32": 5505}[method]))[:, 0]
        streams[method] = candidate
        diagnostics[method] = [asdict(d) for d in result.diagnostics]
        mixtures[method + "_weights"] = result.mixture.weights
        mixtures[method + "_means"] = result.mixture.means
        mixtures[method + "_covariances"] = result.mixture.covariances
        rows.append(metrics(configuration, method, result.mixture, candidate, reference, repeat,
                            result, elapsed, budget))
    np.savez_compressed(case / "samples.npz", **streams)
    np.savez_compressed(case / "approximations.npz", **mixtures)
    dump(case / "diagnostics.json", diagnostics)
    dump(case / "metrics.json", rows)
    dump(manifest_path, dict(configuration=configuration, protocol_sha256=digest(output / "protocol.json"),
        artifacts={name: digest(case / name) for name in ("model.npz", "samples.npz", "approximations.npz", "diagnostics.json", "metrics.json")}))
    print(f"Completed {configuration['id']}: original W2={rows[0]['empirical_w2']:.5g}, Gaussian W2={rows[1]['empirical_w2']:.5g}, MC repeat={rows[0]['mc_repeat_w2']:.4g}", flush=True)


def collect(output):
    rows = []
    for path in sorted((output / "cases").glob("*/metrics.json")):
        rows.extend(json.loads(path.read_text()))
    dump(output / "metrics.json", rows)
    csv_write(output / "metrics.csv", rows)
    paired = []
    for identifier in sorted(set(row["configuration_id"] for row in rows)):
        pair = {row["method"]: row for row in rows if row["configuration_id"] == identifier}
        if not {"original", "gaussian"}.issubset(pair):
            continue
        original, gaussian = pair["original"], pair["gaussian"]
        ratio = gaussian["empirical_w2"] / original["empirical_w2"] if original["empirical_w2"] else None
        paired.append(dict(configuration_id=identifier, family=original["family"],
            seed=original["seed"], studies=original["studies"], **{name: original[name] for name in BASE},
            original_w2=original["empirical_w2"], gaussian_w2=gaussian["empirical_w2"],
            gaussian_to_original_w2_ratio=ratio, gaussian_minus_original_w2=gaussian["empirical_w2"] - original["empirical_w2"],
            mc_repeat_w2=original["mc_repeat_w2"]))
    dump(output / "paired.json", paired)
    csv_write(output / "paired.csv", paired)
    summary = dict(completed_configurations=len(paired), method_rows=len(rows),
        gaussian_lower_empirical_w2_count=sum(row["gaussian_w2"] < row["original_w2"] for row in paired),
        warning="Paired win counts are descriptive across this fixed design, not population-level statistical evidence.")
    dump(output / "summary.json", summary)
    return rows, paired


def centered_relu_covariance(covariance):
    sigma = np.sqrt(np.diag(covariance))
    scale = np.outer(sigma, sigma)
    rho = np.clip(np.divide(covariance, scale, out=np.zeros_like(covariance), where=scale > 0), -1, 1)
    return scale * (rho / 4 + (rho * np.arcsin(rho) + np.sqrt(np.maximum(0, 1 - rho ** 2)) - 1) / (2 * np.pi))


def bivariate_conditional_reference(mean, covariance):
    """Independent scalar conditional integration for moderate bivariate inputs."""
    mean, covariance = np.asarray(mean, float), np.asarray(covariance, float)
    sigma = np.sqrt(np.diag(covariance))
    a, b = mean / sigma
    rho = float(np.clip(covariance[0, 1] / np.prod(sigma), -1, 1))
    conditional_sigma = np.sqrt(max(0.0, 1 - rho ** 2))
    phi = lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
    def integrand(t):
        conditional_mean = b + rho * t
        if conditional_sigma:
            z = conditional_mean / conditional_sigma
            expected = conditional_sigma * phi(z) + conditional_mean * ndtr(z)
        else:
            expected = max(0.0, conditional_mean)
        return max(0.0, a + t) * expected * phi(t)
    lower, transition = -a, -b / rho if rho else -a
    bounds = [lower] + ([transition] if transition > lower else []) + [np.inf]
    integrals = [quad(integrand, left, right, epsabs=2e-12, epsrel=2e-12, limit=300)
                 for left, right in zip(bounds[:-1], bounds[1:])]
    raw = sum(value for value, _ in integrals)
    covariance_value = np.prod(sigma) * (raw - (phi(a) + a * ndtr(a)) * (phi(b) + b * ndtr(b)))
    error_estimate = np.prod(sigma) * sum(error for _, error in integrals)
    return float(covariance_value), float(error_estimate)


def quadrature_cases():
    cases = []
    for means in ([0.0, 0.0], [-0.7, 0.2], [-2.0, 2.0]):
        for rho in (-1.0, -0.99, 0.5, 0.9999, 1.0):
            cases.append((f"bivariate_mu{means[0]:g}_{means[1]:g}_rho{rho:g}", np.asarray(means),
                          np.array([[1.0, rho], [rho, 1.0]])))
    for width, rho, centered in product((16, 128), (0.5, 0.99), (False, True)):
        mean = np.zeros(width) if centered else np.linspace(-2, 2, width)
        sigma = np.linspace(0.5, 1.5, width)
        covariance = (1 - rho) * np.diag(sigma ** 2) + rho * np.outer(sigma, sigma)
        cases.append((f"width{width}_rho{rho:g}_centered{int(centered)}", mean, covariance))
    return cases


def run_quadrature(output):
    destination = output / "quadrature"
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for identifier, mean, covariance in quadrature_cases():
        reference = relu_gaussian_moments(mean, covariance, quadrature_order=256,
            max_quadrature_order=512, quadrature_atol=1e-13, quadrature_rtol=1e-12)
        arrays = dict(input_mean=mean, input_covariance=covariance,
                      reference_mean=reference.mean, reference_covariance=reference.covariance)
        exact = centered_relu_covariance(covariance) if np.all(mean == 0) else None
        independent_value, independent_error = (bivariate_conditional_reference(mean, covariance)
                                               if len(mean) == 2 else (None, None))
        for order in (8, 16, 32, 64):
            start = perf_counter()
            result = relu_gaussian_moments(mean, covariance, quadrature_order=order,
                max_quadrature_order=128, quadrature_atol=1e-10, quadrature_rtol=1e-8)
            elapsed = perf_counter() - start
            arrays[f"covariance_start_{order}"] = result.covariance
            rows.append(dict(case=identifier, dimension=len(mean), initial_quadrature_order=order,
                **asdict(result.diagnostics),
                max_absolute_covariance_difference_to_512_reference=float(np.max(np.abs(result.covariance - reference.covariance))),
                frobenius_covariance_difference_to_512_reference=float(np.linalg.norm(result.covariance - reference.covariance)),
                max_absolute_error_to_centered_closed_form=(float(np.max(np.abs(result.covariance - exact))) if exact is not None else None),
                absolute_offdiagonal_error_to_conditional_integral=(abs(float(result.covariance[0, 1]) - independent_value) if independent_value is not None else None),
                conditional_integral_error_estimate=independent_error,
                high_order_reference_unconverged_pairs=reference.diagnostics.unconverged_pairs,
                incidental_seconds=elapsed))
        np.savez_compressed(destination / (identifier + ".npz"), **arrays)
    dump(destination / "metrics.json", rows)
    csv_write(destination / "metrics.csv", rows)
    dump(destination / "scope.json", dict(cases=len(quadrature_cases()), rows=len(rows),
        code={name: digest(ROOT / name) for name in SOURCE_FILES},
        qualification="512-node comparisons and adaptive conditional integration are numerical convergence checks, not interval-certified errors. Centered ReLU covariances additionally have an independent closed form."))
    print(f"Completed quadrature study: {len(rows)} rows", flush=True)


def render(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, paired = collect(output)
    if not paired:
        return
    destination = output / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for family in ("controlled", *STRESS):
        selected = [row for row in paired if row["family"] == family]
        if selected:
            axes[0].scatter([row["original_w2"] for row in selected], [row["gaussian_w2"] for row in selected],
                            label=family.replace("_", " "), s=23, alpha=0.7)
    all_errors = [row[key] for row in paired for key in ("original_w2", "gaussian_w2")]
    low, high = max(min(all_errors) * 0.7, 1e-8), max(all_errors) * 1.3
    axes[0].plot([low, high], [low, high], color="0.4", linewidth=1)
    axes[0].set(xscale="log", yscale="log", xlabel="Original empirical W2", ylabel="Gaussian empirical W2", xlim=(low, high), ylim=(low, high))
    axes[0].legend(fontsize=7, loc="best")
    for method, color in (("original", "#4b5563"), ("gaussian", "#087f8c")):
        stress_rows = [row for row in rows if row["family"] in ("rectified_atom", "rank_one_relu", "opposed_gates") and row["method"] == method]
        positions = {name: i for i, name in enumerate(("rectified_atom", "rank_one_relu", "opposed_gates"))}
        axes[1].scatter([positions[row["family"]] + (-0.08 if method == "original" else 0.08) for row in stress_rows],
                        [row["approximation_negative_probability"] for row in stress_rows], color=color, label=method, s=32, alpha=0.75)
    axes[1].set(xticks=range(3), xticklabels=["Rectified atom", "Rank-one ReLU", "Opposed gates"],
                ylabel="Predicted probability below true support", ylim=(-0.015, 0.35))
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(destination / "comparison.pdf")
    fig.savefig(destination / "comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(FACTORS), figsize=(15, 3.1))
    for axis, (factor, values) in zip(axes, FACTORS.items()):
        study = "ofat_" + factor
        for method, color in (("original", "#4b5563"), ("gaussian", "#087f8c")):
            means, deviations = [], []
            for value in values:
                local = [row["empirical_w2"] for row in rows if row["method"] == method and study in row["studies"].split("|") and row[factor] == value]
                means.append(np.mean(local))
                deviations.append(np.std(local, ddof=1) if len(local) > 1 else 0)
            axis.errorbar(range(len(values)), means, yerr=deviations, marker="o", capsize=3, color=color, label=method)
        axis.set(xticks=range(len(values)), xticklabels=[str(value) for value in values], xlabel=factor.replace("_", " "), ylabel="Empirical W2 (mean ± seed SD)")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination / "factor_studies.pdf")
    fig.savefig(destination / "factor_studies.png", dpi=180)
    plt.close(fig)
    schema = """# Controlled simulation outputs

`protocol.json` freezes all 155 network specifications, five network seeds,
sample counts, approximation settings, and numerical/script hashes. The primary
comparison has two methods only: original signatures (budget 10, cap 5) and
correlation-preserving Gaussian moment closure.
The 25 stress configurations and five controlled base configurations also run
the same original method at budget 32, giving 30 additional budget-check rows.

Each `cases/<id>/` directory contains model arrays, four independent scalar
sample streams (reference, repeat, original, Gaussian), approximation mixture
arrays, complete layer diagnostics, two metric rows, and a hash manifest.
`metrics.csv` is the combined method table; `paired.csv` provides the paired
configuration comparison. One-factor studies and predeclared interactions share
the same base configurations rather than duplicating their results.

Empirical W2 compares sorted scalar samples. Reference-repeat W2 measures Monte
Carlo resolution; neither it nor a bound-to-observed-error ratio certifies the
population error. Mean and variance of each approximation are computed from its
mixture analytically. Tail, atom, and support probabilities also use analytic
scalar mixture CDFs, including zero-variance atoms. Tail thresholds come from
the reference samples, with actual reference probabilities recorded when atoms
make them differ from nominal quantile percentages.

`original_analytic_bound` and `gaussian_ideal_moment_bound_estimate` must remain
separate. The Gaussian method reports no certificate for numerical integration.
Construction times here are incidental diagnostics, not performance evidence.

`quadrature/` compares start orders 8/16/32/64 with a 256-to-512-node reference,
an independent conditional scalar integral for bivariate cases, and the exact
centered ReLU kernel where available. Differences are convergence diagnostics,
not certified integration errors. Figure error bars are standard deviations
across five fixed network seeds, not confidence intervals over a population.
"""
    (output / "README.md").write_text(schema, encoding="utf-8")


def verify(output):
    protocol = json.loads((output / "protocol.json").read_text())
    for name, expected in protocol["code"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    checked = checked_rows = 0
    for configuration in protocol["configurations"]:
        case = output / "cases" / configuration["id"]
        manifest = json.loads((case / "manifest.json").read_text())
        if manifest["protocol_sha256"] != digest(output / "protocol.json"):
            raise ValueError("Case protocol hash mismatch")
        for name, expected in manifest["artifacts"].items():
            if digest(case / name) != expected:
                raise ValueError(f"Changed artifact: {case / name}")
        rows = json.loads((case / "metrics.json").read_text())
        checked_rows += len(rows)
        with np.load(case / "samples.npz") as streams:
            for row in rows:
                measured = empirical_w2(streams["reference"], streams[row["method"]])
                if not np.isclose(measured, row["empirical_w2"], rtol=1e-13, atol=1e-14):
                    raise ValueError(f"Saved empirical W2 mismatch: {case}")
                if len(streams[row["method"]]) != protocol["samples"]:
                    raise ValueError("Sample count mismatch")
        checked += 1
    dump(output / "verification.json", dict(configurations=checked, method_rows=checked_rows,
        all_artifact_hashes_verified=True, all_empirical_w2_values_recomputed=True,
        protocol_sha256=digest(output / "protocol.json")))
    print(f"Verified {checked} configurations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("protocol", "simulate", "quadrature", "render", "verify", "all"), default="protocol")
    parser.add_argument("--output", type=Path, default=ROOT / "results_paper/simulations")
    parser.add_argument("--samples", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--signature-budget", type=int, default=10)
    parser.add_argument("--max-components", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first requested configurations; protocol remains complete and render/verify show completeness")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.samples < 2 or args.batch_size < 1 or args.max_components < 1 or not 1 <= args.signature_budget <= 4096:
        parser.error("Invalid sample count, batch size, or approximation budget")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    protocol = frozen_protocol(args.samples, args.batch_size, args.signature_budget, args.max_components)
    ensure_protocol(args.output, protocol)
    with threadpool_limits(limits=1):
        if args.phase in ("simulate", "all"):
            selected = protocol["configurations"][:args.limit] if args.limit else protocol["configurations"]
            for configuration in selected:
                run_one(args.output, protocol, configuration, resume=not args.no_resume)
            collect(args.output)
        if args.phase in ("quadrature", "all"):
            run_quadrature(args.output)
        if args.phase in ("render", "all"):
            render(args.output)
        if args.phase in ("verify", "all"):
            verify(args.output)
    print(f"{args.phase}: {args.output}")


if __name__ == "__main__":
    main()
