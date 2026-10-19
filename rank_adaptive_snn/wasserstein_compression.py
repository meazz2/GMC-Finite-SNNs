"""Diagonal Gaussian barycentric compression with explicit coupling bounds.

Only compression changes the original approximation. The standard signature
and affine maps are reused. The stronger bound uses the very same predictions.
All bounds are exact-arithmetic coupling formulas, not verified floating-point
enclosures. Lloyd clustering is local optimization, not a global optimum.
"""
from dataclasses import dataclass
from math import fsum

import numpy as np
from scipy.special import ndtr

from .core import (GaussianMixture, LayerDiagnostics, _eigendecomposition,
                   _validate_network, _validate_signature_options,
                   signature_mixture, standard_normal_quantizer)


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _diagonal_features(mixture):
    if not isinstance(mixture, GaussianMixture):
        raise TypeError("mixture must be a GaussianMixture")
    variances = np.diagonal(mixture.covariances, axis1=1, axis2=2)
    diagonal = np.zeros_like(mixture.covariances)
    axes = np.arange(mixture.dimension)
    diagonal[:, axes, axes] = variances
    if not np.array_equal(diagonal, mixture.covariances):
        raise ValueError("Diagonal Wasserstein compression requires exactly diagonal component covariances; no decorrelation is performed")
    return np.concatenate((mixture.means, np.sqrt(variances)), axis=1)


def original_mean_partition(mixture, max_components):
    """Reproduce the frozen original's clustering labels, without merging laws."""
    _positive_integer(max_components, "max_components")
    if mixture.n_components <= max_components:
        return np.arange(mixture.n_components)
    features = mixture.means
    selected = [0]
    distances = np.sum((features - features[0]) ** 2, axis=1)
    while len(selected) < max_components:
        scores = distances.copy()
        scores[selected] = -1
        choice = int(np.argmax(scores))
        selected.append(choice)
        distances = np.minimum(distances, np.sum((features - features[choice]) ** 2, axis=1))
    centers = features[selected].copy()
    old_labels = None
    for _ in range(50):
        labels = np.argmin(np.sum((features[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        if old_labels is not None and np.array_equal(labels, old_labels):
            break
        old_labels = labels.copy()
        for cluster in range(max_components):
            mask = labels == cluster
            if mask.any():
                centers[cluster] = features[mask].mean(axis=0)
    return labels


def _partition_centers(features, weights, labels, count, previous=None):
    centers = np.zeros((count, features.shape[1])) if previous is None else previous.copy()
    masses = np.bincount(labels, weights=weights, minlength=count)
    for cluster in np.flatnonzero(masses > 0):
        mask = labels == cluster
        centers[cluster] = (weights[mask] / masses[cluster]) @ features[mask]
    cost = float(np.sum(weights * np.sum((features - centers[labels]) ** 2, axis=1)))
    return centers, masses, cost


@dataclass
class CompressionResult:
    mixture: GaussianMixture
    coupling_error: float
    labels: np.ndarray
    iterations: int
    converged: bool
    initial_squared_cost: float
    final_squared_cost: float
    objective_history: list
    initialization: str

    @property
    def error_bound(self):
        return self.coupling_error


def compress_diagonal_wasserstein(mixture, max_components=5, max_iterations=50,
                                  initial_labels=None):
    """Weighted Lloyd reduction in [mean, standard-deviation] coordinates.

    The default starts from exactly the original means-only partition. Its
    barycentric representatives minimize that partition's Gaussian-W2 coupling
    cost, and accepted Lloyd updates never increase it. Thus the compression
    cost for THIS incoming mixture is no larger than original moment matching.
    This does not imply a smaller entire-network error or bound after later laws
    and signatures change. Supplying initial_labels removes the comparison to
    the original partition but retains a valid coupling and monotone updates.
    Every original component is assigned, including very small positive mass.
    """
    _positive_integer(max_components, "max_components")
    _positive_integer(max_iterations, "max_iterations")
    if max_iterations > 50:
        raise ValueError("max_iterations must not exceed 50")
    if not isinstance(mixture, GaussianMixture):
        raise TypeError("mixture must be a GaussianMixture")
    count = min(max_components, mixture.n_components)
    initialization = "original_means" if initial_labels is None else "provided_partition"
    if mixture.n_components <= max_components and initial_labels is None:
        # No reduction is needed: any Gaussian covariance is returned exactly.
        # In particular the simulations' correlated first hidden law survives.
        return CompressionResult(mixture, 0.0, np.arange(mixture.n_components), 0, True,
                                 0.0, 0.0, [0.0], initialization)
    features = _diagonal_features(mixture)
    if initial_labels is None:
        labels = original_mean_partition(mixture, count)
    else:
        labels = np.asarray(initial_labels)
        if (labels.shape != (mixture.n_components,) or not np.issubdtype(labels.dtype, np.integer)
                or np.any(labels < 0) or len(np.unique(labels)) > count):
            raise ValueError("initial_labels must assign every component to at most max_components nonnegative integer labels")
        _, labels = np.unique(labels, return_inverse=True)
    centers, masses, cost = _partition_centers(features, mixture.weights, labels, count)
    history = [cost]
    # Adding empty-cluster seeds only enlarges the candidate representative set;
    # the next nearest-center assignment cannot worsen the existing partition.
    occupied = list(np.flatnonzero(masses > 0))
    for cluster in np.flatnonzero(masses == 0):
        nearest = np.min(np.sum((features[:, None] - centers[occupied][None]) ** 2, axis=2), axis=1)
        centers[cluster] = features[int(np.argmax(mixture.weights * nearest))]
        occupied.append(int(cluster))
    converged = False
    for iteration in range(1, max_iterations + 1):
        candidate_labels = np.argmin(np.sum((features[:, None] - centers[None]) ** 2, axis=2), axis=1)
        candidate_centers, candidate_masses, candidate_cost = _partition_centers(
            features, mixture.weights, candidate_labels, count, centers)
        if candidate_cost > cost:
            # Keep the last feasible partition even if roundoff defeats the
            # theoretical monotonicity; never hide an increase in the history.
            break
        stable = np.array_equal(candidate_labels, labels)
        labels, centers, masses, cost = candidate_labels, candidate_centers, candidate_masses, candidate_cost
        history.append(cost)
        if stable:
            converged = True
            break
    occupied = np.flatnonzero(masses > 0)
    remap = np.full(count, -1, dtype=int)
    remap[occupied] = np.arange(len(occupied))
    labels = remap[labels]
    representative = centers[occupied]
    d = mixture.dimension
    covariance = np.zeros((len(occupied), d, d))
    axes = np.arange(d)
    covariance[:, axes, axes] = representative[:, d:] ** 2
    compressed = GaussianMixture(masses[occupied], representative[:, :d], covariance)
    # Recompute against the actually returned arrays, including their final
    # floating-point square/square-root representation.
    final_features = _diagonal_features(compressed)
    final_cost = float(np.sum(mixture.weights * np.sum((features - final_features[labels]) ** 2, axis=1)))
    return CompressionResult(compressed, float(np.sqrt(final_cost)), labels, iteration, converged,
        float(history[0]), final_cost, [float(value) for value in history], initialization)


def _interval_moments(lower, upper):
    """Unnormalized zeroth, first and second standard-normal interval moments."""
    if lower >= upper:
        return 0.0, 0.0, 0.0
    probability = ndtr(-lower) - ndtr(-upper) if lower >= 0 else ndtr(upper) - ndtr(lower)
    density_lower = np.exp(-.5 * lower * lower) / np.sqrt(2 * np.pi)
    density_upper = np.exp(-.5 * upper * upper) / np.sqrt(2 * np.pi)
    lower_term = lower * density_lower if np.isfinite(lower) else 0.0
    upper_term = upper * density_upper if np.isfinite(upper) else 0.0
    return float(probability), float(density_lower - density_upper), float(probability + lower_term - upper_term)


def _linear_piece(intercept, slope, lower, upper):
    p, first, second = _interval_moments(lower, upper)
    return (intercept * p + slope * first,
            intercept * intercept * p + 2 * intercept * slope * first + slope * slope * second)


def _variance(mean, second):
    variance = second - mean * mean
    scale = max(1.0, abs(second), mean * mean)
    if not np.isfinite(mean) or not np.isfinite(second) or variance < -1e-10 * scale:
        raise FloatingPointError("Ill-conditioned analytic scalar coupling moments")
    return max(0.0, variance), max(0.0, -variance)


def shared_normal_activation_difference(mean_a, std_a, mean_b, std_b, activation="relu"):
    """E[delta], Var(delta) for two affine functions of the same N(0,1).

    delta=activation(mean_a+std_a*U)-activation(mean_b+std_b*U).
    ReLU integration splits at both exact zero crossings. Piecewise-affine
    differences avoid subtracting two large second moments. The third returned
    value is the nonnegative floating-point variance clipping adjustment.
    """
    if not np.isfinite([mean_a, std_a, mean_b, std_b]).all() or min(std_a, std_b) < 0:
        raise ValueError("means must be finite and standard deviations nonnegative")
    if activation == "identity":
        return float(mean_a - mean_b), float((std_a - std_b) ** 2), 0.0
    if activation != "relu":
        raise ValueError("Exact scalar activation coupling supports identity or relu")
    thresholds = sorted(set([-np.inf, np.inf] + [-m / s for m, s in
        ((mean_a, std_a), (mean_b, std_b)) if s > 0]))
    values = []
    for lower, upper in zip(thresholds[:-1], thresholds[1:]):
        active_a = mean_a > 0 if std_a == 0 else lower >= -mean_a / std_a
        active_b = mean_b > 0 if std_b == 0 else lower >= -mean_b / std_b
        intercept = active_a * mean_a - active_b * mean_b
        slope = active_a * std_a - active_b * std_b
        values.append(_linear_piece(intercept, slope, lower, upper))
    mean, second = fsum(value[0] for value in values), fsum(value[1] for value in values)
    variance, adjustment = _variance(mean, second)
    return float(mean), float(variance), float(adjustment)


def quantized_activation_difference(mean, std, quantizer, activation="relu", sign=1):
    """Exact scalar cell-integral moments for activation(X)-activation(Q(X))."""
    if not np.isfinite([mean, std]).all() or std < 0 or sign not in (-1, 1):
        raise ValueError("Require finite mean, nonnegative std and sign +/-1")
    if activation not in ("identity", "relu"):
        raise ValueError("Exact scalar activation coupling supports identity or relu")
    if std == 0:
        return 0.0, 0.0, 0.0
    nodes = quantizer.nodes if sign == 1 else -quantizer.nodes[::-1]
    boundaries = quantizer.boundaries if sign == 1 else -quantizer.boundaries[::-1]
    pieces = []
    threshold = -mean / std
    for node, lower, upper in zip(nodes, boundaries[:-1], boundaries[1:]):
        if activation == "identity":
            pieces.append(_linear_piece(-std * node, std, lower, upper))
            continue
        quantized = max(0.0, mean + std * node)
        # On the negative piece the difference is the constant -relu(Q(X)).
        pieces.append(_linear_piece(-quantized, 0.0, lower, min(upper, threshold)))
        pieces.append(_linear_piece(mean - quantized, std, max(lower, threshold), upper))
    first, second = fsum(value[0] for value in pieces), fsum(value[1] for value in pieces)
    variance, adjustment = _variance(first, second)
    return float(first), float(variance), float(adjustment)


def weight_second_moment(layer):
    """H=E[W.T W]; shared affine biases cancel in the coupling."""
    h = layer.weight_mean.T @ layer.weight_mean
    if layer.parameter_covariance is None:
        return h + np.diag(layer.weight_variance.sum(axis=0))
    q, d = layer.weight_mean.shape
    blocks = layer.parameter_covariance[:q*d, :q*d].reshape(q, d, q, d)
    return h + np.einsum("oioj->ij", blocks)


def _after_cost_squared(mean_difference, variance_difference, h):
    value = float(mean_difference @ h @ mean_difference + np.diag(h) @ variance_difference)
    if not np.isfinite(value) or value < -1e-10 * max(1.0, np.linalg.norm(h) * (np.sum(mean_difference ** 2) + np.sum(variance_difference))):
        raise FloatingPointError("Invalid affine coupling cost")
    return max(0.0, value), max(0.0, -value)


def compression_after_affine_cost(mixture, compression, layer):
    """Feasible shared-parameter post-activation/affine compression cost."""
    source = _diagonal_features(mixture)
    target = _diagonal_features(compression.mixture)
    d, h = mixture.dimension, weight_second_moment(layer)
    cost = adjustment = 0.0
    for index, (weight, features) in enumerate(zip(mixture.weights, source)):
        representative = target[compression.labels[index]]
        moments = [shared_normal_activation_difference(features[j], features[d+j], representative[j],
            representative[d+j], layer.activation) for j in range(d)]
        mean = np.array([value[0] for value in moments])
        variance = np.array([value[1] for value in moments])
        local, clipped = _after_cost_squared(mean, variance, h)
        cost += weight * local
        adjustment += weight * (clipped + sum(value[2] for value in moments))
    return float(np.sqrt(cost)), float(adjustment)


def signature_after_affine_cost(mixture, signature, layer):
    """Exact scalar-cell coupling for the actual original diagonal signature.

    An unexpected non-coordinate eigenbasis returns None instead of silently
    changing the signature. The caller then retains its Lipschitz bound.
    """
    try:
        features = _diagonal_features(mixture)
    except ValueError:
        return None, 0.0
    dimension, h = mixture.dimension, weight_second_moment(layer)
    squared_cost = adjustment = 0.0
    for index, (weight, row) in enumerate(zip(mixture.weights, features)):
        _, vectors = _eigendecomposition(mixture.covariances[index])
        rank = signature.retained_ranks[index]
        mean_difference, variance_difference = np.zeros(dimension), np.zeros(dimension)
        assigned = set()
        for column, count in enumerate(signature.grid_sizes[index]):
            vector = vectors[:, column]
            nonzero = np.flatnonzero(vector)
            if len(nonzero) != 1 or abs(vector[nonzero[0]]) != 1 or nonzero[0] in assigned:
                return None, 0.0
            axis = int(nonzero[0]); assigned.add(axis)
            value = quantized_activation_difference(row[axis], row[dimension + axis],
                standard_normal_quantizer(count), layer.activation, sign=int(vector[axis]))
            mean_difference[axis], variance_difference[axis] = value[:2]
            adjustment += weight * value[2]
        if rank != len(assigned):
            return None, 0.0
        local, clipped = _after_cost_squared(mean_difference, variance_difference, h)
        squared_cost += weight * local
        adjustment += weight * clipped
    return float(np.sqrt(squared_cost)), float(adjustment)


@dataclass
class WassersteinLayerDiagnostics(LayerDiagnostics):
    classical_bound: float = 0.0
    output_aware_bound: float = 0.0
    compression_after_error: float = 0.0
    signature_after_error: float = 0.0
    raw_compression_after_error: float | None = None
    raw_signature_after_error: float | None = None
    coordinate_signature_coupling: bool = True
    compression_iterations: int = 0
    compression_converged: bool = True
    compression_initial_squared_cost: float = 0.0
    compression_final_squared_cost: float = 0.0
    compression_objective_history: list | None = None
    compression_labels: list | None = None
    scalar_roundoff_adjustment: float = 0.0


@dataclass
class WassersteinApproximationResult:
    mixture: GaussianMixture
    diagnostics: list
    error_bound: float
    classical_bound: float
    output_aware_bound: float
    n_inputs: int
    output_width: int
    numerical_certificate: bool = False

    @property
    def additive_error_bound(self):
        return self.classical_bound


def approximate_wasserstein_network(layers, inputs, signature_budget=10,
        max_components=5, max_iterations=50, compute_output_aware=True,
        max_signature_points=100000):
    """Original rank-zero signatures with diagonal W2 barycentric compression.

    Supports one input, with diagonal component laws whenever reduction is
    needed. A full-covariance law requiring no reduction is left unchanged;
    its standard signature retains the classical Lipschitz coupling allowance.
    There is no rank deletion or covariance projection. The classical recurrence
    is L*(B+compression+signature). For ReLU/identity coordinate signatures the
    stronger recurrence is L*B+post_compression+post_signature. Each post term is
    bounded by the minimum of its explicit coupling cost and L*pre_cost. Both
    recurrences describe identical predictions; output-aware calculations can
    be disabled to measure their extra computation. All claims concern exact
    arithmetic, not certified quadrature or floating-point interval arithmetic.
    """
    layers = list(layers)
    x = _validate_network(layers, inputs)
    if len(x) != 1:
        raise ValueError("Diagonal Wasserstein compression currently supports one input")
    _positive_integer(max_components, "max_components")
    _positive_integer(max_iterations, "max_iterations")
    if max_iterations > 50:
        raise ValueError("max_iterations must not exceed 50")
    if not isinstance(compute_output_aware, (bool, np.bool_)):
        raise ValueError("compute_output_aware must be boolean")
    _validate_signature_options(0.0, signature_budget, None, "absolute", max_signature_points)
    mean, covariance = layers[0].conditional(x)
    mixture = GaussianMixture([1.0], [mean], [covariance])
    diagnostics = [WassersteinLayerDiagnostics(0, 1, 1, 1, 0., 0., 0., 0., 0., None,
        0., 0., [0], [0], [[]], [1])]
    classical = aware = 0.0
    for index, layer in enumerate(layers[1:], start=1):
        incoming = mixture
        compression = compress_diagonal_wasserstein(incoming, max_components, max_iterations)
        compressed = compression.mixture
        signature = signature_mixture(compressed, rank_tolerance=0.0, signature_budget=signature_budget,
            max_signature_points=max_signature_points)
        assert signature.rank_error == 0.0
        lipschitz = layer.lipschitz
        compression_after = lipschitz * compression.coupling_error
        signature_after = lipschitz * signature.signature_error
        raw_compression = raw_signature = None
        adjustment = 0.0
        aligned = False
        if compute_output_aware and layer.activation in ("identity", "relu"):
            if compression.coupling_error == 0:
                raw_compression = 0.0
            else:
                raw_compression, clipped = compression_after_affine_cost(incoming, compression, layer)
                adjustment += clipped
            raw_signature, clipped = signature_after_affine_cost(compressed, signature, layer)
            adjustment += clipped
            aligned = raw_signature is not None
            compression_after = min(compression_after, raw_compression)
            if aligned:
                signature_after = min(signature_after, raw_signature)
        local = compression.coupling_error + signature.signature_error
        classical = lipschitz * (classical + local)
        aware = lipschitz * aware + compression_after + signature_after
        means, covariances = [], []
        for point in signature.points:
            mean, covariance = layer.conditional(point.reshape(1, layer.in_features))
            means.append(mean); covariances.append(covariance)
        mixture = GaussianMixture(signature.weights, means, covariances)
        diagnostics.append(WassersteinLayerDiagnostics(index, incoming.n_components, compressed.n_components,
            mixture.n_components, compression.coupling_error, 0.0, signature.signature_error, local, local,
            lipschitz, float(aware), float(classical), signature.retained_ranks, signature.original_ranks,
            signature.grid_sizes, signature.signature_counts, classical_bound=float(classical),
            output_aware_bound=float(aware), compression_after_error=float(compression_after),
            signature_after_error=float(signature_after), raw_compression_after_error=raw_compression,
            raw_signature_after_error=raw_signature, coordinate_signature_coupling=aligned,
            compression_iterations=compression.iterations, compression_converged=compression.converged,
            compression_initial_squared_cost=compression.initial_squared_cost,
            compression_final_squared_cost=compression.final_squared_cost,
            compression_objective_history=compression.objective_history,
            compression_labels=compression.labels.tolist(), scalar_roundoff_adjustment=float(adjustment)))
    return WassersteinApproximationResult(mixture, diagnostics, float(aware), float(classical),
        float(aware), 1, layers[-1].out_features)
