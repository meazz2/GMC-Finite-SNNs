"""Activation-centroid signatures with analytic coupling costs.

The constructions here apply to one input and identity/ReLU activations.
Rectangular cells live in independent standardized Gaussian coordinates;
their representatives are conditional means *after* activation.  Scalar
candidate grids use nested greedy splits, not an optimal Lloyd solution.
Correlated Gaussian components must be explicitly decorrelated, at a reported
Gaussian Wasserstein cost, or rejected.  Bounds use exact-arithmetic formulas;
ordinary floating point evaluation is not an interval certificate.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import ndtr, ndtri

from .core import (GaussianMixture, _validate_network, compress_mixture,
                   gaussian_w2_squared)


_FRACTIONS = np.array([0.2, 0.35, 0.5, 0.65, 0.8])


def _normal_mass(lower, upper):
    lower, upper = np.broadcast_arrays(lower, upper)
    mass = ndtr(upper) - ndtr(lower)
    return np.where(lower >= 0, ndtr(-lower) - ndtr(-upper), mass)


def _normal_raw(lower, upper):
    lower, upper = np.broadcast_arrays(lower, upper)
    valid = upper > lower
    mass = np.where(valid, _normal_mass(lower, upper), 0.0)
    pl = np.exp(-0.5 * lower ** 2) / np.sqrt(2 * np.pi)
    pu = np.exp(-0.5 * upper ** 2) / np.sqrt(2 * np.pi)
    lp = np.zeros_like(pl)
    up = np.zeros_like(pu)
    np.multiply(lower, pl, out=lp, where=np.isfinite(lower))
    np.multiply(upper, pu, out=up, where=np.isfinite(upper))
    return mass, np.where(valid, pl - pu, 0.0), np.where(valid, mass + lp - up, 0.0)


def activated_interval_moments(mean, variance, lower=-np.inf, upper=np.inf,
                               activation="relu"):
    """Mass, conditional activated mean and variance on a latent-normal cell.

    If T is standard normal and Z=mean+sqrt(variance)*T, the interval is
    ``lower < T <= upper``.  ReLU's atom at zero is included automatically.
    The standardized latent variable remains valid when variance is zero.
    Empty/numerically zero-mass cells return zero moments.
    """
    if activation not in ("identity", "relu"):
        raise ValueError("activation must be identity or relu")
    mean, variance, lower, upper = np.broadcast_arrays(
        np.asarray(mean, float), np.asarray(variance, float),
        np.asarray(lower, float), np.asarray(upper, float))
    if (not np.isfinite(mean).all() or not np.isfinite(variance).all()
            or np.any(variance < 0) or np.isnan(lower).any()
            or np.isnan(upper).any() or np.any(upper < lower)):
        raise ValueError("invalid Gaussian interval parameters")
    sigma = np.sqrt(variance)
    mass = _normal_raw(lower, upper)[0]
    integration_lower = lower
    if activation == "relu":
        breakpoint = np.divide(-mean, sigma, out=np.zeros_like(mean), where=sigma > 0)
        integration_lower = np.maximum(lower, breakpoint)
    positive_mass, first_t, second_t = _normal_raw(integration_lower, upper)
    # Center in standardized coordinates before adding the location.  Direct
    # E[A**2]-E[A]**2 loses an O(1) variance when the mean is O(1e8).
    t_mean = np.divide(first_t, positive_mass, out=np.zeros_like(first_t), where=positive_mass > 0)
    t_second = np.divide(second_t, positive_mass, out=np.zeros_like(second_t), where=positive_mass > 0)
    positive_mean = mean + sigma * t_mean
    positive_variance = variance * np.maximum(0.0, t_second - t_mean ** 2)
    fraction = np.divide(positive_mass, mass, out=np.zeros_like(mass), where=mass > 0)
    fraction = np.clip(fraction, 0.0, 1.0)
    if activation == "relu":
        positive_mean = np.maximum(0.0, positive_mean)
    centroid = fraction * positive_mean
    conditional_variance = fraction * positive_variance + fraction * (1 - fraction) * positive_mean ** 2
    constant = mean if activation == "identity" else np.maximum(mean, 0)
    centroid = np.where((sigma == 0) & (mass > 0), constant, centroid)
    conditional_variance = np.where(sigma == 0, 0.0, conditional_variance)
    return mass, centroid, conditional_variance


def _best_splits(mean, variance, lower, upper, activation):
    """Best of five conditional latent quantiles plus the ReLU breakpoint."""
    mean, variance, lower, upper = np.broadcast_arrays(mean, variance, lower, upper)
    mass = _normal_mass(lower, upper)
    probability = ndtr(lower)[..., None] + mass[..., None] * _FRACTIONS
    survival = ndtr(-upper)[..., None] + mass[..., None] * (1 - _FRACTIONS)
    thresholds = np.where(lower[..., None] >= 0, -ndtri(survival), ndtri(probability))
    if activation == "relu":
        sigma = np.sqrt(variance)
        breakpoint = np.divide(-mean, sigma, out=np.zeros_like(mean), where=sigma > 0)
        thresholds = np.concatenate((thresholds, breakpoint[..., None]), axis=-1)
    valid = (thresholds > lower[..., None]) & (thresholds < upper[..., None]) & np.isfinite(thresholds)
    # Replace inadmissible breakpoints before evaluating interval integrals.
    thresholds = np.where(valid, thresholds, thresholds[..., 2, None])
    left_mass, left_mean, _ = activated_interval_moments(
        mean[..., None], variance[..., None], lower[..., None], thresholds, activation)
    right_mass, right_mean, _ = activated_interval_moments(
        mean[..., None], variance[..., None], thresholds, upper[..., None], activation)
    fraction_left = np.divide(left_mass, mass[..., None], out=np.zeros_like(left_mass), where=mass[..., None] > 0)
    fraction_right = np.divide(right_mass, mass[..., None], out=np.zeros_like(right_mass), where=mass[..., None] > 0)
    # Conditional variance reduction is stable even if the source mean is large.
    gains = fraction_left * fraction_right * (left_mean - right_mean) ** 2
    gains = np.where(valid, gains, -1.0)
    best = np.argmax(gains, axis=-1)
    chosen = np.take_along_axis(thresholds, best[..., None], axis=-1)[..., 0]
    gain = np.take_along_axis(gains, best[..., None], axis=-1)[..., 0]
    return chosen, np.maximum(gain, 0.0)


def _scalar_families(mean, variance, budget, activation):
    """Compute nested scalar candidate costs simultaneously across coordinates."""
    d = len(mean)
    lower = np.full((d, budget), -np.inf)
    upper = np.full((d, budget), np.inf)
    masses = np.zeros((d, budget))
    masses[:, 0] = 1.0
    gains = np.full((d, budget), -1.0)
    thresholds = np.zeros((d, budget))
    thresholds[:, 0], gains[:, 0] = _best_splits(mean, variance, lower[:, 0], upper[:, 0], activation)
    costs = np.zeros((d, budget + 1))
    costs[:, 0] = np.inf
    costs[:, 1] = activated_interval_moments(mean, variance, activation=activation)[2]
    split_indices = np.zeros((d, budget + 1), dtype=int)
    split_thresholds = np.zeros((d, budget + 1))
    rows = np.arange(d)
    for count in range(2, budget + 1):
        selected = np.argmax(gains[:, :count - 1], axis=1)
        split = thresholds[rows, selected]
        old_upper = upper[rows, selected].copy()
        improvement = np.maximum(gains[rows, selected], 0.0)
        costs[:, count] = np.maximum(0.0, costs[:, count - 1] - improvement)
        active = improvement > 0
        if not np.any(active):
            costs[:, count + 1:] = costs[:, count, None]
            break
        split_indices[:, count] = selected
        split_thresholds[:, count] = split
        # A coordinate with no possible reduction keeps its existing cells.
        # Repeatedly splitting a constant cell would needlessly drive its
        # Gaussian probability into underflow for large requested budgets.
        active_rows = rows[active]
        lower[active_rows, count - 1] = split[active]
        upper[active_rows, count - 1] = old_upper[active]
        upper[active_rows, selected[active]] = split[active]
        for columns in (selected[active], np.full(len(active_rows), count - 1)):
            cell_lower, cell_upper = lower[active_rows, columns], upper[active_rows, columns]
            masses[active_rows, columns] = _normal_mass(cell_lower, cell_upper)
            threshold, gain = _best_splits(mean[active], variance[active], cell_lower, cell_upper, activation)
            thresholds[active_rows, columns] = threshold
            gains[active_rows, columns] = masses[active_rows, columns] * gain
    return costs, split_indices, split_thresholds


def _allocate_costs(costs, budget, weights):
    d = len(costs)
    previous = np.zeros(budget + 1)
    choices = np.ones((d, budget + 1), dtype=int)
    counts = np.arange(1, budget + 1)
    quotients = counts[:, None] // counts[None, :]
    infeasible = counts[None, :] > counts[:, None]
    for axis in range(d - 1, -1, -1):
        candidates = weights[axis] * costs[axis, None, 1:] + previous[quotients]
        candidates[infeasible] = np.inf
        best = np.argmin(candidates, axis=1)
        previous = np.concatenate(([np.inf], candidates[np.arange(budget), best]))
        choices[axis, 1:] = best + 1
    result = []
    available = budget
    for axis in range(d):
        count = int(choices[axis, available])
        result.append(count)
        available //= count
    return result


@dataclass
class ActivatedSignature:
    weights: np.ndarray
    points: np.ndarray
    coordinate_distortions: np.ndarray
    weighted_cost: float
    distortion: float
    grid_sizes: list
    cell_bounds: np.ndarray


def _product_signature(mean, variance, budget, activation, weights):
    costs, split_indices, split_thresholds = _scalar_families(mean, variance, budget, activation)
    grid = _allocate_costs(costs, budget, weights)
    partitions = []
    distortions = []
    for axis, count in enumerate(grid):
        lower, upper = [-np.inf], [np.inf]
        for n in range(2, count + 1):
            j = split_indices[axis, n]
            split = split_thresholds[axis, n]
            lower.append(split)
            upper.append(upper[j])
            upper[j] = split
        lower, upper = np.asarray(lower), np.asarray(upper)
        mass, centroid, conditional_variance = activated_interval_moments(
            mean[axis], variance[axis], lower, upper, activation)
        partitions.append((mass, centroid, lower, upper))
        distortions.append(float(mass @ conditional_variance))
    indices = np.asarray(list(product(*(range(n) for n in grid))), dtype=int)
    n_points, d = indices.shape
    points = np.empty((n_points, d))
    probability = np.ones(n_points)
    bounds = np.empty((n_points, d, 2))
    for axis, (mass, centroid, lower, upper) in enumerate(partitions):
        selected = indices[:, axis]
        probability *= mass[selected]
        points[:, axis] = centroid[selected]
        bounds[:, axis, 0] = lower[selected]
        bounds[:, axis, 1] = upper[selected]
    distortions = np.asarray(distortions)
    return ActivatedSignature(probability, points, distortions, float(weights @ distortions),
                              float(distortions.sum()), grid, bounds)


def _tree_signature(mean, variance, budget, activation, weights):
    d = len(mean)
    lower = np.full((budget, d), -np.inf)
    upper = np.full((budget, d), np.inf)
    probabilities = np.zeros(budget)
    probabilities[0] = 1.0
    centroids = np.zeros((budget, d))
    variances = np.zeros((budget, d))
    _, centroids[0], variances[0] = activated_interval_moments(mean, variance, activation=activation)
    thresholds = np.zeros((budget, d))
    gains = np.zeros((budget, d))
    thresholds[0], gains[0] = _best_splits(mean, variance, lower[0], upper[0], activation)
    count = 1
    while count < budget:
        scores = probabilities[:count, None] * gains[:count] * weights[None, :]
        leaf, axis = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[leaf, axis] <= 0:
            break
        split = thresholds[leaf, axis]
        parent_mass = _normal_mass(lower[leaf, axis], upper[leaf, axis])
        old_probability = probabilities[leaf]
        for array in (lower, upper, centroids, variances, thresholds, gains):
            array[count] = array[leaf]
        upper[leaf, axis] = split
        lower[count, axis] = split
        for child in (leaf, count):
            mass, centroid, conditional_variance = activated_interval_moments(
                mean[axis], variance[axis], lower[child, axis], upper[child, axis], activation)
            probabilities[child] = old_probability * mass / parent_mass
            centroids[child, axis] = centroid
            variances[child, axis] = conditional_variance
            thresholds[child, axis], gains[child, axis] = _best_splits(
                mean[axis], variance[axis], lower[child, axis], upper[child, axis], activation)
        count += 1
    distortion = probabilities[:count] @ variances[:count]
    bounds = np.stack((lower[:count], upper[:count]), axis=-1)
    return ActivatedSignature(probabilities[:count], centroids[:count], distortion,
                              float(weights @ distortion), float(distortion.sum()), [], bounds)


def activated_signature(mean, variances, budget=10, activation="relu", weights=None,
                        method="product"):
    """Quantize independent activated Gaussian coordinates using <= budget points.

    ``weights`` are nonnegative per-coordinate construction/cost weights,
    normally diag(E[W.T W]) for the following affine layer.  Both constructions
    use exact conditional centroids and interval-integral residual costs.
    ``cell_bounds`` are standardized latent-normal bounds, not activated bounds.
    """
    mean, variances = np.asarray(mean, float), np.asarray(variances, float)
    if (mean.ndim != 1 or not len(mean) or variances.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(variances).all()
            or np.any(variances < 0)):
        raise ValueError("mean and variances must be finite equal-length nonempty vectors with variances nonnegative")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, bool) or not 1 <= budget <= 4096:
        raise ValueError("budget must be an integer in [1,4096]")
    if activation not in ("identity", "relu"):
        raise ValueError("activation must be identity or relu")
    if method not in ("product", "tree"):
        raise ValueError("method must be product or tree")
    weights = np.ones_like(mean) if weights is None else np.asarray(weights, float)
    if weights.shape != mean.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("weights must be finite, nonnegative, and match mean")
    result = (_product_signature if method == "product" else _tree_signature)(
        mean, variances, int(budget), activation, weights)
    positive = result.weights > 0
    result.weights = result.weights[positive]
    result.points = result.points[positive]
    result.cell_bounds = result.cell_bounds[positive]
    if not np.isclose(result.weights.sum(), 1.0, atol=1e-10):
        raise FloatingPointError("signature probabilities do not sum to one")
    result.weights /= result.weights.sum()
    return result


def affine_gram(layer):
    """E[W.T W], including within-row correlated weight laws."""
    gram = layer.weight_mean.T @ layer.weight_mean
    if layer.parameter_covariance is None:
        return gram + np.diag(layer.weight_variance.sum(axis=0))
    d = layer.in_features
    for output in range(layer.out_features):
        block = slice(output * d, (output + 1) * d)
        gram += layer.parameter_covariance[block, block]
    return gram


def decorrelate_mixture(mixture, mode="diagonalize"):
    """Replace each covariance by its diagonal, paying component-coupled W2."""
    if mode not in ("diagonalize", "reject"):
        raise ValueError("correlation_mode must be diagonalize or reject")
    covariances = []
    cost = 0.0
    changed = False
    for weight, mean, covariance in zip(mixture.weights, mixture.means, mixture.covariances):
        diagonal = np.diag(np.diag(covariance))
        correlated = np.any(covariance != diagonal)
        if correlated and mode == "reject":
            raise ValueError("correlated Gaussian component: use correlation_mode='diagonalize' to pay its decorrelation cost")
        if correlated:
            cost += weight * gaussian_w2_squared(mean, covariance, mean, diagonal)
            changed = True
        covariances.append(diagonal)
    if not changed:
        return mixture, 0.0
    return GaussianMixture(mixture.weights, mixture.means, covariances), float(np.sqrt(cost))


def _conditional_activated(layer, points):
    """Apply only the random affine map; points have already been activated."""
    means = points @ layer.weight_mean.T + layer.bias_mean
    count, q = len(points), layer.out_features
    covariances = np.zeros((count, q, q))
    if layer.parameter_covariance is None:
        variances = points ** 2 @ layer.weight_variance.T + layer.bias_variance
        axes = np.arange(q)
        covariances[:, axes, axes] = variances
    else:
        d = layer.in_features
        design = np.zeros((q, layer.parameter_covariance.shape[0]))
        for output in range(q):
            design[output, layer.weight_mean.size + output] = 1.0
        for index, point in enumerate(points):
            for output in range(q):
                design[output, output * d:(output + 1) * d] = point
            covariance = design @ layer.parameter_covariance @ design.T
            covariances[index] = (covariance + covariance.T) / 2
    return means, covariances


@dataclass
class ActivatedLayerDiagnostics:
    layer_index: int
    input_components: int
    compressed_components: int
    output_components: int
    compression_error: float
    decorrelation_error: float
    signature_error: float
    weighted_signature_error: float
    lipschitz: float | None
    error_bound: float
    grid_sizes: list
    signature_counts: list
    method: str


@dataclass
class ActivatedApproximationResult:
    mixture: GaussianMixture
    diagnostics: list
    error_bound: float
    n_inputs: int
    output_width: int

    def meets_target(self, target_error):
        if not np.isfinite(target_error) or target_error < 0:
            raise ValueError("target_error must be finite and nonnegative")
        return self.error_bound <= target_error


def approximate_activated_network(layers, inputs, signature_budget=10,
                                  max_components=5, method="product",
                                  output_weighted=True,
                                  correlation_mode="diagonalize", target_error=None):
    """Single-input network approximation with postactivation centroid points.

    Budget applies to each compressed Gaussian, as in ``approximate_network``.
    The first affine distribution is exact.  Subsequent bounds obey
    B_next = L*(B + compression + decorrelation) + weighted_signature_error.
    With output_weighted=False construction uses unweighted distortion, but
    its certificate still evaluates the actual E[W.T W] coupling cost.
    """
    layers = list(layers)
    x = _validate_network(layers, inputs)
    if len(x) != 1:
        raise ValueError("activation-aware approximation currently supports one input only")
    if any(layer.activation not in ("identity", "relu") for layer in layers):
        raise ValueError("activation-aware approximation supports identity and relu only")
    if not isinstance(signature_budget, (int, np.integer)) or isinstance(signature_budget, bool) or not 1 <= signature_budget <= 4096:
        raise ValueError("signature_budget must be an integer in [1,4096]")
    if not isinstance(max_components, (int, np.integer)) or isinstance(max_components, bool) or max_components < 1:
        raise ValueError("max_components must be a positive integer")
    if method not in ("product", "tree"):
        raise ValueError("method must be product or tree")
    if correlation_mode not in ("diagonalize", "reject"):
        raise ValueError("correlation_mode must be diagonalize or reject")
    if not isinstance(output_weighted, (bool, np.bool_)):
        raise ValueError("output_weighted must be boolean")
    if target_error is not None and (not np.isfinite(target_error) or target_error < 0):
        raise ValueError("target_error must be finite and nonnegative")
    mean, covariance = layers[0].conditional(x)
    mixture = GaussianMixture([1.0], [mean], [covariance])
    diagnostics = [ActivatedLayerDiagnostics(0, 1, 1, 1, 0.0, 0.0, 0.0, 0.0,
                                             None, 0.0, [[]], [1], method)]
    bound = 0.0
    for index, layer in enumerate(layers[1:], start=1):
        input_components = mixture.n_components
        compressed, compression_error = compress_mixture(mixture, max_components)
        independent, decorrelation_error = decorrelate_mixture(compressed, correlation_mode)
        diagonal_h = np.maximum(0.0, np.diag(affine_gram(layer)))
        construction_weights = diagonal_h if output_weighted else np.ones(layer.in_features)
        points, probabilities, grids, counts = [], [], [], []
        unweighted_cost = weighted_cost = 0.0
        for weight, mean, covariance in zip(independent.weights, independent.means, independent.covariances):
            signature = activated_signature(mean, np.diag(covariance), signature_budget,
                                            layer.activation, construction_weights, method)
            points.append(signature.points)
            probabilities.append(weight * signature.weights)
            grids.append(signature.grid_sizes)
            counts.append(len(signature.weights))
            unweighted_cost += weight * signature.distortion
            weighted_cost += weight * float(diagonal_h @ signature.coordinate_distortions)
        means, covariances = _conditional_activated(layer, np.concatenate(points))
        mixture = GaussianMixture(np.concatenate(probabilities), means, covariances)
        lipschitz = layer.lipschitz
        weighted_error = float(np.sqrt(max(0.0, weighted_cost)))
        bound = lipschitz * (bound + compression_error + decorrelation_error) + weighted_error
        diagnostics.append(ActivatedLayerDiagnostics(
            index, input_components, compressed.n_components, mixture.n_components,
            compression_error, decorrelation_error, float(np.sqrt(max(0.0, unweighted_cost))),
            weighted_error, lipschitz, float(bound), grids, counts, method))
    result = ActivatedApproximationResult(mixture, diagnostics, float(bound), 1, layers[-1].out_features)
    if target_error is not None and not result.meets_target(target_error):
        raise ValueError(f"target_error={target_error:g} is not certified: achieved analytic upper bound is {bound:.12g}")
    return result
