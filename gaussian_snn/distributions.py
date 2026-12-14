"""Finite-input Gaussian SNN approximation with certified coupling costs.

Layers apply their activation *before* the random affine map. Parameters are
independent between layers, but the same sampled parameters act on all inputs.
The reported bounds are analytic upper bounds in exact arithmetic; floating
point evaluation is not an interval-arithmetic certificate.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import prod
from typing import Optional

import numpy as np
from scipy.special import ndtr, ndtri


def _psd(matrix, name="covariance"):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be finite")
    scale = max(1.0, float(np.max(np.abs(matrix), initial=0.0)))
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-10 * scale):
        raise ValueError(f"{name} must be symmetric")
    diagonal = np.diag(matrix)
    if np.count_nonzero(matrix) == np.count_nonzero(diagonal):
        if diagonal.min(initial=0) < -1e-10 * scale:
            raise ValueError(f"{name} must be positive semidefinite")
        return np.diag(np.maximum(diagonal, 0))
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    if values.min(initial=0) < -1e-10 * scale:
        raise ValueError(f"{name} must be positive semidefinite")
    # Clip only negative roundoff; every positive eigenvalue remains accounted.
    values = np.maximum(values, 0)
    return (vectors * values) @ vectors.T


def _sqrt_psd(matrix):
    diagonal = np.diag(matrix)
    if np.count_nonzero(matrix) == np.count_nonzero(diagonal):
        return np.diag(np.sqrt(np.maximum(diagonal, 0)))
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


@dataclass
class GaussianMixture:
    """Gaussian mixture on a vector space; singular components are supported."""

    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    def __post_init__(self):
        self.weights = np.asarray(self.weights, dtype=float).copy()
        self.means = np.asarray(self.means, dtype=float).copy()
        self.covariances = np.asarray(self.covariances, dtype=float).copy()
        if self.means.ndim != 2 or self.means.shape[0] == 0 or self.means.shape[1] == 0:
            raise ValueError("means must have shape [positive components, positive dimension]")
        n, d = self.means.shape
        if self.weights.shape != (n,) or self.covariances.shape != (n, d, d):
            raise ValueError("mixture arrays have inconsistent shapes")
        if not np.isfinite(self.means).all() or not np.isfinite(self.weights).all():
            raise ValueError("means and weights must be finite")
        if np.any(self.weights < 0) or not np.isclose(self.weights.sum(), 1.0, atol=1e-10):
            raise ValueError("weights must be nonnegative and sum to one")
        positive = self.weights > 0
        self.weights = self.weights[positive]
        self.weights /= self.weights.sum()
        self.means = self.means[positive]
        self.covariances = np.array([_psd(c) for c in self.covariances[positive]])

    @property
    def n_components(self):
        return len(self.weights)

    @property
    def dimension(self):
        return self.means.shape[1]

    def moments(self):
        mean = self.weights @ self.means
        centered = self.means - mean
        covariance = np.einsum("k,kij->ij", self.weights, self.covariances)
        covariance += np.einsum("k,ki,kj->ij", self.weights, centered, centered)
        return mean, covariance

    def sample(self, n_samples, rng=0):
        if not isinstance(n_samples, (int, np.integer)) or n_samples < 0:
            raise ValueError("n_samples must be a nonnegative integer")
        rng = _rng(rng)
        labels = rng.choice(self.n_components, size=n_samples, p=self.weights)
        result = np.empty((n_samples, self.dimension))
        for k in range(self.n_components):
            mask = labels == k
            result[mask] = self.means[k] + rng.standard_normal((mask.sum(), self.dimension)) @ _sqrt_psd(self.covariances[k]).T
        return result


def gaussian_w2_squared(mean_a, covariance_a, mean_b, covariance_b):
    """Exact Gaussian W2 squared, including singular covariance matrices."""
    a = np.asarray(covariance_a, dtype=float)
    b = np.asarray(covariance_b, dtype=float)
    diagonal_a, diagonal_b = np.diag(a), np.diag(b)
    if (np.count_nonzero(a) == np.count_nonzero(diagonal_a)
            and np.count_nonzero(b) == np.count_nonzero(diagonal_b)):
        displacement = np.asarray(mean_a) - np.asarray(mean_b)
        root_difference = np.sqrt(np.maximum(diagonal_a, 0)) - np.sqrt(np.maximum(diagonal_b, 0))
        return float(displacement @ displacement + root_difference @ root_difference)
    root_a = _sqrt_psd(a)
    root_b = _sqrt_psd(b)
    # Nuclear-norm form avoids square-root amplification of spurious small
    # positive eigenvalues of sqrt(A) B sqrt(A) for singular matrices.
    cross_trace = np.linalg.svd(root_a @ root_b, compute_uv=False).sum()
    displacement = np.asarray(mean_a) - np.asarray(mean_b)
    return float(max(0.0, displacement @ displacement + np.trace(a) + np.trace(b) - 2 * cross_trace))


@dataclass
class GaussianAffine:
    """Independent Gaussian layer: W activation(x) + b.

    ``parameter_covariance`` indexes ``[W.ravel(order='C'), b]``. Alternatively
    use independent ``weight_variance`` and ``bias_variance`` (scalars or
    broadcastable arrays). Zero variance yields deterministic parameters.
    """

    weight_mean: np.ndarray
    bias_mean: np.ndarray
    parameter_covariance: Optional[np.ndarray] = None
    weight_variance: Optional[np.ndarray] = None
    bias_variance: Optional[np.ndarray] = None
    activation: str = "identity"

    def __post_init__(self):
        self.weight_mean = np.asarray(self.weight_mean, dtype=float).copy()
        self.bias_mean = np.asarray(self.bias_mean, dtype=float).copy()
        if self.weight_mean.ndim != 2 or min(self.weight_mean.shape) < 1:
            raise ValueError("weight_mean must have shape [out_features,in_features]")
        if self.bias_mean.shape != (self.weight_mean.shape[0],):
            raise ValueError("bias_mean must match out_features")
        if not np.isfinite(self.weight_mean).all() or not np.isfinite(self.bias_mean).all():
            raise ValueError("parameter means must be finite")
        if self.activation not in ("identity", "relu", "tanh"):
            raise ValueError("activation must be identity, relu, or tanh")
        size = self.weight_mean.size + self.bias_mean.size
        if self.parameter_covariance is not None:
            if self.weight_variance is not None or self.bias_variance is not None:
                raise ValueError("specify either full covariance or diagonal variances")
            self.parameter_covariance = _psd(self.parameter_covariance, "parameter_covariance")
            if self.parameter_covariance.shape != (size, size):
                raise ValueError("parameter_covariance has incompatible shape")
        else:
            wv = np.broadcast_to(0.0 if self.weight_variance is None else self.weight_variance, self.weight_mean.shape)
            bv = np.broadcast_to(0.0 if self.bias_variance is None else self.bias_variance, self.bias_mean.shape)
            variances = np.concatenate((wv.ravel(), bv))
            if not np.isfinite(variances).all() or np.any(variances < 0):
                raise ValueError("variances must be finite and nonnegative")
            self.weight_variance = np.array(wv, dtype=float, copy=True)
            self.bias_variance = np.array(bv, dtype=float, copy=True)

    @property
    def in_features(self):
        return self.weight_mean.shape[1]

    @property
    def out_features(self):
        return self.weight_mean.shape[0]

    def activate(self, values):
        if self.activation == "relu":
            return np.maximum(values, 0)
        if self.activation == "tanh":
            return np.tanh(values)
        return values

    @property
    def lipschitz(self):
        """sqrt(lambda_max(E[W.T W])); biases cancel in the coupling.

        For diagonal parameter laws, repeated evaluations reuse the constant
        only while the weight means and variances remain exactly unchanged.
        The snapshots keep this safe when callers mutate the public arrays.
        """
        if self.parameter_covariance is None:
            cached = getattr(self, "_lipschitz_cache", None)
            if cached is not None and np.array_equal(self.weight_mean, cached[0]) and np.array_equal(self.weight_variance, cached[1]):
                return cached[2]
        d = self.in_features
        gram = self.weight_mean.T @ self.weight_mean
        if self.parameter_covariance is None:
            gram = gram + np.diag(self.weight_variance.sum(axis=0))
        else:
            for output in range(self.out_features):
                block = slice(output * d, (output + 1) * d)
                gram = gram + self.parameter_covariance[block, block]
        constant = float(np.sqrt(max(0.0, np.linalg.eigvalsh(gram)[-1])))
        if self.parameter_covariance is None:
            self._lipschitz_cache = (self.weight_mean.copy(), self.weight_variance.copy(), constant)
        return constant

    def conditional(self, inputs):
        """Exact joint Gaussian output for a deterministic finite input set."""
        x = np.asarray(inputs, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError("inputs must have shape [n_points,in_features]")
        x = self.activate(x)
        n, _ = x.shape
        q = self.out_features
        mean = (x @ self.weight_mean.T + self.bias_mean).ravel()
        if self.parameter_covariance is None:
            covariance = np.zeros((n * q, n * q))
            for output in range(q):
                covariance[output::q, output::q] = (x * self.weight_variance[output]) @ x.T + self.bias_variance[output]
            return mean, (covariance + covariance.T) / 2
        design = np.zeros((n * q, self.parameter_covariance.shape[0]))
        for point in range(n):
            for output in range(q):
                row = point * q + output
                start = output * self.in_features
                design[row, start:start + self.in_features] = x[point]
                design[row, self.weight_mean.size + output] = 1
        covariance = design @ self.parameter_covariance @ design.T
        return mean, (covariance + covariance.T) / 2


@dataclass(frozen=True)
class Quantizer1D:
    nodes: np.ndarray
    probabilities: np.ndarray
    boundaries: np.ndarray
    distortion: float


def _interval_moments(boundaries):
    lower, upper = boundaries[:-1], boundaries[1:]
    density_lower = np.exp(-lower * lower / 2) / np.sqrt(2 * np.pi)
    density_upper = np.exp(-upper * upper / 2) / np.sqrt(2 * np.pi)
    probability = ndtr(upper) - ndtr(lower)
    # Use survival differences for positive intervals to avoid cancellation.
    positive = lower >= 0
    probability[positive] = ndtr(-lower[positive]) - ndtr(-upper[positive])
    first = density_lower - density_upper
    lower_term = np.zeros_like(lower)
    upper_term = np.zeros_like(upper)
    np.multiply(lower, density_lower, out=lower_term, where=np.isfinite(lower))
    np.multiply(upper, density_upper, out=upper_term, where=np.isfinite(upper))
    second = probability + lower_term - upper_term
    return probability, first, second


@lru_cache(maxsize=256)
def standard_normal_quantizer(n_points):
    """Symmetric Lloyd grid; exact interval-integral distortion for this grid.

    Lloyd's iteration need not prove global grid optimality. The budget dynamic
    program is optimal over these computed one-dimensional candidate grids.
    """
    if not isinstance(n_points, (int, np.integer)) or not 1 <= n_points <= 4096:
        raise ValueError("n_points must be an integer in [1,4096]")
    nodes = ndtri((np.arange(n_points) + 0.5) / n_points)
    for _ in range(2000):
        boundaries = np.concatenate(([-np.inf], (nodes[:-1] + nodes[1:]) / 2, [np.inf]))
        probability, first, _ = _interval_moments(boundaries)
        if np.any(probability <= 0):
            raise FloatingPointError("quantizer cell probability underflow")
        updated = first / probability
        updated = (updated - updated[::-1]) / 2
        change = np.max(np.abs(updated - nodes))
        nodes = updated
        if change < 1e-12:
            break
    boundaries = np.concatenate(([-np.inf], (nodes[:-1] + nodes[1:]) / 2, [np.inf]))
    probability, first, second = _interval_moments(boundaries)
    distortion = float(max(0.0, np.sum(second - 2 * nodes * first + nodes * nodes * probability)))
    for array in (nodes, probability, boundaries):
        array.setflags(write=False)
    return Quantizer1D(nodes, probability, boundaries, distortion)


def allocate_grid(eigenvalues, signature_budget):
    """Exact integer-product budget allocation over computed 1D grids."""
    values = np.asarray(eigenvalues, dtype=float)
    if values.ndim != 1 or np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError("eigenvalues must be finite and nonnegative")
    if not isinstance(signature_budget, (int, np.integer)) or not 1 <= signature_budget <= 4096:
        raise ValueError("signature_budget must be an integer in [1,4096]")
    rank, budget = len(values), int(signature_budget)
    if rank == 0:
        return ()
    costs = np.array([0.0] + [standard_normal_quantizer(n).distortion for n in range(1, budget + 1)])
    previous = np.zeros(budget + 1)
    choices = np.ones((rank, budget + 1), dtype=int)
    # Batch the budget states for modest budgets. The same n=1,...,b order
    # preserves the scalar dynamic program's first-minimum tie rule. Larger
    # budgets keep the scalar path to avoid quadratic working memory.
    if budget <= 128:
        counts = np.arange(1, budget + 1)
        quotients = counts[:, None] // counts[None, :]
        infeasible = counts[None, :] > counts[:, None]
    for axis in range(rank - 1, -1, -1):
        current = np.full(budget + 1, np.inf)
        if budget <= 128:
            candidates = values[axis] * costs[None, 1:] + previous[quotients]
            candidates[infeasible] = np.inf
            best = np.argmin(candidates, axis=1)
            current[1:] = candidates[np.arange(budget), best]
            choices[axis, 1:] = best + 1
            previous = current
            continue
        for available in range(1, budget + 1):
            counts = np.arange(1, available + 1)
            candidates = values[axis] * costs[counts] + previous[available // counts]
            best = int(np.argmin(candidates))
            current[available] = candidates[best]
            choices[axis, available] = counts[best]
        previous = current
    counts = []
    available = budget
    for axis in range(rank):
        count = int(choices[axis, available])
        counts.append(count)
        available //= count
    return tuple(counts)


def compress_mixture(mixture, max_components):
    """Cluster component means, moment-match, and return a feasible W2 bound.

    Euclidean Lloyd clustering follows the paper's means-only construction:
    deterministic farthest-point initialization and unweighted mean centroids.
    Original mixture probabilities enter the subsequent moment matching.
    Original component i is coupled to its assigned merged Gaussian with all
    its original weight. This plan is feasible without an optimal-transport LP.
    """
    if not isinstance(max_components, (int, np.integer)) or max_components < 1:
        raise ValueError("max_components must be a positive integer")
    if mixture.n_components <= max_components:
        return mixture, 0.0
    features = mixture.means
    selected = [0]
    distances = np.sum((features - features[selected[0]]) ** 2, axis=1)
    while len(selected) < max_components:
        scores = distances.copy()
        scores[selected] = -1
        choice = int(np.argmax(scores))
        selected.append(choice)
        distances = np.minimum(distances, np.sum((features - features[choice]) ** 2, axis=1))
    centers = features[selected].copy()
    old_labels = None
    for _ in range(50):
        distances = np.sum((features[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)
        if old_labels is not None and np.array_equal(labels, old_labels):
            break
        old_labels = labels.copy()
        for cluster in range(max_components):
            mask = labels == cluster
            if mask.any():
                centers[cluster] = np.mean(features[mask], axis=0)
    weights, means, covariances = [], [], []
    total_cost = 0.0
    for cluster in range(max_components):
        indices = np.flatnonzero(labels == cluster)
        if not len(indices):
            continue
        weight = float(mixture.weights[indices].sum())
        conditional_weights = mixture.weights[indices] / weight
        mean = conditional_weights @ mixture.means[indices]
        centered = mixture.means[indices] - mean
        covariance = np.einsum("k,kij->ij", conditional_weights, mixture.covariances[indices])
        covariance += np.einsum("k,ki,kj->ij", conditional_weights, centered, centered)
        weights.append(weight)
        means.append(mean)
        covariances.append(covariance)
        for i in indices:
            total_cost += mixture.weights[i] * gaussian_w2_squared(mixture.means[i], mixture.covariances[i], mean, covariance)
    return GaussianMixture(weights, means, covariances), float(np.sqrt(total_cost))


def _eigendecomposition(covariance):
    diagonal = np.diag(covariance)
    positive = diagonal[diagonal > 0]
    # LAPACK's ordering inside repeated eigenspaces affects which tied axis a
    # small product budget selects. Preserve that historical tie convention.
    if (np.count_nonzero(covariance) == np.count_nonzero(diagonal)
            and len(np.unique(positive)) == len(positive)):
        eigenvalues, eigenvectors = diagonal, np.eye(len(diagonal))
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    return np.maximum(eigenvalues[order], 0), eigenvectors[:, order]


def _retained_rank(eigenvalues, tolerance, mode):
    if mode == "absolute":
        allowed = tolerance ** 2
    elif mode == "relative":
        if tolerance > 1:
            raise ValueError("relative rank_tolerance must be in [0,1]")
        allowed = tolerance * eigenvalues.sum()
    else:
        raise ValueError("rank_tolerance_mode must be absolute or relative")
    tails = np.concatenate((np.cumsum(eigenvalues[::-1])[::-1], [0.0]))
    return int(np.flatnonzero(tails <= allowed)[0])


@dataclass
class SignatureResult:
    weights: np.ndarray
    points: np.ndarray
    rank_error: float
    signature_error: float
    retained_ranks: list
    original_ranks: list
    grid_sizes: list
    signature_counts: list


def _validate_signature_options(rank_tolerance, signature_budget, points_per_axis,
                                rank_tolerance_mode, max_signature_points):
    if not np.isfinite(rank_tolerance) or rank_tolerance < 0:
        raise ValueError("rank_tolerance must be finite and nonnegative")
    if rank_tolerance_mode not in ("absolute", "relative"):
        raise ValueError("rank_tolerance_mode must be absolute or relative")
    if rank_tolerance_mode == "relative" and rank_tolerance > 1:
        raise ValueError("relative rank_tolerance must be in [0,1]")
    if not isinstance(max_signature_points, (int, np.integer)) or max_signature_points < 1:
        raise ValueError("max_signature_points must be a positive integer")
    if points_per_axis is not None and (not isinstance(points_per_axis, (int, np.integer)) or points_per_axis < 1):
        raise ValueError("points_per_axis must be a positive integer")
    if points_per_axis is None and (not isinstance(signature_budget, (int, np.integer)) or not 1 <= signature_budget <= 4096):
        raise ValueError("signature_budget must be an integer in [1,4096]")


def signature_mixture(mixture, rank_tolerance=0.0, signature_budget=16,
                      points_per_axis=None, rank_tolerance_mode="absolute",
                      max_signature_points=100000):
    """Truncate component eigen-tails, then apply separable Gaussian grids."""
    _validate_signature_options(rank_tolerance, signature_budget, points_per_axis,
                                rank_tolerance_mode, max_signature_points)
    weights, points, ranks, original_ranks, grids, counts = [], [], [], [], [], []
    rank_squared = 0.0
    signature_squared = 0.0
    for component_weight, mean, covariance in zip(mixture.weights, mixture.means, mixture.covariances):
        values, vectors = _eigendecomposition(covariance)
        rank = _retained_rank(values, rank_tolerance, rank_tolerance_mode)
        retained = values[:rank]
        grid = allocate_grid(retained, signature_budget) if points_per_axis is None else (int(points_per_axis),) * rank
        count = prod(grid)
        if count > max_signature_points:
            raise ValueError(f"component requires {count} signature points, exceeding max_signature_points={max_signature_points}; increase cap or reduce grid")
        quantizers = [standard_normal_quantizer(n) for n in grid]
        rank_squared += component_weight * values[rank:].sum()
        signature_squared += component_weight * sum(value * q.distortion for value, q in zip(retained, quantizers))
        transform = vectors[:, :rank] * np.sqrt(retained)
        for indices in product(*(range(n) for n in grid)):
            standardized = np.array([q.nodes[i] for q, i in zip(quantizers, indices)])
            point_weight = component_weight * prod(q.probabilities[i] for q, i in zip(quantizers, indices))
            weights.append(point_weight)
            points.append(mean + transform @ standardized)
        ranks.append(rank)
        original_ranks.append(int(np.sum(values > 0)))
        grids.append(list(grid))
        counts.append(count)
    weights = np.asarray(weights)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise FloatingPointError("product signature probabilities underflowed; reduce dimension or grid size")
    weights /= weights.sum()
    return SignatureResult(weights, np.asarray(points), float(np.sqrt(rank_squared)),
                           float(np.sqrt(signature_squared)), ranks, original_ranks, grids, counts)


@dataclass
class LayerDiagnostics:
    layer_index: int
    input_components: int
    compressed_components: int
    output_components: int
    compression_error: float
    rank_error: float
    signature_error: float
    local_error: float
    additive_local_error: float
    lipschitz: Optional[float]
    error_bound: float
    additive_error_bound: float
    retained_ranks: list
    original_ranks: list
    grid_sizes: list
    signature_counts: list


@dataclass
class ApproximationResult:
    mixture: GaussianMixture
    diagnostics: list
    error_bound: float
    additive_error_bound: float
    n_inputs: int
    output_width: int

    def meets_target(self, target_error):
        """Whether the computed sharp bound certifies a requested tolerance."""
        if not np.isfinite(target_error) or target_error < 0:
            raise ValueError("target_error must be finite and nonnegative")
        return self.error_bound <= target_error


def _validate_network(layers, inputs):
    if not layers:
        raise ValueError("network must have at least one layer")
    x = np.asarray(inputs, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != layers[0].in_features or not np.isfinite(x).all():
        raise ValueError("inputs must be finite with shape [n_points,first_layer.in_features]")
    for previous, following in zip(layers[:-1], layers[1:]):
        if previous.out_features != following.in_features:
            raise ValueError("adjacent layer dimensions do not match")
    return x


def approximate_network(layers, inputs, rank_tolerance=0.0, signature_budget=16,
                        points_per_axis=None, max_components=32,
                        rank_tolerance_mode="absolute", max_signature_points=100000,
                        target_error=None, compute_initial_lipschitz=True):
    """Approximate a finite-input SNN and propagate analytic W2 bounds.

    ``max_components`` caps the mixture entering each signature. The resulting
    affine mixture has up to max_components * signature_budget components.
    The final output is not compressed again. Setting rank_tolerance=0 yields
    the same compression/signature baseline without a rank-tail allowance.
    If target_error is supplied, raise explicitly when the achieved bound
    exceeds it. This does not imply the actual approximation error exceeds it.

    The deterministic input is passed through the first affine layer exactly;
    no input-sized zero covariance or eigendecomposition is constructed.
    ``compute_initial_lipschitz=False`` skips the unused first-layer constant
    and records it as ``None``; the first-layer approximation error is zero.
    """
    if target_error is not None and (not np.isfinite(target_error) or target_error < 0):
        raise ValueError("target_error must be finite and nonnegative")
    layers = list(layers)
    x = _validate_network(layers, inputs)
    _validate_signature_options(rank_tolerance, signature_budget, points_per_axis,
                                rank_tolerance_mode, max_signature_points)
    if not isinstance(max_components, (int, np.integer)) or max_components < 1:
        raise ValueError("max_components must be a positive integer")
    n_inputs = len(x)
    mean, covariance = layers[0].conditional(x)
    mixture = GaussianMixture([1.0], [mean], [covariance])
    initial_lipschitz = layers[0].lipschitz if compute_initial_lipschitz else None
    diagnostics = [LayerDiagnostics(
        0, 1, 1, 1, 0.0, 0.0, 0.0, 0.0, 0.0, initial_lipschitz,
        0.0, 0.0, [0], [0], [[]], [1])]
    bound = additive_bound = 0.0
    for layer_index, layer in enumerate(layers[1:], start=1):
        input_components = mixture.n_components
        compressed, compression_error = compress_mixture(mixture, max_components)
        signature = signature_mixture(compressed, rank_tolerance, signature_budget,
                                      points_per_axis, rank_tolerance_mode, max_signature_points)
        means, covariances = [], []
        for point in signature.points:
            mean, covariance = layer.conditional(point.reshape(n_inputs, layer.in_features))
            means.append(mean)
            covariances.append(covariance)
        mixture = GaussianMixture(signature.weights, means, covariances)
        local = compression_error + np.hypot(signature.rank_error, signature.signature_error)
        additive_local = compression_error + signature.rank_error + signature.signature_error
        lipschitz = layer.lipschitz
        bound = lipschitz * (bound + local)
        additive_bound = lipschitz * (additive_bound + additive_local)
        diagnostics.append(LayerDiagnostics(
            layer_index, input_components, compressed.n_components, mixture.n_components,
            compression_error, signature.rank_error, signature.signature_error, float(local),
            float(additive_local), lipschitz, float(bound), float(additive_bound),
            signature.retained_ranks, signature.original_ranks, signature.grid_sizes,
            signature.signature_counts))
    result = ApproximationResult(mixture, diagnostics, float(bound), float(additive_bound), n_inputs, layers[-1].out_features)
    if target_error is not None and not result.meets_target(target_error):
        raise ValueError(f"target_error={target_error:g} is not certified: achieved analytic upper bound is {bound:.12g}; increase approximation budgets or relax target_error")
    return result


def sample_network(layers, inputs, n_samples, rng=0):
    """Independent network draws, sharing each layer's W,b across input points."""
    layers = list(layers)
    x = _validate_network(layers, inputs)
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer")
    rng = _rng(rng)
    values = np.broadcast_to(x, (n_samples,) + x.shape).copy()
    for layer in layers:
        parameter_mean = np.concatenate((layer.weight_mean.ravel(), layer.bias_mean))
        standardized = rng.standard_normal((n_samples, parameter_mean.size))
        if layer.parameter_covariance is None:
            deviations = np.sqrt(np.concatenate((layer.weight_variance.ravel(), layer.bias_variance)))
            parameters = parameter_mean + standardized * deviations
        else:
            parameters = parameter_mean + standardized @ _sqrt_psd(layer.parameter_covariance).T
        weights = parameters[:, :layer.weight_mean.size].reshape(n_samples, layer.out_features, layer.in_features)
        biases = parameters[:, layer.weight_mean.size:]
        values = np.einsum("soi,spi->spo", weights, layer.activate(values)) + biases[:, None, :]
    return values
