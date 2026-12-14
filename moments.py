"""Correlation-preserving Gaussian assumed-density propagation for SNNs.

Each nonlinear layer computes the full mean and covariance of a rectified
Gaussian, then propagates those moments through the independent random affine
map.  A single Gaussian with those moments is used at the next layer.  That
Gaussian closure is an approximation: these moment identities do not make the
network output Gaussian.  An ideal-moment closure bound is evaluated separately;
it is not a certificate for the numerically integrated output distribution.

Bivariate ReLU covariances use a one-dimensional Price-theorem integral, with
deterministic Gauss-Legendre quadrature.  Successive-order differences estimate
numerical integration accuracy; they are not rigorous quadrature error bounds.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from .distributions import GaussianMixture, _psd, _validate_network


@lru_cache(maxsize=12)
def _legendre(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1) / 2, weights / 2


def _relu_marginals(mean, variance):
    sigma = np.sqrt(variance)
    a = np.divide(mean, sigma, out=np.zeros_like(mean), where=sigma > 0)
    probability = ndtr(a)
    density = np.exp(-a * a / 2) / np.sqrt(2 * np.pi)
    ratio = np.divide(density, probability, out=np.zeros_like(density), where=probability > 0)
    positive_mean = np.maximum(0.0, mean + sigma * ratio)
    positive_variance = variance * np.maximum(0.0, 1 - a * ratio - ratio ** 2)
    activated_mean = probability * positive_mean
    # Conditioning on the positive half-line avoids subtracting two O(mu^2)
    # quantities when the variance is much smaller than the squared mean.
    activated_variance = (probability * positive_variance
        + probability * (1 - probability) * positive_mean ** 2)
    activated_mean = np.where(sigma > 0, activated_mean, np.maximum(mean, 0))
    activated_variance = np.where(sigma > 0, activated_variance, 0.0)
    return activated_mean, activated_variance, a, probability


def _price_integral(a, b, rho, order):
    """Normalized covariance, using t=sin(theta) to regularize endpoints."""
    nodes, weights = _legendre(order)
    result = np.empty_like(rho)
    # Bounded working memory also supports substantially wider hidden layers.
    for first in range(0, len(rho), 2048):
        last = min(first + 2048, len(rho))
        angle = np.arcsin(rho[first:last])
        sine = np.sin(angle[:, None] * nodes)
        aa, bb = a[first:last, None], b[first:last, None]
        # Algebraically equivalent to (a^2-2tab+b^2)/(2(1-t^2)),
        # without catastrophic cancellation when t approaches +/-1.
        exponent = -0.25 * ((aa - bb) ** 2 / (1 - sine)
                           + (aa + bb) ** 2 / (1 + sine))
        integrand = (rho[first:last, None] - sine) * np.exp(exponent) / (2 * np.pi)
        result[first:last] = (rho[first:last] * ndtr(a[first:last]) * ndtr(b[first:last])
                             + angle * (integrand @ weights))
    return result


def _repair_psd(covariance):
    symmetric = (covariance + covariance.T) / 2
    if np.array_equal(symmetric, np.diag(np.diag(symmetric))):
        minimum = float(np.min(np.diag(symmetric)))
        if minimum >= 0:
            return symmetric, minimum, 0.0
    values, vectors = np.linalg.eigh(symmetric)
    minimum = float(values[0])
    if minimum >= 0:
        return symmetric, minimum, 0.0
    repaired = (vectors * np.maximum(values, 0.0)) @ vectors.T
    return repaired, minimum, float(np.linalg.norm(repaired - symmetric, ord="fro"))


@dataclass
class GaussianMomentDiagnostics:
    integration_order: int
    integrated_pairs: int
    unconverged_pairs: int
    estimated_max_absolute_integration_difference: float
    input_psd_adjustment_frobenius: float
    minimum_eigenvalue_before_output_repair: float
    output_psd_adjustment_frobenius: float


@dataclass
class GaussianMoments:
    mean: np.ndarray
    covariance: np.ndarray
    diagnostics: GaussianMomentDiagnostics


def relu_gaussian_moments(mean, covariance, quadrature_order=16,
                          max_quadrature_order=128, quadrature_atol=1e-10,
                          quadrature_rtol=1e-8):
    """Full moments of coordinatewise ReLU of a possibly singular Gaussian.

    For standard deviations si,sj, standardized means a,b and correlation r,
    Cov(ReLU Xi,ReLU Xj)/(si*sj) equals
    r*Phi(a)*Phi(b) + integral_0^r (r-t)*phi_2(a,b;t) dt.
    Both negative correlations and perfect correlations are supported.
    """
    mean = np.asarray(mean, float)
    original_covariance = np.asarray(covariance, float)
    if mean.ndim != 1 or not len(mean) or not np.isfinite(mean).all():
        raise ValueError("mean must be a finite nonempty vector")
    if original_covariance.shape != (len(mean), len(mean)):
        raise ValueError("covariance shape must match mean")
    for name, value in (("quadrature_order", quadrature_order),
                        ("max_quadrature_order", max_quadrature_order)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or not 2 <= value <= 1024:
            raise ValueError(f"{name} must be an integer in [2,1024]")
    if max_quadrature_order < 2 * quadrature_order:
        raise ValueError("max_quadrature_order must allow at least two successive orders")
    if (not np.isfinite(quadrature_atol) or not np.isfinite(quadrature_rtol)
            or quadrature_atol < 0 or quadrature_rtol < 0):
        raise ValueError("quadrature tolerances must be finite and nonnegative")
    covariance = _psd(original_covariance)
    input_adjustment = float(np.linalg.norm(covariance - original_covariance, ord="fro"))
    variance = np.maximum(0.0, np.diag(covariance))
    sigma = np.sqrt(variance)
    activated_mean, activated_variance, standardized, _ = _relu_marginals(mean, variance)
    output_covariance = np.diag(activated_variance)
    first, second = np.triu_indices(len(mean), k=1)
    scale = sigma[first] * sigma[second]
    nonzero = (scale > 0) & (covariance[first, second] != 0)
    first, second, scale = first[nonzero], second[nonzero], scale[nonzero]
    count = len(first)
    max_difference = 0.0
    used_order = 0
    remaining_count = 0
    if count:
        rho = np.clip(covariance[first, second] / scale, -1, 1)
        a, b = standardized[first], standardized[second]
        previous = _price_integral(a, b, rho, quadrature_order) * scale
        estimates = previous.copy()
        pending = np.arange(count)
        latest_difference = np.zeros(count)
        order = quadrature_order
        comparison_scale = np.sqrt(activated_variance[first] * activated_variance[second])
        while len(pending) and order < max_quadrature_order:
            order = min(2 * order, max_quadrature_order)
            current = _price_integral(a[pending], b[pending], rho[pending], order) * scale[pending]
            difference = np.abs(current - estimates[pending])
            latest_difference[pending] = difference
            estimates[pending] = current
            tolerance = quadrature_atol + quadrature_rtol * comparison_scale[pending]
            pending = pending[difference > tolerance]
        used_order = order
        remaining_count = len(pending)
        max_difference = float(np.max(latest_difference, initial=0.0))
        output_covariance[first, second] = estimates
        output_covariance[second, first] = estimates
    output_covariance, minimum_eigenvalue, output_adjustment = _repair_psd(output_covariance)
    diagnostic = GaussianMomentDiagnostics(used_order, count, remaining_count,
        max_difference, input_adjustment, minimum_eigenvalue, output_adjustment)
    return GaussianMoments(activated_mean, output_covariance, diagnostic)


def affine_gaussian_moments(layer, mean, covariance):
    """Exact first two affine moments, for any independent input distribution.

    ``mean`` and ``covariance`` describe the already-activated input.  They need
    not be Gaussian.  A full joint Gaussian parameter covariance is supported,
    including cross-row and weight-bias correlations within the layer.
    """
    mean, covariance = np.asarray(mean, float), np.asarray(covariance, float)
    if mean.shape != (layer.in_features,) or covariance.shape != (len(mean), len(mean)):
        raise ValueError("input moment dimensions do not match the affine layer")
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError("input moments must be finite")
    covariance = _psd(covariance)
    output_mean = layer.weight_mean @ mean + layer.bias_mean
    output_covariance = layer.weight_mean @ covariance @ layer.weight_mean.T
    if layer.parameter_covariance is None:
        noise_variance = (layer.weight_variance @ (np.diag(covariance) + mean ** 2)
                          + layer.bias_variance)
        output_covariance += np.diag(noise_variance)
    else:
        q, d = layer.out_features, layer.in_features
        count = q * d
        law = layer.parameter_covariance
        second_moment = covariance + np.outer(mean, mean)
        blocks = law[:count, :count].reshape(q, d, q, d)
        output_covariance += np.einsum("oipj,ij->op", blocks, second_moment, optimize=True)
        weight_bias = np.einsum("oip,i->op", law[:count, count:].reshape(q, d, q), mean)
        output_covariance += weight_bias + weight_bias.T + law[count:, count:]
    return output_mean, (output_covariance + output_covariance.T) / 2


@dataclass
class GaussianPropagationLayerDiagnostics:
    layer_index: int
    activation: str
    gaussian_closure: bool
    activation_moments: GaussianMomentDiagnostics | None
    affine_psd_adjustment_frobenius: float
    local_closure_bound_estimate: float
    bound_estimate: float
    lipschitz: float | None
    closure_residual_trace: float
    closure_residual_psd_adjustment_frobenius: float
    output_components: int = 1


@dataclass
class GaussianMomentResult:
    mixture: GaussianMixture
    diagnostics: list
    error_bound: None
    bound_estimate: float
    n_inputs: int
    output_width: int


def approximate_gaussian_moments(layers, inputs, quadrature_order=16,
                                 max_quadrature_order=128, quadrature_atol=1e-10,
                                 quadrature_rtol=1e-8):
    """Single-input Gaussian moment closure with full covariance propagation.

    The first affine law is exact.  Subsequent activation moments are exact
    formulas (numerically integrated for pairs) for the assumed Gaussian input.
    Matching the affine output to a Gaussian introduces the closure error.
    There are no signature points, rank truncations, fitted samples, or mixture
    compressions.  ``error_bound`` is None: successive quadrature orders do not
    certify numerical error.  ``bound_estimate`` evaluates the ideal-moment
    theorem B_next <= L*B + sqrt(2*trace(R)), where
    R=M*(S-D*C*D)*M.T + E[deltaW*S*deltaW.T], S=Cov(activation(Z)),
    D=diag(E[activation'(Z)]).  A certificate for the computed output would
    additionally require verified moment-integration and arithmetic errors.
    """
    layers = list(layers)
    x = _validate_network(layers, inputs)
    if len(x) != 1:
        raise ValueError("Gaussian moment propagation currently supports one input only")
    if any(layer.activation not in ("identity", "relu") for layer in layers):
        raise ValueError("Gaussian moment propagation supports identity and relu only")
    # Validate integration options even if the network has no ReLU layer.
    relu_gaussian_moments(np.array([0.0]), np.zeros((1, 1)), quadrature_order,
                          max_quadrature_order, quadrature_atol, quadrature_rtol)
    mean, covariance = layers[0].conditional(x)
    diagnostics = [GaussianPropagationLayerDiagnostics(
        0, layers[0].activation, False, None, 0.0, 0.0, 0.0, None, 0.0, 0.0)]
    bound_estimate = 0.0
    for index, layer in enumerate(layers[1:], start=1):
        activation_diagnostics = None
        pre_activation_covariance = covariance
        derivative_mean = np.ones(len(mean))
        if layer.activation == "relu":
            sigma = np.sqrt(np.maximum(0.0, np.diag(covariance)))
            derivative_mean = np.where(sigma > 0,
                ndtr(np.divide(mean, sigma, out=np.zeros_like(mean), where=sigma > 0)),
                (mean > 0).astype(float))
            activated = relu_gaussian_moments(mean, covariance, quadrature_order,
                max_quadrature_order, quadrature_atol, quadrature_rtol)
            mean, covariance = activated.mean, activated.covariance
            activation_diagnostics = activated.diagnostics
        activation_residual = covariance - (derivative_mean[:, None]
            * pre_activation_covariance * derivative_mean[None, :])
        residual = layer.weight_mean @ activation_residual @ layer.weight_mean.T
        if layer.parameter_covariance is None:
            residual += np.diag(layer.weight_variance @ np.diag(covariance))
        else:
            q, d = layer.out_features, layer.in_features
            blocks = layer.parameter_covariance[:q*d, :q*d].reshape(q, d, q, d)
            residual += np.einsum("oipj,ij->op", blocks, covariance, optimize=True)
        residual, _, residual_adjustment = _repair_psd(residual)
        residual_trace = float(max(0.0, np.trace(residual)))
        local_bound_estimate = float(np.sqrt(2 * residual_trace))
        lipschitz = layer.lipschitz
        bound_estimate = lipschitz * bound_estimate + local_bound_estimate
        mean, covariance = affine_gaussian_moments(layer, mean, covariance)
        covariance, _, adjustment = _repair_psd(covariance)
        diagnostics.append(GaussianPropagationLayerDiagnostics(
            index, layer.activation, True, activation_diagnostics, adjustment,
            local_bound_estimate, float(bound_estimate), lipschitz, residual_trace,
            residual_adjustment))
    mixture = GaussianMixture([1.0], [mean], [covariance])
    return GaussianMomentResult(mixture, diagnostics, None, float(bound_estimate), 1, layers[-1].out_features)
