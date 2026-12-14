"""Additional exact-moment theory diagnostics for the full research paper.

These routines are postprocessing tools, separate from the frozen propagation
implementation and all primary runtime comparisons. Numerical values are bound
estimates, not verified quadrature/roundoff certificates.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .distributions import gaussian_w2_squared
from .moments import affine_gaussian_moments, relu_gaussian_moments


def _covariance(value, name):
    value = np.asarray(value, float)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or not len(value):
        raise ValueError(f"{name} must be a nonempty square matrix")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    scale = max(1.0, np.linalg.norm(value, ord=2))
    if not np.allclose(value, value.T, atol=1e-10*scale, rtol=0):
        raise ValueError(f"{name} must be symmetric")
    sym = (value + value.T)/2
    vals, vecs = np.linalg.eigh(sym)
    if vals[0] < -1e-9*scale:
        raise ValueError(f"{name} must be positive semidefinite")
    repaired = (vecs*np.maximum(vals, 0)) @ vecs.T if vals[0] < 0 else sym
    return repaired, float(np.linalg.norm(repaired-value, ord='fro'))


@dataclass
class RefinedClosureEstimate:
    simple_squared_estimate: float
    refined_squared_estimate: float
    simple_estimate: float
    refined_estimate: float
    residual_trace: float
    bures_squared_estimate: float
    bures_range_adjustment: float
    linear_psd_adjustment_frobenius: float
    residual_psd_adjustment_frobenius: float
    certified: bool = False


def refined_closure_estimate(linear_covariance, residual_covariance):
    """Evaluate tr(R)+d_B²(K,K+R), with singular positive-semidefinite inputs.

    The theorem assumes Y=G0+e, G0 Gaussian, E[e]=0 and Cov(e,G0)=0,
    K=Cov(G0), R=Cov(e). PSD inputs alone do not establish those assumptions.
    Values outside the exact Bures range [0,tr(R)] due to floating-point error
    are clipped and their adjustment is exposed; no verified certificate results.
    """
    k, k_adjustment = _covariance(linear_covariance, 'linear_covariance')
    r, r_adjustment = _covariance(residual_covariance, 'residual_covariance')
    if k.shape != r.shape:
        raise ValueError("linear and residual covariance dimensions must match")
    residual_trace = float(np.trace(r))
    if residual_trace == 0:
        raw_bures = 0.0
    else:
        zero = np.zeros(len(k))
        raw_bures = gaussian_w2_squared(zero, k, zero, k+r)
    bures = float(np.clip(raw_bures, 0, residual_trace))
    refined = residual_trace+bures
    simple = 2*residual_trace
    return RefinedClosureEstimate(simple, refined, float(np.sqrt(simple)),
        float(np.sqrt(refined)), residual_trace, bures, abs(bures-raw_bures),
        k_adjustment, r_adjustment)


@dataclass
class LayerClosureEstimates:
    mean: np.ndarray
    covariance: np.ndarray
    linear_covariance: np.ndarray
    residual_covariance: np.ndarray
    activated_mean: np.ndarray
    activated_covariance: np.ndarray
    estimates: RefinedClosureEstimate
    moment_decomposition_error_frobenius: float
    activation_diagnostics: object


def layer_closure_estimates(layer, mean, covariance, **quadrature_options):
    """Recompute one layer's moment decomposition and Bures-refined estimate.

    K is formed directly, not by subtracting R from the output covariance.
    Within-layer weight-bias and cross-row correlations are supported. This
    optional diagnostic is excluded from primary construction timings.
    """
    mean = np.asarray(mean, float)
    c, _ = _covariance(covariance, 'covariance')
    if mean.shape != (layer.in_features,) or c.shape != (len(mean), len(mean)):
        raise ValueError("input moment dimensions do not match the layer")
    if not np.isfinite(mean).all():
        raise ValueError("input mean must be finite")
    if layer.activation == 'relu':
        moments = relu_gaussian_moments(mean, c, **quadrature_options)
        u, s = moments.mean, moments.covariance
        sd = np.sqrt(np.maximum(0, np.diag(c)))
        a = np.divide(mean, sd, out=np.zeros_like(mean), where=sd>0)
        d = np.where(sd>0, ndtr(a), (mean>0).astype(float))
        diag = moments.diagnostics
    elif layer.activation == 'identity':
        u, s, d, diag = mean, c, np.ones(len(mean)), None
    else:
        raise ValueError("Only identity and relu are supported")
    m = layer.weight_mean
    q, width = m.shape
    linear = m @ (d[:,None]*c*d[None,:]) @ m.T
    residual = m @ (s-d[:,None]*c*d[None,:]) @ m.T
    if layer.parameter_covariance is None:
        linear += np.diag(layer.weight_variance @ (u*u)+layer.bias_variance)
        residual += np.diag(layer.weight_variance @ np.diag(s))
    else:
        size = q*width
        mapping = np.zeros((q, size+q))
        for output in range(q):
            mapping[output, output*width:(output+1)*width] = u
            mapping[output, size+output] = 1
        linear += mapping @ layer.parameter_covariance @ mapping.T
        gamma = layer.parameter_covariance[:size,:size].reshape(q,width,q,width)
        residual += np.einsum('oipj,ij->op', gamma, s)
    next_mean, next_covariance = affine_gaussian_moments(layer, u, s)
    estimates = refined_closure_estimate(linear, residual)
    discrepancy = float(np.linalg.norm(next_covariance-linear-residual, ord='fro'))
    return LayerClosureEstimates(next_mean, next_covariance, linear, residual, u, s,
                                estimates, discrepancy, diag)


def scalar_relu_gaussian_w2_squared(mean, variance):
    """Exact-formula W2² from scalar ReLU(N(mean,variance)) to its moment Gaussian.

    Values are evaluated in floating point. The proof uses the monotone coupling
    of the common standard normal and gives 2*v-2*sd*Phi(mean/sd)*sqrt(v).
    """
    if not np.isfinite(mean) or not np.isfinite(variance) or variance < 0:
        raise ValueError("mean and nonnegative variance must be finite")
    if variance == 0:
        return 0.0
    moments = relu_gaussian_moments(np.array([mean]), np.array([[variance]]))
    v = moments.covariance[0,0]
    first_chaos = np.sqrt(variance)*ndtr(mean/np.sqrt(variance))
    return float(max(0, 2*v-2*first_chaos*np.sqrt(v)))
