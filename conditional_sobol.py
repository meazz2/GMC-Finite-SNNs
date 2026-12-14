"""Scrambled-Sobol hidden draws with an exact conditional final Gaussian layer.

This pointwise approximation samples hidden layers by local reparameterization.
It never projects a hidden law onto a Gaussian: each hidden state has its own
conditional Gaussian transition. The final affine layer is integrated out and
retained as an equal-weight Gaussian mixture, including singular components.

For an ideal hidden draw H and square-integrable test function f, write
g(H) = E[f(Y) | H]. Independent hidden draws give the unbiased estimator
mean_s g(H_s), whose variance Var(g(H))/n <= Var(f(Y))/n follows from the law
of total variance. This comparison is with n independent, fully sampled network
outputs. It applies when the conditional integral g is evaluated exactly;
sampling a softmax integral from the returned mixture adds integration noise.

Ideal randomized quadrature points with individually uniform marginals also
give unbiased integrals, without requiring independence between points. That
fact does not imply a universal variance advantage for scrambled Sobol over
IID sampling. The implementation uses a finite-bit LMS scramble plus digital
shift, and clips inverse-normal endpoints. It consequently does not claim exact
continuous-law unbiasedness in floating point, a universal RQMC improvement, or
a certified Wasserstein error. Different seeds give independent pseudorandom
scrambles; separate calls are pointwise approximations, not joint function paths.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .distributions import GaussianAffine, GaussianMixture, _psd, _sqrt_psd, _validate_network


_SOBOL_BITS = 52
_MAX_COMPONENTS = 2 ** 20


@dataclass(frozen=True)
class RBSobolDiagnostics:
    method: str
    seed: int
    requested_components: int
    realized_components: int
    sobol_dimension: int
    sobol_draw_count: int
    standard_normal_count: int
    hidden_layers: int
    hidden_widths: tuple
    sobol_bits: int
    clipped_lower_endpoints: int
    clipped_upper_endpoints: int
    exact_single_affine_layer: bool
    first_layer_full_covariance: bool
    first_layer_covariance_adjustment_frobenius: float
    final_layer_integrated: bool = True
    finite_precision_unbiasedness_claim: bool = False
    endpoint_clipping_can_bias_integrals: bool = True
    certified_wasserstein_error: bool = False


@dataclass
class RBSobolResult:
    mixture: GaussianMixture
    sample_nodes: np.ndarray
    diagnostics: RBSobolDiagnostics
    error_bound: None = None
    bound_estimate: None = None
    n_inputs: int = 1
    output_width: int = 0


def _validate_layers(layers):
    """Recheck mutable GaussianAffine arrays before numerical propagation."""
    for index, layer in enumerate(layers):
        if not isinstance(layer, GaussianAffine):
            raise TypeError("layers must contain GaussianAffine objects")
        if layer.activation not in ("identity", "relu"):
            raise ValueError("rb_sobol supports only identity and relu activations")
        weights = np.asarray(layer.weight_mean)
        biases = np.asarray(layer.bias_mean)
        if np.iscomplexobj(weights) or np.iscomplexobj(biases):
            raise ValueError("parameter means must be real")
        if (weights.ndim != 2 or min(weights.shape) < 1
                or biases.shape != (weights.shape[0],)):
            raise ValueError(f"layer {index} parameter mean shapes are invalid")
        if not np.isfinite(weights).all() or not np.isfinite(biases).all():
            raise ValueError(f"layer {index} parameter means must be finite")
        if layer.parameter_covariance is not None:
            if index != 0:
                raise ValueError("rb_sobol requires independent parameter entries "
                                 "after the first affine; later full "
                                 "parameter_covariance is unsupported")
            size = weights.size + biases.size
            if np.iscomplexobj(layer.parameter_covariance):
                raise ValueError("parameter_covariance must be real")
            if layer.weight_variance is not None or layer.bias_variance is not None:
                raise ValueError("cannot mix full covariance and diagonal variances")
            if np.shape(layer.parameter_covariance) != (size, size):
                raise ValueError("first layer parameter_covariance shape is invalid")
            _psd(layer.parameter_covariance, "first layer parameter_covariance")
            continue
        weight_variance = np.asarray(layer.weight_variance)
        bias_variance = np.asarray(layer.bias_variance)
        if np.iscomplexobj(weight_variance) or np.iscomplexobj(bias_variance):
            raise ValueError("variances must be real")
        if (weight_variance.shape != weights.shape
                or bias_variance.shape != biases.shape):
            raise ValueError(f"layer {index} variance shapes are invalid")
        if (not np.isfinite(weight_variance).all()
                or not np.isfinite(bias_variance).all()
                or np.any(weight_variance < 0) or np.any(bias_variance < 0)):
            raise ValueError(f"layer {index} variances must be finite and nonnegative")


def _normal_nodes(dimension, count, seed):
    """Return finite inverse-normal Sobol nodes and explicit endpoint counts."""
    sampler = qmc.Sobol(dimension, scramble=True, bits=_SOBOL_BITS, seed=seed)
    uniforms = sampler.random_base2(count.bit_length() - 1)
    if (uniforms.shape != (count, dimension) or not np.isfinite(uniforms).all()
            or np.any(uniforms < 0) or np.any(uniforms > 1)):
        raise FloatingPointError("Sobol sampler returned invalid uniform nodes")
    lower_count = int(np.count_nonzero(uniforms == 0))
    upper_count = int(np.count_nonzero(uniforms == 1))
    # A zero in the finite digital grid is replaced by its half-cell value.
    # The upper guard also makes injected/rounded unit endpoints finite.
    lower = 2.0 ** (-_SOBOL_BITS - 1)
    uniforms = np.clip(uniforms, lower, 1.0 - lower)
    normals = ndtri(uniforms)
    if not np.isfinite(normals).all():
        raise FloatingPointError("inverse-normal Sobol nodes must be finite")
    return normals, lower_count, upper_count


def _conditional_parameters(layer, activated_nodes):
    """Exact pointwise conditional means/diagonal variances; nodes are activated."""
    with np.errstate(over="ignore", invalid="ignore"):
        means = activated_nodes @ layer.weight_mean.T + layer.bias_mean
        variances = activated_nodes ** 2 @ layer.weight_variance.T + layer.bias_variance
    if not np.isfinite(means).all() or not np.isfinite(variances).all():
        raise FloatingPointError("conditional affine means or variances overflowed")
    if np.any(variances < 0):
        raise FloatingPointError("conditional affine variance became negative")
    return means, variances


def approximate_rb_sobol(layers, inputs, n_components=256, seed=0):
    """Approximate one input's network law with a conditional Gaussian mixture.

    ``n_components`` must be a positive power of two, at most 2**20. The Sobol
    dimension is the sum of hidden output widths (excluding the final affine
    output) and must not exceed SciPy's direction-number limit. Each hidden
    neuron consumes one normal coordinate, including deterministic neurons, so
    coordinate allocation is independent of data-dependent zero variances.

    Layers must be independent. After the first affine, all weight and bias
    entries must be independent Gaussian parameters. Full first-layer parameter
    covariance is supported because the input is deterministic: its exact
    conditional Gaussian is sampled using a symmetric PSD square root. Later
    full ``parameter_covariance`` representations are explicitly unsupported.
    ``sample_nodes`` contains the final affine
    layer's *already activated* inputs, with shape [components, final in-width].
    The final affine map must therefore not activate these nodes a second time.

    A network with only one affine layer is returned exactly as one Gaussian,
    regardless of the requested component count, without drawing Sobol points.
    A multi-layer network retains all requested components; duplicate or singular
    components are not fitted, clustered, compressed, or smoothed.
    """
    if (not isinstance(n_components, (int, np.integer))
            or isinstance(n_components, (bool, np.bool_))
            or n_components < 1 or n_components > _MAX_COMPONENTS
            or int(n_components) & (int(n_components) - 1)):
        raise ValueError("n_components must be a power of two in [1,2**20]")
    if (not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.bool_)) or seed < 0 or seed >= 2 ** 32):
        raise ValueError("seed must be an integer in [0,2**32)")
    count, seed = int(n_components), int(seed)
    layers = list(layers)
    _validate_layers(layers)
    if np.iscomplexobj(inputs):
        raise ValueError("inputs must be real")
    values = _validate_network(layers, inputs)
    if values.shape[0] != 1:
        raise ValueError("rb_sobol supports exactly one input per call")
    widths = tuple(int(layer.out_features) for layer in layers[:-1])
    dimension = sum(widths)
    if dimension > qmc.Sobol.MAXDIM:
        raise ValueError(f"hidden Sobol dimension exceeds {qmc.Sobol.MAXDIM}")
    lower_count = upper_count = 0
    first_adjustment = 0.0
    if dimension:
        normals, lower_count, upper_count = _normal_nodes(dimension, count, seed)
        offset = 0
        for index, layer in enumerate(layers[:-1]):
            end = offset + layer.out_features
            if index == 0 and layer.parameter_covariance is not None:
                means, covariance = layer.conditional(values)
                repaired = _psd(covariance, "first conditional covariance")
                first_adjustment = float(np.linalg.norm(repaired - covariance, ord="fro"))
                with np.errstate(over="ignore", invalid="ignore"):
                    values = means + normals[:, offset:end] @ _sqrt_psd(repaired).T
            else:
                nodes = layer.activate(values)
                means, variances = _conditional_parameters(layer, nodes)
                with np.errstate(over="ignore", invalid="ignore"):
                    values = means + np.sqrt(variances) * normals[:, offset:end]
            if not np.isfinite(values).all():
                raise FloatingPointError("hidden sampled states must be finite")
            offset = end
    sample_nodes = layers[-1].activate(values)
    output_width = layers[-1].out_features
    if not dimension and layers[0].parameter_covariance is not None:
        means, covariance = layers[0].conditional(values)
        repaired = _psd(covariance, "first conditional covariance")
        first_adjustment = float(np.linalg.norm(repaired - covariance, ord="fro"))
        means, covariances = means[None, :], repaired[None, :, :]
    else:
        means, variances = _conditional_parameters(layers[-1], sample_nodes)
        covariances = np.zeros((means.shape[0], output_width, output_width))
        diagonal = np.arange(output_width)
        covariances[:, diagonal, diagonal] = variances
    realized = means.shape[0]
    mixture = GaussianMixture(np.full(realized, 1.0 / realized), means, covariances)
    diagnostics = RBSobolDiagnostics(
        method="rao_blackwellized_scrambled_sobol", seed=seed,
        requested_components=count, realized_components=realized,
        sobol_dimension=dimension, sobol_draw_count=count if dimension else 0,
        standard_normal_count=count * dimension, hidden_layers=len(widths),
        hidden_widths=widths, sobol_bits=_SOBOL_BITS,
        clipped_lower_endpoints=lower_count, clipped_upper_endpoints=upper_count,
        exact_single_affine_layer=not bool(dimension),
        first_layer_full_covariance=layers[0].parameter_covariance is not None,
        first_layer_covariance_adjustment_frobenius=first_adjustment)
    return RBSobolResult(mixture, sample_nodes.copy(), diagnostics,
                         output_width=output_width)
