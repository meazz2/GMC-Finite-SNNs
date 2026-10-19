"""Fit a small output Gaussian mixture to pointwise SNN Monte Carlo samples.

This is an empirical alternative to layerwise certified approximation.  It
fits a separate distribution for each input, uses no class labels, and makes
no claim about joint function paths or a deterministic Wasserstein bound.
Raw logits are retained by default.  The optional contrast-space fit removes
only the softmax-invariant common offset, but is not a fit to the raw logit law.
"""

from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, softmax
from sklearn.mixture import GaussianMixture as SklearnGaussianMixture

from .core import GaussianMixture


def _samples(values, dimension=None):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("samples must be a finite nonempty [samples,dimension] matrix")
    if dimension is not None and values.shape[1] != dimension:
        raise ValueError("sample dimension does not match the fitted mixture")
    return values


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def logit_contrast_basis(n_classes):
    """Return a deterministic orthonormal basis of ``{z: sum(z)=0}``.

    The returned Helmert basis has shape ``[n_classes,n_classes-1]``.  For a
    row of logits z, ``z @ basis @ basis.T`` equals ``z - mean(z)`` up to
    floating-point roundoff, so it has the same softmax probabilities.
    """
    n_classes = _positive_integer(n_classes, "n_classes")
    if n_classes < 2:
        raise ValueError("contrast fitting requires at least two classes")
    basis = np.zeros((n_classes, n_classes - 1))
    for j in range(1, n_classes):
        scale = np.sqrt(j * (j + 1))
        basis[:j, j - 1] = 1 / scale
        basis[j, j - 1] = -j / scale
    return basis


def mixture_logpdf(mixture, samples):
    """Log density of a nonsingular Gaussian mixture in its own coordinates.

    This uses Cholesky solves and log-sum-exp.  Singular components are rejected
    because densities on different affine supports cannot generally be added
    as densities with respect to ordinary Lebesgue measure.  For a centered
    output fit, use ``fit.logpdf`` to evaluate its nonsingular contrast-space
    density instead of applying this function to its lifted singular mixture.
    """
    if not isinstance(mixture, GaussianMixture):
        raise TypeError("mixture must be a core GaussianMixture")
    samples = _samples(samples, mixture.dimension)
    terms = []
    for weight, mean, covariance in zip(mixture.weights, mixture.means, mixture.covariances):
        # Numerical Cholesky can accept a rounded singular lifted covariance;
        # enforce a relative spectral threshold to avoid a spurious raw density.
        eigenvalues = np.linalg.eigvalsh(covariance)
        cutoff = np.finfo(float).eps * mixture.dimension * max(float(eigenvalues[-1]), np.finfo(float).tiny)
        if eigenvalues[0] <= cutoff:
            raise ValueError("mixture_logpdf requires positive definite, numerically nonsingular covariances")
        lower = np.linalg.cholesky(covariance)
        standardized = solve_triangular(lower, (samples - mean).T, lower=True, check_finite=False)
        log_determinant = 2 * np.log(np.diag(lower)).sum()
        terms.append(np.log(weight) - 0.5 * (mixture.dimension * np.log(2 * np.pi) + log_determinant
                                            + np.square(standardized).sum(axis=0)))
    return logsumexp(np.asarray(terms), axis=0)


@dataclass
class OutputMixtureFit:
    """Fitted law plus explicit convergence and density-space diagnostics."""

    mixture: GaussianMixture
    latent_mixture: GaussianMixture
    basis: np.ndarray
    common_offset: float
    center_logits: bool
    converged: bool
    iterations: int
    fit_seconds: float
    train_mean_log_density: float
    lower_bound: float
    warnings: tuple
    n_training_samples: int
    requested_components: int
    covariance_type: str
    reg_covar: float
    tol: float
    max_iter: int
    n_init: int
    seed: int

    @property
    def density_space(self):
        return "orthonormal_logit_contrasts" if self.center_logits else "raw_logits"

    def logpdf(self, samples):
        """Evaluate density in ``density_space``; not classification likelihood.

        Samples always have the original number of logit columns.  For a
        centered fit, common shifts are ignored and the returned density is
        with respect to (C-1)-dimensional contrast-coordinate Lebesgue measure.
        Its values cannot be compared to a raw C-dimensional log density.
        """
        samples = _samples(samples, self.mixture.dimension)
        values = samples @ self.basis if self.center_logits else samples
        return mixture_logpdf(self.latent_mixture, values)

    def predictive_probabilities(self, n_samples=2000, rng=0):
        """Estimate mean softmax by fresh mixture sampling (no analytic claim)."""
        n_samples = _positive_integer(n_samples, "n_samples")
        if self.mixture.dimension < 2:
            raise ValueError("predictive probabilities require at least two logits")
        # Sampling in latent coordinates avoids a spurious numerical common
        # mode from an eigendecomposition of the lifted singular covariance.
        samples = self.latent_mixture.sample(n_samples, rng)
        if self.center_logits:
            samples = samples @ self.basis.T + self.common_offset
        return softmax(samples, axis=-1).mean(axis=0)

    def diagnostics(self):
        """JSON-serializable scalar diagnostics; arrays are available separately."""
        return {
            "converged": self.converged, "iterations": self.iterations,
            "fit_seconds": self.fit_seconds,
            "train_mean_log_density": self.train_mean_log_density,
            "lower_bound": self.lower_bound, "warnings": list(self.warnings),
            "n_training_samples": self.n_training_samples,
            "requested_components": self.requested_components,
            "actual_components": self.mixture.n_components,
            "covariance_type": self.covariance_type,
            "raw_dimension": self.mixture.dimension,
            "density_dimension": self.latent_mixture.dimension,
            "density_space": self.density_space,
            "center_logits": self.center_logits,
            "common_offset": self.common_offset,
            "reg_covar": self.reg_covar, "tol": self.tol,
            "max_iter": self.max_iter, "n_init": self.n_init, "seed": self.seed,
        }


def fit_output_mixture(samples, n_components=5, seed=0, covariance_type="full",
                       reg_covar=1e-6, tol=1e-4, max_iter=200, n_init=1,
                       center_logits=False):
    """Fit an EM Gaussian mixture to output samples, independently per input.

    Parameters
    ----------
    samples : array, shape [n_samples, n_logits]
        Training samples only.  Use independent SNN draws to assess fit quality.
        No labels are accepted or used.  There is no feature standardization.
    n_components : int
        Requested mixture size, at most the number of samples.  No component
        is silently removed; an invalid/zero-weight fitted component raises.
    covariance_type : {"full", "diag"}
        ``reg_covar`` is added to the diagonal in the fitted coordinate system.
    center_logits : bool
        False fits the full raw logit law.  True fits C-1 orthonormal contrasts,
        then lifts to C logits with the training mean common offset.  Softmax
        is invariant to this offset, but the random common-mode distribution
        and its dependence on the contrasts are not modeled.

    Notes
    -----
    The objective is regularized empirical mixture likelihood, optimized by
    scikit-learn EM with seeded k-means starts and a finite stopping tolerance.
    Neither stationarity, global optimality, nor improved predictive NLL is
    guaranteed; convergence diagnostics are reported separately.
    Nonconvergence is returned explicitly together with captured warnings;
    it is not treated as successful convergence and no fallback model is used.
    ``fit_seconds`` includes EM and creation of the returned law/diagnostics,
    but excludes production of training samples and predictive MC integration.
    """
    samples = _samples(samples)
    if len(samples) < 2:
        raise ValueError("at least two training samples are required")
    n_components = _positive_integer(n_components, "n_components")
    max_iter = _positive_integer(max_iter, "max_iter")
    n_init = _positive_integer(n_init, "n_init")
    if n_components > len(samples):
        raise ValueError("n_components cannot exceed the number of training samples")
    if covariance_type not in ("full", "diag"):
        raise ValueError("covariance_type must be 'full' or 'diag'")
    if not isinstance(center_logits, (bool, np.bool_)):
        raise ValueError("center_logits must be boolean")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    for value, name in ((reg_covar, "reg_covar"), (tol, "tol")):
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    started = perf_counter()
    center_logits = bool(center_logits)
    basis = logit_contrast_basis(samples.shape[1]) if center_logits else np.eye(samples.shape[1])
    training = samples @ basis if center_logits else samples
    common_offset = float(samples.mean()) if center_logits else 0.0
    model = SklearnGaussianMixture(
        n_components=n_components, covariance_type=covariance_type,
        reg_covar=float(reg_covar), tol=float(tol), max_iter=max_iter,
        n_init=n_init, random_state=int(seed), init_params="kmeans",
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model.fit(training)
    warning_messages = tuple(str(item.message) for item in captured)
    if (not np.isfinite(model.weights_).all() or np.any(model.weights_ <= 0)
            or not np.isclose(model.weights_.sum(), 1.0, rtol=0, atol=1e-10)):
        raise RuntimeError("EM returned invalid or zero mixture mass; components were not removed")
    covariances = (model.covariances_ if covariance_type == "full"
                   else np.array([np.diag(row) for row in model.covariances_]))
    latent = GaussianMixture(model.weights_, model.means_, covariances)
    if latent.n_components != n_components:
        raise RuntimeError("EM did not preserve the requested component count")
    if center_logits:
        mixture = GaussianMixture(latent.weights, latent.means @ basis.T + common_offset,
                                  np.array([basis @ covariance @ basis.T for covariance in latent.covariances]))
    else:
        mixture = latent
    train_log_density = float(mixture_logpdf(latent, training).mean())
    return OutputMixtureFit(
        mixture=mixture, latent_mixture=latent, basis=basis,
        common_offset=common_offset, center_logits=center_logits,
        converged=bool(model.converged_), iterations=int(model.n_iter_),
        fit_seconds=perf_counter() - started,
        train_mean_log_density=train_log_density, lower_bound=float(model.lower_bound_),
        warnings=warning_messages, n_training_samples=len(samples),
        requested_components=n_components, covariance_type=covariance_type,
        reg_covar=float(reg_covar), tol=float(tol), max_iter=max_iter,
        n_init=n_init, seed=int(seed),
    )
