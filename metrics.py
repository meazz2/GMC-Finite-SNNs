"""Predictive metrics for the paper's fixed-reference pointwise comparisons.

Latent regression outputs and targets are standardized. Observation standard
deviations are supplied in those same units. Raw density values include the
full target-scale Jacobian. Raw errors and interval widths need scales only;
returned means and interval endpoints remain standardized because no target
offset is supplied. Classification integrates softmax over logit draws, with
log-domain averaging so extreme probabilities do not require clipping.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, ndtri

from .distributions import GaussianMixture
from .sampling import sliced_w2


def _draws(values, name="draws"):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite nonempty [samples,outputs] array")
    return values


def _vector(value, dimension, name, positive=False, nonnegative=False):
    array = np.asarray(value, dtype=float)
    try:
        array = np.broadcast_to(array, (dimension,)).copy()
    except ValueError as error:
        raise ValueError(f"{name} must be scalar or match output dimension") from error
    if not np.isfinite(array).all() or (positive and np.any(array <= 0)) or (nonnegative and np.any(array < 0)):
        raise ValueError(f"{name} has invalid values")
    return array


def classification_predictive(logit_draws):
    """Posterior predictive probabilities and log probabilities from logit draws."""
    logits = _draws(logit_draws, "logit_draws")
    if logits.shape[1] < 2:
        raise ValueError("Classification requires at least two logits")
    centered_logits = logits - logits.max(axis=1, keepdims=True)
    log_softmax = centered_logits - logsumexp(centered_logits, axis=1, keepdims=True)
    log_probabilities = logsumexp(log_softmax, axis=0) - np.log(len(logits))
    probabilities = np.exp(log_probabilities)
    # Log normalization controls the last few floating point ulps without
    # replacing tiny probabilities by a floor.
    log_probabilities -= logsumexp(log_probabilities)
    probabilities = np.exp(log_probabilities)
    return dict(probabilities=probabilities, log_probabilities=log_probabilities,
                prediction=int(np.argmax(log_probabilities)), confidence=float(np.max(probabilities)))


def classification_metrics(predictive, target):
    probabilities = np.asarray(predictive["probabilities"])
    if not isinstance(target, (int, np.integer)) or isinstance(target, bool) or not 0 <= target < len(probabilities):
        raise ValueError("target must be a valid integer class index")
    one_hot = np.zeros_like(probabilities)
    one_hot[target] = 1.0
    return dict(accuracy=float(predictive["prediction"] == target),
        nll=float(-predictive["log_probabilities"][target]),
        brier=float(np.sum((probabilities - one_hot) ** 2)),
        confidence=float(predictive["confidence"]), prediction=int(predictive["prediction"]))


def calibration_summary(probabilities, targets, n_bins=15):
    """Equal-width confidence ECE; bins are left-closed, last includes one."""
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets)
    if (probabilities.ndim != 2 or not len(probabilities) or probabilities.shape[1] < 2
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-10, rtol=0)):
        raise ValueError("probabilities must be nonnegative normalized classification rows")
    if targets.shape != (len(probabilities),) or not np.issubdtype(targets.dtype, np.integer) or np.any(targets < 0) or np.any(targets >= probabilities.shape[1]):
        raise ValueError("targets must be valid class indices")
    if not isinstance(n_bins, (int, np.integer)) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    labels = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(labels, minlength=n_bins)
    sum_confidence = np.bincount(labels, weights=confidence, minlength=n_bins)
    sum_accuracy = np.bincount(labels, weights=correct.astype(float), minlength=n_bins)
    mean_confidence = np.divide(sum_confidence, counts, out=np.zeros(n_bins), where=counts > 0)
    accuracy = np.divide(sum_accuracy, counts, out=np.zeros(n_bins), where=counts > 0)
    ece = float(np.sum(counts * np.abs(accuracy - mean_confidence)) / len(targets))
    return dict(ece=ece, counts=counts, confidence=mean_confidence,
                accuracy=accuracy, edges=np.linspace(0, 1, n_bins + 1))


def expected_calibration_error(probabilities, targets, n_bins=15):
    return calibration_summary(probabilities, targets, n_bins)["ece"]


def gaussian_mixture_log_density(mixture, target, noise=0.0):
    """Exact full-covariance mixture log density after diagonal Gaussian noise."""
    target = _vector(target, mixture.dimension, "target")
    noise = _vector(noise, mixture.dimension, "noise", nonnegative=True)
    logs = np.empty(mixture.n_components)
    normalizer = mixture.dimension * np.log(2 * np.pi)
    for index, (weight, mean, covariance) in enumerate(zip(mixture.weights, mixture.means, mixture.covariances)):
        observed_covariance = covariance + np.diag(noise ** 2)
        try:
            lower = cholesky(observed_covariance, lower=True, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise ValueError("Predictive density requires positive definite observed covariance; supply positive observation noise") from error
        normalized = solve_triangular(lower, target - mean, lower=True, check_finite=False)
        logs[index] = np.log(weight) - 0.5 * (normalizer + 2 * np.log(np.diag(lower)).sum() + normalized @ normalized)
    return float(logsumexp(logs))


def reference_regression_log_density(reference_draws, target, noise):
    """Log density of the equal-weight MC mixture of observation Gaussians."""
    draws = _draws(reference_draws, "reference_draws")
    target = _vector(target, draws.shape[1], "target")
    noise = _vector(noise, draws.shape[1], "noise", positive=True)
    residual = (target - draws) / noise
    logs = -0.5 * np.sum(residual ** 2, axis=1) - np.log(noise).sum() - 0.5 * draws.shape[1] * np.log(2 * np.pi)
    return float(logsumexp(logs) - np.log(len(draws)))


def marginal_mixture_quantiles(weights, means, variances, probabilities=(0.05, 0.95)):
    """Marginal quantiles of scalar Gaussian mixtures for each output column."""
    means = np.asarray(means, dtype=float)
    variances = np.asarray(variances, dtype=float)
    weights = np.asarray(weights, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if (means.ndim != 2 or min(means.shape) < 1 or variances.shape != means.shape
            or weights.shape != (len(means),) or not np.isfinite(means).all()
            or not np.isfinite(variances).all() or np.any(variances <= 0)
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0, atol=1e-10, rtol=0)):
        raise ValueError("Require normalized nonnegative weights and finite positive marginal variances")
    if probabilities.ndim != 1 or not len(probabilities) or not np.isfinite(probabilities).all() or np.any(probabilities <= 0) or np.any(probabilities >= 1):
        raise ValueError("Quantile probabilities must lie strictly between zero and one")
    positive = weights > 0
    means, variances, weights = means[positive], variances[positive], weights[positive]
    weights = weights / weights.sum()
    sigma = np.sqrt(variances)
    output = np.empty((len(probabilities), means.shape[1]))
    for column in range(means.shape[1]):
        mu, sd = means[:, column], sigma[:, column]
        for row, probability in enumerate(probabilities):
            component_quantiles = mu + sd * ndtri(probability)
            lower, upper = float(component_quantiles.min()), float(component_quantiles.max())
            if lower == upper:
                output[row, column] = lower
                continue
            def equation(value):
                return float(weights @ ndtr((value - mu) / sd) - probability)
            lower = np.nextafter(lower, -np.inf)
            upper = np.nextafter(upper, np.inf)
            if equation(lower) > 0 or equation(upper) < 0:
                # Guard the component-quantile bracket against CDF roundoff.
                padding = 1e-10 * max(1.0, np.max(np.abs(mu)), np.max(sd))
                lower -= padding
                upper += padding
            output[row, column] = brentq(equation, lower, upper, xtol=1e-11, rtol=1e-12)
    return output


def regression_error_summary(prediction_means, targets, yscale=1.0):
    """Pooled RMSE averages squared errors over both points and outputs."""
    predictions = _draws(prediction_means, "prediction_means")
    targets = _draws(targets, "targets")
    if targets.shape != predictions.shape:
        raise ValueError("Prediction and target arrays must have identical shapes")
    scale = _vector(yscale, predictions.shape[1], "yscale", positive=True)
    errors = predictions - targets
    raw = errors * scale
    return dict(pooled_rmse_raw=float(np.sqrt(np.mean(raw ** 2))),
        per_output_rmse_raw=np.sqrt(np.mean(raw ** 2, axis=0)),
        pooled_rmse_standardized=float(np.sqrt(np.mean(errors ** 2))),
        per_output_rmse_standardized=np.sqrt(np.mean(errors ** 2, axis=0)),
        pooled_mae_raw=float(np.mean(np.abs(raw))),
        per_output_mae_raw=np.mean(np.abs(raw), axis=0))


def scalar_empirical_w2(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if b.ndim == 2 and b.shape[1] == 1:
        b = b[:, 0]
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Scalar empirical W2 requires vectors or single-column arrays")
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Require finite nonempty scalar samples")
    if len(a) == len(b):
        return float(np.sqrt(np.mean((np.sort(a) - np.sort(b)) ** 2)))
    # Exact integral of the two empirical quantile functions, even for unequal
    # sample counts. This is not interpolated continuous quantile resampling.
    boundaries = np.union1d(np.arange(len(a) + 1) / len(a), np.arange(len(b) + 1) / len(b))
    middle = (boundaries[:-1] + boundaries[1:]) / 2
    values_a = np.sort(a)[np.minimum((middle * len(a)).astype(int), len(a) - 1)]
    values_b = np.sort(b)[np.minimum((middle * len(b)).astype(int), len(b) - 1)]
    return float(np.sqrt(np.sum(np.diff(boundaries) * (values_a - values_b) ** 2)))


def _latent_moments(draws):
    mean = draws.mean(axis=0)
    centered = draws - mean
    covariance = centered.T @ centered / (len(draws) - 1) if len(draws) > 1 else np.zeros((draws.shape[1], draws.shape[1]))
    return mean, covariance


def _regression_metrics(mean, intervals, log_density, target, scale):
    errors = mean - target
    raw_errors = errors * scale
    covered = (target >= intervals[0]) & (target <= intervals[1])
    width_raw = (intervals[1] - intervals[0]) * scale
    nll_standardized = -float(log_density)
    metrics = dict(nll_standardized=nll_standardized,
        nll_raw=nll_standardized + float(np.log(scale).sum()),
        mean_squared_error_standardized=float(np.mean(errors ** 2)),
        mean_squared_error_raw=float(np.mean(raw_errors ** 2)),
        mean_absolute_error_raw=float(np.mean(np.abs(raw_errors))),
        marginal_interval90_coverage=float(np.mean(covered)),
        all_outputs_in_marginal_intervals=float(np.all(covered)),
        mean_interval90_width_raw=float(np.mean(width_raw)))
    prediction = dict(mean_standardized=mean, interval90_lower_standardized=intervals[0],
        interval90_upper_standardized=intervals[1], interval90_width_raw=width_raw,
        interval90_covered=covered, squared_errors_raw=raw_errors ** 2,
        squared_errors_standardized=errors ** 2)
    return metrics, prediction


@dataclass
class ReferenceEvaluation:
    metrics: dict
    prediction: dict


@dataclass
class PointEvaluation:
    metrics: dict
    prediction: dict
    reference_metrics: dict
    reference_prediction: dict


def evaluate_reference(reference_draws, target, task, yscale=1.0, noise=None):
    """Predictive reference metrics from common latent Monte Carlo draws."""
    reference = _draws(reference_draws, "reference_draws")
    mean, covariance = _latent_moments(reference)
    if task == "classification":
        prediction = classification_predictive(reference)
        metrics = classification_metrics(prediction, target)
    elif task == "regression":
        if noise is None:
            raise ValueError("Regression evaluation requires standardized observation noise")
        dimension = reference.shape[1]
        target = _vector(target, dimension, "target")
        scale = _vector(yscale, dimension, "yscale", positive=True)
        noise = _vector(noise, dimension, "noise", positive=True)
        intervals = marginal_mixture_quantiles(np.full(len(reference), 1 / len(reference)),
            reference, np.broadcast_to(noise ** 2, reference.shape))
        log_density = reference_regression_log_density(reference, target, noise)
        metrics, prediction = _regression_metrics(mean, intervals, log_density, target, scale)
        prediction["predictive_variance_standardized"] = reference.var(axis=0, ddof=0) + noise ** 2
    else:
        raise ValueError("task must be classification or regression")
    prediction["latent_mean"] = mean
    prediction["latent_covariance"] = covariance
    return ReferenceEvaluation(metrics, prediction)


def evaluate_mixture(mixture, latent_draws, reference_draws, target, task,
                     yscale=1.0, noise=None, directions=None, compute_distance=True,
                     reference_evaluation=None):
    """Evaluate one approximation at one input, with a common MC reference.

    Regression targets/noise are standardized. The model's regression density
    and marginal intervals integrate its Gaussian mixture analytically; latent
    candidate draws enter classification prediction and distributional errors.
    ``reference_evaluation`` optionally caches the result of evaluate_reference
    for the same reference draws, target and preprocessing. The caller is
    responsible for supplying the matching cached value.
    """
    if not isinstance(mixture, GaussianMixture):
        raise ValueError("mixture must be a GaussianMixture")
    candidate, reference = _draws(latent_draws, "latent_draws"), _draws(reference_draws, "reference_draws")
    if candidate.shape[1] != mixture.dimension or reference.shape[1] != mixture.dimension:
        raise ValueError("Draw output dimensions must match the mixture")
    if not isinstance(compute_distance, (bool, np.bool_)):
        raise ValueError("compute_distance must be boolean")
    reference_result = (evaluate_reference(reference, target, task, yscale, noise)
                        if reference_evaluation is None else reference_evaluation)
    if not isinstance(reference_result, ReferenceEvaluation):
        raise ValueError("reference_evaluation must be a matching ReferenceEvaluation")
    mean, covariance = mixture.moments()
    if task == "classification":
        prediction = classification_predictive(candidate)
        metrics = classification_metrics(prediction, target)
        metrics["probability_l1_to_reference"] = float(np.abs(prediction["probabilities"] - reference_result.prediction["probabilities"]).sum())
        metrics["prediction_agreement_with_reference"] = float(prediction["prediction"] == reference_result.prediction["prediction"])
    elif task == "regression":
        if noise is None:
            raise ValueError("Regression evaluation requires standardized observation noise")
        target = _vector(target, mixture.dimension, "target")
        scale = _vector(yscale, mixture.dimension, "yscale", positive=True)
        noise = _vector(noise, mixture.dimension, "noise", positive=True)
        variances = np.diagonal(mixture.covariances, axis1=1, axis2=2) + noise ** 2
        intervals = marginal_mixture_quantiles(mixture.weights, mixture.means, variances)
        log_density = gaussian_mixture_log_density(mixture, target, noise)
        metrics, prediction = _regression_metrics(mean, intervals, log_density, target, scale)
        prediction["predictive_variance_standardized"] = np.diag(covariance) + noise ** 2
    else:
        raise ValueError("task must be classification or regression")
    reference_mean = reference_result.prediction["latent_mean"]
    reference_covariance = reference_result.prediction["latent_covariance"]
    candidate_mean, candidate_covariance = _latent_moments(candidate)
    metrics.update(latent_mean_error_l2=float(np.linalg.norm(mean - reference_mean)),
        latent_covariance_error_frobenius=float(np.linalg.norm(covariance - reference_covariance)),
        candidate_sample_mean_error_to_mixture_l2=float(np.linalg.norm(candidate_mean - mean)),
        candidate_sample_covariance_error_to_mixture_frobenius=float(np.linalg.norm(candidate_covariance - covariance)),
        latent_empirical_w2=None, latent_sliced_w2=None,
        candidate_samples=len(candidate), reference_samples=len(reference))
    if compute_distance:
        if mixture.dimension == 1:
            metrics["latent_empirical_w2"] = scalar_empirical_w2(candidate[:, 0], reference[:, 0])
        else:
            if directions is None:
                raise ValueError("Provide fixed projection directions for multivariate distributional error")
            directions = np.asarray(directions, float)
            if (directions.ndim != 2 or directions.shape[1] != mixture.dimension or not len(directions)
                    or not np.isfinite(directions).all()
                    or not np.allclose(np.linalg.norm(directions, axis=1), 1.0, atol=1e-10, rtol=0)):
                raise ValueError("directions must be finite unit rows matching output dimension")
            metrics["latent_sliced_w2"] = float(sliced_w2(reference, candidate, directions))
    prediction["latent_mean"] = mean
    prediction["latent_covariance"] = covariance
    return PointEvaluation(metrics, prediction, reference_result.metrics, reference_result.prediction)
