"""Gaussian stochastic-network reference implementation for Gaussian stochastic networks."""

from .distributions import (
    ApproximationResult,
    GaussianAffine,
    GaussianMixture,
    LayerDiagnostics,
    Quantizer1D,
    SignatureResult,
    allocate_grid,
    approximate_network,
    compress_mixture,
    gaussian_w2_squared,
    sample_network,
    signature_mixture,
    standard_normal_quantizer,
)

__all__ = [
    "ApproximationResult", "GaussianAffine", "GaussianMixture", "LayerDiagnostics",
    "Quantizer1D", "SignatureResult", "allocate_grid", "approximate_network",
    "compress_mixture", "gaussian_w2_squared", "sample_network", "signature_mixture",
    "standard_normal_quantizer",
]
