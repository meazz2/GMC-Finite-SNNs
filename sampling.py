"""MNIST loading and pointwise predictive evaluation without torchvision.

The local-reparameterization sampler in this module has the exact marginal
law for each individual input of an independent diagonal-Gaussian network.
It does not preserve shared-weight dependence between different input images.
Use :func:`gaussian_snn.sample_network` for joint stochastic function paths.
"""

from pathlib import Path
import gzip
import struct

import numpy as np
from scipy.special import softmax

from .distributions import _rng, _validate_network


def _idx_file(directory, name):
    for suffix in ("", ".gz"):
        path = directory / (name + suffix)
        if path.is_file():
            return path
    return None


def _read_idx(path, header_size):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        header = handle.read(header_size)
        if len(header) != header_size:
            raise ValueError(f"Truncated IDX header: {path}")
        values = struct.unpack(">" + "I" * (header_size // 4), header)
        body = handle.read()
    return values, np.frombuffer(body, dtype=np.uint8)


def load_mnist_test(raw_dir):
    """Read the local MNIST test IDX pair, returning ``(images, labels)``.

    ``raw_dir`` may name the directory containing ``t10k-*-idx*-ubyte``
    files, or its ``raw``/``MNIST/raw`` parent. Gzipped files are supported.
    Headers, exact payload lengths, image shape, label range, and matching
    counts are checked. No downloads or torchvision imports are performed.

    Images have shape ``[N,784]`` and dtype float64, but normalization is
    performed as float32 ``pixel/255`` first, matching torchvision.ToTensor's
    conversion before the checkpoint bridge promotes inputs to float64.
    """
    root = Path(raw_dir)
    for directory in (root, root / "raw", root / "MNIST" / "raw"):
        images_path = _idx_file(directory, "t10k-images-idx3-ubyte")
        labels_path = _idx_file(directory, "t10k-labels-idx1-ubyte")
        if images_path is not None and labels_path is not None:
            break
    else:
        raise FileNotFoundError(f"No complete MNIST test IDX pair found under {root}")
    (magic, count, rows, columns), pixels = _read_idx(images_path, 16)
    if magic != 2051 or count < 1 or (rows, columns) != (28, 28):
        raise ValueError("Invalid MNIST image IDX header (expected magic 2051, positive count, 28x28)")
    if pixels.size != count * rows * columns:
        raise ValueError("MNIST image IDX payload length does not match its header")
    (label_magic, label_count), labels = _read_idx(labels_path, 8)
    if label_magic != 2049 or label_count != count:
        raise ValueError("Invalid MNIST label IDX header or inconsistent image/label counts")
    if labels.size != label_count or np.any(labels > 9):
        raise ValueError("MNIST labels have incorrect payload length or values outside 0..9")
    images = (pixels.reshape(count, 784).astype(np.float32) / np.float32(255)).astype(np.float64)
    return images, labels.astype(np.int64)


def sample_pointwise_marginals(layers, inputs, n_samples, rng=0):
    """Sample exact individual marginals using local reparameterization.

    The result has shape ``[n_samples,n_inputs,output_width]`` (output width
    10 for MNIST). For each image, layer, and draw, sample independent Gaussian
    noises with conditional mean ``activation(x) @ weight_mean.T + bias_mean``
    and conditional variance ``activation(x)**2 @ weight_variance.T +
    bias_variance``. Layerwise independence gives exactly the same individual
    output laws as sampling all random weights; it avoids allocating a sampled
    weight matrix for every draw. The caller controls image/sample batching.

    Images use independent noise. Therefore cross-image covariance and joint
    function-path statistics are intentionally unavailable: use sample_network
    for those. Full parameter covariance is explicitly rejected, even if its
    entries happen to be diagonal.
    """
    layers = list(layers)
    inputs = _validate_network(layers, inputs)
    if not isinstance(n_samples, (int, np.integer)) or isinstance(n_samples, (bool, np.bool_)) or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer")
    if any(layer.parameter_covariance is not None for layer in layers):
        raise ValueError("Pointwise local reparameterization supports diagonal Gaussian parameters only")
    rng = _rng(rng)
    values = inputs[None, :, :]
    for layer in layers:
        activated = layer.activate(values)
        mean = activated @ layer.weight_mean.T + layer.bias_mean
        variance = np.square(activated) @ layer.weight_variance.T + layer.bias_variance
        noise = rng.standard_normal((n_samples, len(inputs), layer.out_features))
        values = mean + np.sqrt(variance) * noise
    return values


def predictive_probabilities(logit_samples):
    """Return ``E[softmax(logits)]`` estimated across the first (sample) axis.

    Input shape is ``[positive samples,batch,classes]``. Applying softmax to
    mean logits generally gives a different, incorrect predictive probability.
    """
    samples = np.asarray(logit_samples, dtype=float)
    if samples.ndim != 3 or min(samples.shape) < 1 or samples.shape[2] < 2 or not np.isfinite(samples).all():
        raise ValueError("logit_samples must be finite with shape [positive samples,positive batch,classes>=2]")
    return softmax(samples, axis=-1).mean(axis=0)


def classification_metrics(probabilities, labels):
    """Accuracy, natural-log NLL, and multiclass Brier score (sum over classes).

    Probabilities must already average softmax over network/mixture samples.
    Brier is the per-image sum of squared probability errors, averaged over
    images; it is not divided by the number of classes.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels)
    if probabilities.ndim != 2 or min(probabilities.shape) < 1 or probabilities.shape[1] < 2:
        raise ValueError("probabilities must have shape [positive batch,classes>=2]")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must be finite and between zero and one")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-8):
        raise ValueError("probability rows must sum to one")
    if labels.shape != (len(probabilities),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be an integer vector matching the probability batch")
    if np.any(labels < 0) or np.any(labels >= probabilities.shape[1]):
        raise ValueError("labels must index valid classes")
    rows = np.arange(len(labels))
    true_probabilities = probabilities[rows, labels]
    squared_errors = np.square(probabilities).sum(axis=1) - 2 * true_probabilities + 1
    return {
        "accuracy": float(np.mean(probabilities.argmax(axis=1) == labels)),
        "nll": float(-np.log(np.maximum(true_probabilities, np.finfo(float).tiny)).mean()),
        "brier": float(np.maximum(squared_errors, 0).mean()),
    }


def fixed_random_directions(dimension, n_directions=64, rng=0):
    """Generate unit Gaussian directions to reuse across all compared methods."""
    for value in (dimension, n_directions):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
            raise ValueError("dimension and n_directions must be positive integers")
    directions = _rng(rng).standard_normal((n_directions, dimension))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions


def sliced_w2(samples_a, samples_b, directions):
    """Root mean squared empirical 1D W2 over supplied unit directions.

    This is a sampled sliced-W2 diagnostic, not full-dimensional W2 or an
    upper error certificate. Inputs have shape ``[positive samples,dimension]``
    and may have different sample counts. Directions must be normalized and
    should be fixed across methods; finite reference sampling adds noise.
    """
    a, b, directions = (np.asarray(value, dtype=float) for value in (samples_a, samples_b, directions))
    if any(value.ndim != 2 or min(value.shape) < 1 or not np.isfinite(value).all() for value in (a, b, directions)):
        raise ValueError("samples and directions must be finite nonempty matrices")
    if a.shape[1] != b.shape[1] or directions.shape[1] != a.shape[1]:
        raise ValueError("samples and directions must have matching dimensions")
    if not np.allclose(np.linalg.norm(directions, axis=1), 1, rtol=0, atol=1e-10):
        raise ValueError("directions must have unit norm")
    sorted_a = np.sort(a @ directions.T, axis=0)
    sorted_b = np.sort(b @ directions.T, axis=0)
    if len(a) == len(b):
        return float(np.sqrt(np.mean(np.square(sorted_a - sorted_b))))
    # Exact integral of the two empirical quantile functions. The midpoint of
    # each interval selects its constant quantiles; no interpolation bias.
    edges = np.union1d(np.arange(len(a) + 1) / len(a), np.arange(len(b) + 1) / len(b))
    midpoints = (edges[1:] + edges[:-1]) / 2
    indices_a = np.minimum((midpoints * len(a)).astype(int), len(a) - 1)
    indices_b = np.minimum((midpoints * len(b)).astype(int), len(b) - 1)
    squared = np.square(sorted_a[indices_a] - sorted_b[indices_b]).mean(axis=1)
    return float(np.sqrt(np.diff(edges) @ squared))
