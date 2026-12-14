"""Frozen benchmark splits and training-only preprocessing for the paper.

No network requests are made. Official classification test sets keep their own
row-index namespace. Regression splits group exactly equal input rows so the
same input configuration cannot appear in both fitting and evaluation data.
"""
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 20260913
TEST_SUBSET_SEED = 20260914
SOURCES = {
    "mnist": "http://yann.lecun.com/exdb/mnist/",
    "fashion_mnist": "https://github.com/zalandoresearch/fashion-mnist",
    "optdigits": "https://doi.org/10.24432/C50P49",
    "energy": "https://doi.org/10.24432/C51307",
    "concrete": "https://doi.org/10.24432/C5PK67",
}


@dataclass
class DataBundle:
    name: str
    task: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    metadata: dict
    classes: int | None
    output_width: int

    @property
    def input_width(self):
        return self.x_train.shape[1]


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def array_sha256(array):
    array = np.asarray(array)
    value = hashlib.sha256()
    value.update(str(array.shape).encode("ascii"))
    value.update(array.dtype.str.encode("ascii"))
    value.update(np.ascontiguousarray(array).tobytes())
    return value.hexdigest()


def _feature_hashes(x):
    # Canonicalize signed zeros; exact numerical duplicate inputs share a hash.
    canonical = np.asarray(x, dtype="<f8").copy()
    canonical[canonical == 0] = 0
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in canonical]


def training_standardization(train, *other):
    """Standardize columns using only training means/population deviations."""
    train = np.asarray(train, dtype=float)
    arrays = [train] + [np.asarray(item, dtype=float) for item in other]
    if train.ndim != 2 or min(train.shape) < 1:
        raise ValueError("training array must be a nonempty matrix")
    if any(item.ndim != 2 or item.shape[1] != train.shape[1] or not np.isfinite(item).all() for item in arrays):
        raise ValueError("arrays must be finite matrices with equal feature width")
    mean = train.mean(axis=0)
    scale = train.std(axis=0, ddof=0)
    scale = np.where(scale > 0, scale, 1.0)
    return [(item - mean) / scale for item in arrays], mean, scale


def split_regression_arrays(x, y, split_seed=SPLIT_SEED):
    """80/20 grouped test split, then 90/10 grouped fitting/validation split.

    Percentages apply to distinct input groups, so row counts may differ from
    those fractions when inputs repeat. Targets never determine grouping.
    Returned targets are two-dimensional, including single-output regression.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or min(x.shape) < 1 or y.shape[1] < 1:
        raise ValueError("x and y must be nonempty matrices with matching rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("regression data must be finite")
    _, groups = np.unique(x, axis=0, return_inverse=True)
    if len(np.unique(groups)) < 4:
        raise ValueError("at least four distinct input groups are needed")
    fit_val, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=split_seed).split(x, groups=groups))
    fit_local, val_local = next(GroupShuffleSplit(n_splits=1, test_size=.1, random_state=split_seed + 1).split(x[fit_val], groups=groups[fit_val]))
    fit, val = fit_val[fit_local], fit_val[val_local]
    transformed_x, x_mean, x_scale = training_standardization(x[fit], x[val], x[test])
    transformed_y, y_mean, y_scale = training_standardization(y[fit], y[val], y[test])
    hashes = _feature_hashes(x)
    return {
        "x_train": transformed_x[0], "x_val": transformed_x[1], "x_test": transformed_x[2],
        "y_train": transformed_y[0], "y_val": transformed_y[1], "y_test": transformed_y[2],
        "train_indices": fit.astype(np.int64), "val_indices": val.astype(np.int64), "test_indices": test.astype(np.int64),
        "y_mean": y_mean, "y_scale": y_scale,
        "scalers": {"x_mean": x_mean.tolist(), "x_scale": x_scale.tolist(), "y_mean": y_mean.tolist(), "y_scale": y_scale.tolist()},
        "feature_group_hashes": {name: [hashes[i] for i in positions] for name, positions in (("train", fit), ("val", val), ("test", test))},
        "unique_feature_groups": int(len(np.unique(groups))),
        "duplicate_feature_rows": int(len(x) - len(np.unique(groups))),
    }


def _classification_indices(train_labels, test_labels, test_per_class=None):
    train_labels, test_labels = np.asarray(train_labels), np.asarray(test_labels)
    train, val = train_test_split(np.arange(len(train_labels)), test_size=.1,
        random_state=SPLIT_SEED, stratify=train_labels)
    if test_per_class is None:
        test = np.arange(len(test_labels))
    else:
        random = np.random.default_rng(TEST_SUBSET_SEED)
        chosen = []
        for label in range(10):
            candidates = np.flatnonzero(test_labels == label)
            if len(candidates) < test_per_class:
                raise ValueError("insufficient official test examples for a balanced subset")
            chosen.extend(random.choice(candidates, test_per_class, replace=False).tolist())
        test = np.asarray(chosen, dtype=np.int64)
        random.shuffle(test)
    return train.astype(np.int64), val.astype(np.int64), np.asarray(test, dtype=np.int64)


def _find_idx(directory, name):
    for suffix in ("", ".gz"):
        candidate = directory / (name + suffix)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(directory / name)


def _read_idx(path, image):
    opener = gzip.open if path.suffix == ".gz" else open
    header_size = 16 if image else 8
    with opener(path, "rb") as handle:
        header = handle.read(header_size)
        if len(header) != header_size:
            raise ValueError("truncated IDX header")
        fields = struct.unpack(">" + "I" * (header_size // 4), header)
        values = np.frombuffer(handle.read(), dtype=np.uint8)
    if image:
        if fields[0] != 2051 or fields[1] < 1 or fields[2:] != (28, 28) or len(values) != fields[1] * 784:
            raise ValueError("invalid 28x28 image IDX payload")
        return values.reshape(fields[1], 784)
    if fields[0] != 2049 or fields[1] < 1 or len(values) != fields[1] or np.any(values > 9):
        raise ValueError("invalid class label IDX payload")
    return values.astype(np.int64)


def _raw_paths(name, raw_root, mnist_raw_dir):
    if name in ("mnist", "fashion_mnist"):
        directory = mnist_raw_dir if name == "mnist" else raw_root / name
        return [_find_idx(directory, stem) for stem in (
            "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
            "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    if name == "optdigits":
        return [raw_root / name / "optdigits.tra", raw_root / name / "optdigits.tes"]
    return [raw_root / name / "data.csv"]


def _load_raw(name, paths):
    if name in ("mnist", "fashion_mnist"):
        x, y, tx, ty = (_read_idx(path, i % 2 == 0) for i, path in enumerate(paths))
        if x.shape != (60000, 784) or tx.shape != (10000, 784) or len(y) != len(x) or len(ty) != len(tx):
            raise ValueError("expected official 60,000/10,000 image split")
        return x, y, tx, ty, {"pixel_divisor": 255, "raw_train_count": len(x), "raw_test_count": len(tx)}
    if name == "optdigits":
        train, test = [np.loadtxt(path, delimiter=",") for path in paths]
        if train.shape != (3823, 65) or test.shape != (1797, 65):
            raise ValueError("expected official Optdigits 3,823/1,797 train/test split")
        for array in (train, test):
            if not np.isfinite(array).all() or np.any(array != np.floor(array)) or np.any(array[:, :64] < 0) or np.any(array[:, :64] > 16) or np.any(array[:, 64] < 0) or np.any(array[:, 64] > 9):
                raise ValueError("invalid Optdigits feature or label values")
        return train[:, :64], train[:, 64].astype(np.int64), test[:, :64], test[:, 64].astype(np.int64), {
            "pixel_divisor": 16, "raw_train_count": len(train), "raw_test_count": len(test),
            "official_writer_split": "30 training writers and 13 separate test writers"}
    import pandas as pd
    frame = pd.read_csv(paths[0])
    expected_rows, target_count = (768, 2) if name == "energy" else (1030, 1)
    if frame.shape != (expected_rows, 8 + target_count):
        raise ValueError(f"Unexpected {name} CSV dimensions {frame.shape}; no index column is accepted")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("regression CSV contains nonfinite values")
    return values[:, :8], values[:, 8:], None, None, {
        "raw_count": len(values), "feature_columns": frame.columns[:8].tolist(),
        "target_columns": frame.columns[8:].tolist(),
        "target_scope": "heating and cooling load jointly" if name == "energy" else "compressive strength in MPa"}


def _bundle(name, arrays, metadata):
    keys = ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test", "train_indices", "val_indices", "test_indices", "y_mean", "y_scale")
    return DataBundle(name, metadata["task"], **{key: arrays[key] for key in keys}, metadata=metadata,
                      classes=metadata["classes"], output_width=metadata["output_width"])


def prepare_dataset(name, output_dir=None, raw_root=None, mnist_raw_dir=None):
    """Prepare or integrity-validate a cached fixed dataset bundle.

    ``output_dir`` is a common parent; each dataset has its own subdirectory.
    Classification labels remain int64, inputs are float64 after float32 pixel
    normalization. Regression inputs/targets are float64 standardized using
    fitting rows only. The official image test subset has exactly 100 examples
    per class. No model fitting or checkpoint selection occurs in this module.
    """
    if name not in SOURCES:
        raise ValueError("name must be mnist, fashion_mnist, optdigits, energy, or concrete")
    output_dir = Path(output_dir) if output_dir is not None else ROOT / "results_paper/datasets"
    raw_root = Path(raw_root) if raw_root is not None else ROOT / "data/paper_raw"
    mnist_raw_dir = Path(mnist_raw_dir) if mnist_raw_dir is not None else ROOT / "data/torchvision/MNIST/raw"
    paths = _raw_paths(name, raw_root, mnist_raw_dir)
    raw_hashes = {str(path.resolve()): file_sha256(path) for path in paths}
    configuration = {"name": name, "split_seed": SPLIT_SEED, "test_subset_seed": TEST_SUBSET_SEED,
        "loader_sha256": file_sha256(Path(__file__)), "raw_file_sha256": raw_hashes,
        "classification_validation_fraction": .1, "image_test_per_class": 100,
        "regression_test_group_fraction": .2, "regression_validation_group_fraction": .1,
        "regression_inner_split_seed": SPLIT_SEED + 1,
        "regression_grouping": "exact raw feature rows, targets excluded",
        "normalization": "float32 pixel division then float64; regression fitted-training means/population deviations"}
    directory = output_dir / name
    manifest, processed = directory / "metadata.json", directory / "processed.npz"
    if manifest.exists():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if metadata["configuration"] != configuration:
            raise ValueError("dataset cache configuration, loader code, or raw data changed; use a fresh output directory")
        if not processed.exists() or file_sha256(processed) != metadata["processed_sha256"]:
            raise ValueError("processed dataset cache is missing or its integrity hash changed")
        with np.load(processed, allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        return _bundle(name, arrays, metadata)
    if processed.exists():
        raise ValueError("unsealed processed dataset exists without metadata; use a fresh output directory")
    x, y, official_x_test, official_y_test, raw_metadata = _load_raw(name, paths)
    if name in ("energy", "concrete"):
        prepared = split_regression_arrays(x, y)
        arrays = {key: value for key, value in prepared.items() if isinstance(value, np.ndarray)}
        task, classes, width = "regression", None, y.shape[1]
        details = {key: prepared[key] for key in ("scalers", "feature_group_hashes", "unique_feature_groups", "duplicate_feature_rows")}
        details["index_namespaces"] = {"train": "raw_rows", "val": "raw_rows", "test": "raw_rows"}
        details["split_scope"] = "random interpolation split by exact input groups; no unseen-building-shape generalization claim" if name == "energy" else "random exact-input-group holdout"
    else:
        train, val, test = _classification_indices(y, official_y_test, None if name == "optdigits" else 100)
        divisor = np.float32(raw_metadata["pixel_divisor"])
        arrays = {"x_train": (x[train].astype(np.float32) / divisor).astype(np.float64),
                  "x_val": (x[val].astype(np.float32) / divisor).astype(np.float64),
                  "x_test": (official_x_test[test].astype(np.float32) / divisor).astype(np.float64),
                  "y_train": y[train].astype(np.int64), "y_val": y[val].astype(np.int64),
                  "y_test": official_y_test[test].astype(np.int64),
                  "train_indices": train, "val_indices": val, "test_indices": test,
                  "y_mean": np.zeros(1), "y_scale": np.ones(1)}
        task, classes, width = "classification", 10, 10
        details = {"scalers": {"pixel_divisor": float(divisor), "fitted_standardization": False},
                   "index_namespaces": {"train": "official_train", "val": "official_train", "test": "official_test"},
                   "class_counts": {part: np.bincount(arrays["y_" + part], minlength=10).tolist() for part in ("train", "val", "test")},
                   "split_scope": "official test set; stratified validation within official training set"}
    metadata = {"dataset": name, "task": task, "classes": classes, "input_width": arrays["x_train"].shape[1],
        "output_width": width, "configuration": configuration, "source": SOURCES[name],
        "counts": {part: len(arrays["x_" + part]) for part in ("train", "val", "test")},
        "indices_sha256": {part: array_sha256(arrays[part + "_indices"]) for part in ("train", "val", "test")},
        **raw_metadata, **details}
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "processed.pending.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(processed)
    metadata["processed_sha256"] = file_sha256(processed)
    manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return _bundle(name, arrays, metadata)
