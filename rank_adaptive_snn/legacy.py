"""Optional PyTorch bridge to the repository's existing VI checkpoints.

The core rank-adaptive package does not depend on PyTorch. These utilities load
the local compatibility-layer ``weight_mu/weight_rho`` checkpoint format, with
independent Gaussian weights and biases. Training provenance is not inferred
from a checkpoint filename. The returned law excludes observation noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


def _checkpoint_layers(path):
    import torch

    state = torch.load(Path(path), map_location='cpu', weights_only=True)
    if 'state_dict' in state:
        state = state['state_dict']
    prefixes = [key[:-len('weight_mu')] for key in state if key.endswith('.weight_mu')]
    if not prefixes:
        raise ValueError('Checkpoint has no independent-Gaussian VI weight_mu parameters')
    prefixes.sort(key=lambda value: tuple(int(v) if v.isdigit() else v for v in re.split(r'(\d+)', value)))
    layers = []
    for prefix in prefixes:
        values = {}
        for name in ('weight_mu', 'weight_rho', 'bias_mu', 'bias_rho'):
            key = prefix + name
            if key not in state:
                raise ValueError(f'Missing checkpoint parameter {key}')
            values[name] = state[key].detach().cpu()
        if values['weight_mu'].ndim != 2:
            raise ValueError('Only dense MLP checkpoints are supported by this bridge')
        layers.append(values)
    for previous, following in zip(layers, layers[1:]):
        if previous['weight_mu'].shape[0] != following['weight_mu'].shape[1]:
            raise ValueError('Checkpoint parameters do not form a sequential dense network')
    return layers


def load_vi_checkpoint(path: str | Path, activation: str = 'tanh'):
    """Convert existing VI parameters exactly, specifying the hidden activation.

    Activation names are not stored in a PyTorch state_dict, so the caller must
    supply the original architecture's activation (NoisySines uses ``tanh``).
    """
    import torch.nn.functional as functional
    from . import GaussianAffine

    layers = []
    for index, values in enumerate(_checkpoint_layers(path)):
        layers.append(GaussianAffine(
            weight_mean=values['weight_mu'].double().numpy(),
            bias_mean=values['bias_mu'].double().numpy(),
            weight_variance=functional.softplus(values['weight_rho']).square().double().numpy(),
            bias_variance=functional.softplus(values['bias_rho']).square().double().numpy(),
            activation='identity' if index == 0 else activation,
        ))
    return layers


@dataclass
class LegacyApproximation:
    mixture: object
    error_bound: float | None
    signature_points: list[int]
    method: str = 'repaired_original'


def approximate_legacy_checkpoint(path: str | Path, inputs, *, activation: str = 'tanh',
                                   signature_budget: int = 10, max_components: int = 5):
    """Run the repaired repository implementation on exactly the same checkpoint.

    Its analytic bound is available for one input only. Multiple inputs share
    weights correctly but the legacy implementation does not certify their
    joint error. This limitation is preserved and reported as ``None``.
    """
    import torch
    from approx_snns import modules
    from . import GaussianMixture

    parameters = _checkpoint_layers(path)
    inputs = np.asarray(inputs, dtype=float)
    if inputs.ndim == 1:
        inputs = inputs[None, :]
    if inputs.ndim != 2 or inputs.shape[1] != parameters[0]['weight_mu'].shape[1]:
        raise ValueError('inputs must have shape (number of inputs, network input width)')
    if activation not in {'tanh', 'relu', 'sigmoid'}:
        raise ValueError('Unsupported legacy activation')
    activation_class = {'tanh': modules.Tanh, 'relu': modules.ReLU, 'sigmoid': modules.Sigmoid}[activation]

    class RecordingDiscretize(modules.Discretize):
        def forward_approx(self, distribution, bound):
            discrete, next_bound = super().forward_approx(distribution, bound)
            self.actual_signature_points = int(discrete.num_components)
            return discrete, next_bound

    path_length = inputs.shape[0]
    common = dict(path_length=path_length, size_gmm=max_components, output_gmm=True,
                  compute_ws=True, softmax_disabled=True)
    sequence = []
    discretizers = []
    for index, values in enumerate(parameters):
        linear = modules.Linear(in_features=values['weight_mu'].shape[1],
                                out_features=values['weight_mu'].shape[0],
                                output_layer=index == len(parameters) - 1, **common)
        with torch.no_grad():
            for name, value in values.items():
                getattr(linear, name).copy_(value)
        sequence.append(linear)
        if index < len(parameters) - 1:
            sequence.append(activation_class(**common))
            discretizer = RecordingDiscretize(disc_type='grid', nr_signature_points=signature_budget, **common)
            sequence.append(discretizer)
            discretizers.append(discretizer)
    model = modules.Sequential(*sequence, in_features=inputs.shape[1],
                               out_features=parameters[-1]['weight_mu'].shape[0],
                               nr_layers=len(parameters) - 1, task_type='regression', **common)
    model.eval()
    with torch.no_grad():
        distribution, bound = model.forward_approx(torch.tensor(inputs, dtype=torch.float32).unsqueeze(0))
    weights = distribution.mixture_distribution.probs[0].double().numpy()
    means = distribution.component_distribution.loc[0].double().numpy()
    covariances = distribution.component_distribution.covariance_matrix[0].double().numpy()
    mixture = GaussianMixture(weights, means, covariances)
    return LegacyApproximation(
        mixture=mixture,
        error_bound=None if bound is None else float(bound.clamp_min(0).sqrt().mean()),
        signature_points=[module.actual_signature_points for module in discretizers],
    )
