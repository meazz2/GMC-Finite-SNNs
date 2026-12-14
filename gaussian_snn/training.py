"""Mean-field variational training for the full-paper experiments.

The objective is the expected negative log likelihood per training example plus
KL(q||p)/N. Local reparameterization gives unbiased per-example likelihood
gradients; it deliberately does not generate joint stochastic function paths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .distributions import GaussianAffine


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normal_kl(mean, std, prior_std):
    """Summed KL of independent N(mean,std^2) to fixed N(0,prior_std^2)."""
    return (torch.log(prior_std / std) + (std.square() + mean.square())
            / (2 * prior_std**2) - 0.5).sum()


def inverse_softplus(x):
    return x + torch.log(-torch.expm1(-x))


class VariationalLinear(nn.Module):
    def __init__(self, inputs, outputs, initial_std_fraction=0.05, std_floor=1e-6):
        super().__init__()
        self.std_floor = std_floor
        self.register_buffer('weight_prior_std', torch.tensor((2 / inputs)**0.5))
        self.register_buffer('bias_prior_std', torch.tensor(1.0))
        self.weight_mean = nn.Parameter(torch.empty(outputs, inputs))
        self.bias_mean = nn.Parameter(torch.zeros(outputs))
        nn.init.uniform_(self.weight_mean, -inputs**-0.5, inputs**-0.5)
        self.weight_rho = nn.Parameter(inverse_softplus(torch.full_like(
            self.weight_mean, initial_std_fraction * self.weight_prior_std - std_floor)))
        self.bias_rho = nn.Parameter(inverse_softplus(torch.full_like(
            self.bias_mean, initial_std_fraction - std_floor)))

    @property
    def weight_std(self):
        return F.softplus(self.weight_rho) + self.std_floor

    @property
    def bias_std(self):
        return F.softplus(self.bias_rho) + self.std_floor

    def forward(self, x, generator=None):
        mean = F.linear(x, self.weight_mean, self.bias_mean)
        variance = F.linear(x.square(), self.weight_std.square(), self.bias_std.square())
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        return mean + variance.sqrt() * noise

    def kl(self):
        return normal_kl(self.weight_mean, self.weight_std, self.weight_prior_std) + normal_kl(
            self.bias_mean, self.bias_std, self.bias_prior_std)


class VariationalMLP(nn.Module):
    def __init__(self, widths, task, initial_std_fraction=0.05, std_floor=1e-6):
        super().__init__()
        if task not in ('classification', 'regression'):
            raise ValueError('Unknown task')
        self.widths, self.task = list(widths), task
        self.layers = nn.ModuleList([VariationalLinear(a, b, initial_std_fraction, std_floor)
                                    for a, b in zip(widths[:-1], widths[1:])])
        if task == 'regression':
            self.noise_rho = nn.Parameter(inverse_softplus(torch.full((widths[-1],), 0.1 - 1e-4)))
        else:
            self.register_parameter('noise_rho', None)

    @property
    def observation_std(self):
        return None if self.noise_rho is None else F.softplus(self.noise_rho) + 1e-4

    def forward(self, x, generator=None):
        for index, layer in enumerate(self.layers):
            x = layer(F.relu(x) if index else x, generator=generator)
        return x

    def kl(self):
        return sum(layer.kl() for layer in self.layers)

    def expected_nll_sample(self, output, target):
        if self.task == 'classification':
            return F.cross_entropy(output, target)
        std = self.observation_std
        return (0.5 * ((target - output) / std).square() + torch.log(std)
                + 0.5 * np.log(2 * np.pi)).sum(-1).mean()

    def to_gaussian_layers(self):
        return [GaussianAffine(
            weight_mean=layer.weight_mean.detach().cpu().double().numpy(),
            bias_mean=layer.bias_mean.detach().cpu().double().numpy(),
            weight_variance=layer.weight_std.detach().cpu().double().numpy()**2,
            bias_variance=layer.bias_std.detach().cpu().double().numpy()**2,
            activation='identity' if index == 0 else 'relu')
            for index, layer in enumerate(self.layers)]


@dataclass(frozen=True)
class TrainingConfig:
    hidden_width: int
    max_epochs: int
    batch_size: int
    validation_every: int
    patience: int = 10
    learning_rate: float = 0.001
    hidden_layers: int = 2
    validation_samples: int = 32
    initial_std_fraction: float = 0.05
    std_floor: float = 1e-6
    seed: int = 0
    validation_seed: int = 810000


def default_config(name, seed):
    if name in ('mnist', 'fashion_mnist'):
        return TrainingConfig(64, 40, 512, 2, seed=seed)
    if name == 'optdigits':
        return TrainingConfig(32, 200, 128, 5, seed=seed)
    if name in ('energy', 'concrete'):
        return TrainingConfig(32, 800, 64, 10, patience=15, seed=seed)
    raise ValueError(name)


@torch.no_grad()
def validation_nll(model, x, y, samples=32, seed=810000, batch_size=256):
    """Predictive NLL, using a separate, reset generator; no training RNG use."""
    generator = torch.Generator(device=x.device).manual_seed(seed)
    total = 0.0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start+batch_size], y[start:start+batch_size]
        draws = model(xb.unsqueeze(0).expand(samples, -1, -1), generator)
        if model.task == 'classification':
            log_probs = F.log_softmax(draws, -1)
            log_likelihood = log_probs.gather(-1, yb[None, :, None].expand(samples, -1, 1)).squeeze(-1)
        else:
            std = model.observation_std
            log_likelihood = -(0.5 * ((yb[None] - draws) / std).square()
                               + torch.log(std) + 0.5*np.log(2*np.pi)).sum(-1)
        total += float(-(torch.logsumexp(log_likelihood, dim=0) - np.log(samples)).sum())
    return total / len(x)


def export_posterior(model, path):
    arrays = {'widths': np.asarray(model.widths), 'task': np.asarray(model.task)}
    for i, layer in enumerate(model.to_gaussian_layers()):
        for key in ('weight_mean', 'weight_variance', 'bias_mean', 'bias_variance'):
            arrays[f'{key}_{i}'] = getattr(layer, key)
    if model.observation_std is not None:
        arrays['observation_std'] = model.observation_std.detach().cpu().double().numpy()
    np.savez(path, **arrays)


def load_posterior(path):
    with np.load(path, allow_pickle=False) as data:
        layers = [GaussianAffine(**{key: data[f'{key}_{i}'] for key in (
            'weight_mean', 'weight_variance', 'bias_mean', 'bias_variance')},
            activation='identity' if i == 0 else 'relu') for i in range(len(data['widths']) - 1)]
        task = str(data['task'])
        noise = data['observation_std'].copy() if 'observation_std' in data else None
    return layers, task, noise


def train_model(bundle, config, output_dir):
    """Train on fit data, choose checkpoint solely by predictive validation NLL."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(config)
    identity = dict(training=config_dict, dataset=bundle.metadata,
                    training_module_sha256=digest(__file__), torch=torch.__version__,
                    prior='independent zero-mean Gaussian; weight std sqrt(2/fan_in); bias std 1',
                    objective='mean expected NLL + KL(q||p)/fit_training_count; beta=1',
                    observation_noise='regression only: learned per-output homoscedastic std, softplus+1e-4; initial 0.1 in standardized target units')
    metadata_path = output_dir / 'metadata.json'
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text())
        if old['identity'] != identity:
            raise ValueError(f'Existing checkpoint configuration differs: {output_dir}')
        for filename, key in [('posterior.npz', 'posterior_sha256'),
                              ('state.pt', 'state_sha256'), ('history.json', 'history_sha256')]:
            if old[key] != digest(output_dir / filename):
                raise ValueError(f'Checkpoint integrity failure: {filename}')
        return old
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = VariationalMLP([bundle.x_train.shape[1]] + [config.hidden_width]*config.hidden_layers
                           + [bundle.output_width], bundle.task,
                           config.initial_std_fraction, config.std_floor)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    x = torch.as_tensor(bundle.x_train, dtype=torch.float32)
    y = torch.as_tensor(bundle.y_train, dtype=torch.long if bundle.task == 'classification' else torch.float32)
    xv = torch.as_tensor(bundle.x_val, dtype=torch.float32)
    yv = torch.as_tensor(bundle.y_val, dtype=y.dtype)
    history, best, best_epoch, stale, best_state = [], float('inf'), 0, 0, None
    started = perf_counter()
    for epoch in range(1, config.max_epochs+1):
        order = torch.randperm(len(x))
        nll_sum = kl_sum = objective_sum = 0.0
        for ids in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            nll = model.expected_nll_sample(model(x[ids]), y[ids])
            kl_per_n = model.kl() / len(x)
            objective = nll + kl_per_n
            if not torch.isfinite(objective):
                raise RuntimeError(f'Nonfinite training objective at epoch {epoch}')
            objective.backward()
            optimizer.step()
            nll_sum += float(nll.detach()) * len(ids)
            kl_sum += float(kl_per_n.detach()) * len(ids)
            objective_sum += float(objective.detach()) * len(ids)
        row = dict(epoch=epoch, expected_training_nll=nll_sum/len(x), kl_per_training_point=kl_sum/len(x),
                   objective=objective_sum/len(x), elapsed_seconds=perf_counter()-started)
        if epoch % config.validation_every == 0 or epoch == config.max_epochs:
            val = validation_nll(model, xv, yv, config.validation_samples, config.validation_seed)
            row['validation_predictive_nll_standardized'] = val
            if val < best:
                best, best_epoch, stale = val, epoch, 0
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            print(f'{output_dir.name} epoch={epoch} objective={row["objective"]:.5f} valNLL={val:.5f} best={best_epoch}', flush=True)
        history.append(row)
        (output_dir / 'history.json').write_text(json.dumps(history, indent=2, allow_nan=False))
        if stale >= config.patience:
            break
    if best_state is None:
        raise RuntimeError('No validation checkpoint')
    model.load_state_dict(best_state)
    export_posterior(model, output_dir / 'posterior.npz')
    torch.save(model.state_dict(), output_dir / 'state.pt')
    metadata = dict(identity=identity, best_epoch=best_epoch, completed_epochs=epoch,
                    best_validation_predictive_nll_standardized=best,
                    training_seconds=perf_counter()-started, posterior_sha256=digest(output_dir/'posterior.npz'),
                    state_sha256=digest(output_dir/'state.pt'), history_sha256=digest(output_dir/'history.json'),
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    fit_training_count=len(x), validation_count=len(xv),
                    architecture=model.widths, seed=config.seed,
                    observation_std_standardized=None if model.observation_std is None else model.observation_std.detach().tolist(),
                    observation_std_raw=None if model.observation_std is None else (model.observation_std.detach().numpy()*bundle.y_scale).tolist())
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return metadata
