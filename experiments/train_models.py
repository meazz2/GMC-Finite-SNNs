"""Reproducible three-seed mean-field variational dataset study."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from threadpoolctl import threadpool_limits
from gaussian_snn.datasets import prepare_dataset
from gaussian_snn.training import default_config, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['mnist', 'fashion_mnist', 'optdigits', 'energy', 'concrete'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.datasets:
            bundle = prepare_dataset(name)
            for seed in args.seeds:
                directory = ROOT / 'results_paper' / 'models' / name / f'seed_{seed}'
                print(f'Training {name} seed={seed}', flush=True)
                metadata = train_model(bundle, default_config(name, seed), directory)
                print(f'Completed {name} seed={seed}: best epoch {metadata["best_epoch"]}', flush=True)


if __name__ == '__main__':
    main()
