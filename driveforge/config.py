"""Named sampler configurations and the default selection pipeline.

The configurations live in configs/sampling.yaml so the experiments and the
default pipeline are defined in one readable place. This module turns them
into SamplerConfig objects and picks the default selector implementation:
the CUDA selector when a GPU is available, otherwise the fast NumPy one.
Both return exactly the rows of the reference sampling.select_points.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .sampling import SamplerConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _sampler(entry):
    # YAML has no tuples; SamplerConfig compares and hashes by value, so lists become tuples.
    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in entry.items()}
    return SamplerConfig(**fields)


@lru_cache(maxsize=None)
def _load(name):
    import yaml
    path = CONFIG_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing configuration file {path}")
    return yaml.safe_load(path.read_text())


def sampler_configs(experiment):
    """The SamplerConfig list of one experiment in configs/sampling.yaml, in file order."""
    experiments = _load("sampling.yaml")["experiments"]
    if experiment not in experiments:
        raise KeyError(f"Unknown experiment {experiment!r}; expected one of {sorted(experiments)}")
    return tuple(_sampler(entry) for entry in experiments[experiment])


def evaluation_protocols():
    return _load("evaluation.yaml")


DEFAULT_CONFIG = _sampler(_load("sampling.yaml")["default"])
DEFAULT_SEED = int(_load("sampling.yaml")["default_seed"])


def default_selector(device=None):
    """Return select(points, seed=DEFAULT_SEED) -> sorted row indices for the default configuration.

    device=None uses CUDA when PyTorch sees a GPU and the fast NumPy selector
    otherwise; "cpu" forces NumPy and "cuda" forces the GPU.
    """
    from .fast_sampling import TorchSelector, select_points_fast

    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    if device == "cpu":
        def select(points, seed=DEFAULT_SEED):
            return select_points_fast(points, DEFAULT_CONFIG, seed)
        return select

    gpu = TorchSelector(device)

    def select(points, seed=DEFAULT_SEED):
        return gpu(points, DEFAULT_CONFIG, seed)
    return select


def reduce_cloud(points, seed=DEFAULT_SEED, select=None):
    """The default 25% input: the selected rows of points, all five features unchanged."""
    from .contracts import budget, select_rows

    select = select or default_selector()
    return select_rows(points, np.asarray(select(points, seed)), budget(len(points)))
