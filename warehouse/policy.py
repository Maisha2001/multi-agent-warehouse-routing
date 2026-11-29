"""Portable inference for the parameter-shared warehouse actor."""
from pathlib import Path

import numpy as np


SHAPES = {
    "hidden_kernel": (28, 64), "hidden_bias": (64,),
    "actor_kernel": (64, 5), "actor_bias": (5,),
    "critic_kernel": (64, 1), "critic_bias": (1,),
}
# Wait, north, east, south, west in the centered, row-major observation.
NEIGHBOR = (12, 7, 13, 17, 11)


def features(observation):
    values = np.asarray(observation, dtype=np.float32).copy()
    if values.shape[-1] != 28:
        raise ValueError("expected 28 observation features")
    values[..., 25:27] = np.tanh(values[..., 25:27] / 4)
    values[..., 27] /= 2
    return values


def sample(probabilities, rng):
    cumulative = np.cumsum(probabilities, axis=-1, dtype=np.float64)
    # Normalize the final CDF endpoint to accommodate floating point roundoff.
    draws = rng.random(probabilities.shape[:-1] + (1,)) * cumulative[..., -1:]
    return (draws >= cumulative).sum(axis=-1).astype(np.int32)


def save_checkpoint(path, params):
    arrays = {f"{layer}_{key}": np.asarray(value, dtype=np.float32)
              for layer, block in params.items() for key, value in block.items()}
    validate(arrays)
    np.savez_compressed(path, **arrays)


def validate(weights):
    if set(weights) != set(SHAPES):
        raise ValueError("unexpected checkpoint fields")
    for name, shape in SHAPES.items():
        array = weights[name]
        if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"invalid parameter {name}")


class Policy:
    def __init__(self, weights):
        validate(weights)
        self.weights = weights

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as archive:
            return cls({name: archive[name] for name in archive.files})

    def probabilities(self, observation):
        x = features(observation)
        w = self.weights
        h = np.tanh(x @ w["hidden_kernel"] + w["hidden_bias"])
        logits = h @ w["actor_kernel"] + w["actor_bias"]
        logits = np.where(x[..., NEIGHBOR] < 0, -1e9, logits)
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def controller(self, seed):
        rng = np.random.default_rng(seed)

        def act(observation):
            return sample(self.probabilities(observation), rng).tolist()

        return act
