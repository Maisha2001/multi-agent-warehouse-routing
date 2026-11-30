"""Train a shared multi-robot actor and local value function on CPU."""
import argparse
import json
import time
from pathlib import Path

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .env import Warehouse
from .policy import NEIGHBOR, features, sample, save_checkpoint


class ActorCritic(nn.Module):
    @nn.compact
    def __call__(self, x):
        hidden = jnp.tanh(nn.Dense(64, name="hidden")(x))
        logits = nn.Dense(5, name="actor")(hidden)
        logits = jnp.where(x[..., jnp.array(NEIGHBOR)] < 0, -1e9, logits)
        value = nn.Dense(1, name="critic")(hidden).squeeze(-1)
        return logits, value


model = ActorCritic()
optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.001))


@jax.jit
def predict(params, x):
    logits, value = model.apply({"params": params}, x)
    return jax.nn.softmax(logits), value


def advantages(rewards, values, alive, bootstrap):
    result = np.empty_like(values)
    tail = np.zeros_like(bootstrap)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + 0.97 * alive[t] * bootstrap - values[t]
        tail = delta + 0.97 * 0.9 * alive[t] * tail
        result[t] = tail
        bootstrap = values[t]
    return result


@jax.jit
def update(params, state, x, actions, adv, returns):
    def loss(weights):
        logits, values = model.apply({"params": weights}, x)
        logp = jax.nn.log_softmax(logits)
        chosen = jnp.take_along_axis(logp, actions[..., None], axis=-1)[..., 0]
        norm = (adv - adv.mean()) / (adv.std() + 1e-6)
        entropy = -jnp.sum(jax.nn.softmax(logits) * logp, axis=-1).mean()
        return -(chosen * norm).mean() + 0.25 * jnp.square(returns - values).mean() - 0.02 * entropy
    objective, grads = jax.value_and_grad(loss)(params)
    changes, state = optimizer.update(grads, state, params)
    return optax.apply_updates(params, changes), state, objective


REWARDS = {
    "full": (0.2, 0.12),
    "no_pickup": (0.0, 0.12),
    "no_distance": (0.2, 0.0),
    "deliveries_only": (0.0, 0.0),
}


def shaped_step(env, actions, reward="full"):
    pickup_weight, distance_weight = REWARDS[reward]
    goals = [env.target(i) for i in range(env.robots)]
    busy = [job is not None for job in env.assignments]
    before = env.positions.copy()
    obs, deliveries, terminated, truncated, info = env.step(actions)
    team = deliveries + pickup_weight * len(info["picked"])
    rewards = []
    for i, (r, c) in enumerate(goals):
        old = abs(before[i][0]-r) + abs(before[i][1]-c)
        new = abs(env.positions[i][0]-r) + abs(env.positions[i][1]-c)
        rewards.append(team + (distance_weight * (old-new) if busy[i] else 0))
    return obs, rewards, terminated or truncated, int(deliveries)


def train(seed, updates, destination, *, intervals=(3,), save_stages=False, reward="full"):
    if reward not in REWARDS:
        raise ValueError("unknown reward configuration")
    if updates < 1 or seed < 0:
        raise ValueError("expected positive updates and nonnegative seed")
    if not intervals or any(i < 1 for i in intervals) or updates % len(intervals):
        raise ValueError("stages need positive intervals and equally divisible updates")
    stage_length = updates // len(intervals)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    envs = [Warehouse(layout=("parallel", "crossdock")[i % 2], robots=4, interval=intervals[0]) for i in range(6)]
    starts = np.random.SeedSequence([seed, 1000]).spawn(len(envs) + 1)
    scenario_rngs = [np.random.default_rng(s) for s in starts[:-1]]
    action_rng = np.random.default_rng(starts[-1])

    def reset(i):
        return envs[i].reset(seed=int(scenario_rngs[i].integers(10000, 2**31)))[0]

    obs = np.stack([reset(i) for i in range(len(envs))])
    params = model.init(jax.random.PRNGKey(seed), features(obs))["params"]
    state = optimizer.init(params)
    if save_stages:
        save_checkpoint(destination / "update-000.npz", params)
    curve = []
    for step in range(updates):
        stage = step // stage_length
        boundary = (step + 1) % stage_length == 0 and step + 1 < updates
        xs, choices, rewards, values, continuation = [], [], [], [], []
        jobs = 0
        for tick in range(32):
            x = features(obs)
            probs, val = predict(params, x)
            actions = sample(np.asarray(probs), action_rng)
            outcomes = [shaped_step(env, act, reward) for env, act in zip(envs, actions, strict=True)]
            xs.append(x)
            choices.append(actions)
            rewards.append([row[1] for row in outcomes])
            values.append(np.asarray(val))
            reset_stage = boundary and tick == 31
            continuation.append([[float(not (row[2] or reset_stage))] for row in outcomes])
            jobs += sum(row[3] for row in outcomes)
            if reset_stage:
                for env in envs:
                    env.interval = intervals[stage + 1]
            obs = np.stack([reset(i) if row[2] or reset_stage else row[0] for i, row in enumerate(outcomes)])
        values = np.asarray(values)
        _, last = predict(params, features(obs))
        adv = advantages(np.asarray(rewards, np.float32), values, np.asarray(continuation, np.float32), np.asarray(last))
        params, state, loss = update(params, state, np.asarray(xs), np.asarray(choices), adv, adv + values)
        objective = float(loss)
        if not np.isfinite(objective):
            raise RuntimeError("nonfinite training loss")
        curve.append({"update": step+1, "interval": intervals[stage], "deliveries": jobs, "loss": objective})
        if boundary and save_stages:
            save_checkpoint(destination / f"update-{step+1:03d}.npz", params)
    save_checkpoint(destination / "policy.npz", params)
    manifest = dict(seed=seed, reward=reward, updates=updates, intervals=list(intervals), environments=6, rollout_steps=32, robots=4,
                    backend=jax.default_backend(), robot_decisions=updates*6*32*4,
                    seconds=round(time.perf_counter()-started, 3), curve=curve)
    (destination / "training.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = train(args.seed, args.updates, args.output)
    print({key: value for key, value in result.items() if key != "curve"})


if __name__ == "__main__":
    main()
