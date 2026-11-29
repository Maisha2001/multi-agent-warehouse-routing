import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np

from warehouse.env import Warehouse
from warehouse.policy import Policy, features, save_checkpoint, validate
from warehouse.train import advantages, model, predict, shaped_step, train


class PolicyTests(unittest.TestCase):
    def test_encoding_is_bounded_and_preserves_observation(self):
        raw, _ = Warehouse().reset(seed=11)
        saved = raw.copy()
        encoded = features(raw)
        self.assertLessEqual(np.abs(encoded).max(), 1)
        np.testing.assert_array_equal(raw, saved)

    def test_checkpoint_matches_flax_and_uses_only_own_observation(self):
        obs, _ = Warehouse().reset(seed=5)
        params = model.init(jax.random.PRNGKey(9), features(obs))["params"]
        probs, _ = predict(params, features(obs))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"policy.npz"
            save_checkpoint(path, params)
            actor = Policy.load(path)
        np.testing.assert_allclose(actor.probabilities(obs), probs, atol=2e-6)
        changed = obs.copy()
        changed[1:] = 0
        np.testing.assert_array_equal(actor.probabilities(obs)[0], actor.probabilities(changed)[0])
        self.assertEqual(actor.controller(7)(obs), actor.controller(7)(obs))

    def test_masked_moves_have_zero_probability(self):
        obs = np.zeros((1, 28), np.int32)
        obs[0, [7, 13, 17, 11]] = -1
        params = model.init(jax.random.PRNGKey(1), features(obs))["params"]
        probs, _ = predict(params, features(obs))
        np.testing.assert_array_equal(probs, [[1, 0, 0, 0, 0]])

    def test_invalid_checkpoint_fails_closed(self):
        with self.assertRaises(ValueError):
            validate({})

    def test_return_stops_at_reset_and_bootstraps_fragment(self):
        values = np.zeros((2, 1, 1), np.float32)
        adv = advantages(np.array([[[1]], [[2]]]), values, np.array([[[0]], [[1]]]), np.array([[3]]))
        np.testing.assert_allclose(adv.ravel(), [1, 2 + 0.97*3])

    def test_shared_delivery_reward_reaches_other_robot(self):
        env = Warehouse(robots=2, jobs=1)
        env.reset(seed=2)
        assigned = next(i for i, job in enumerate(env.assignments) if job is not None)
        env.loaded[assigned] = True
        env.positions[assigned] = env.target(assigned)
        _, rewards, done, deliveries = shaped_step(env, [0, 0])
        self.assertTrue(done)
        self.assertEqual((deliveries, rewards), (1, [1.0, 1.0]))

    def test_training_updates_weights_and_writes_finite_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"trial"
            result = train(4, 2, path)
            actor = Policy.load(path/"policy.npz")
            init = model.init(jax.random.PRNGKey(4), np.zeros((1, 28), np.float32))["params"]
            self.assertFalse(np.array_equal(init["actor"]["kernel"], actor.weights["actor_kernel"]))
            self.assertEqual(result["robot_decisions"], 2*32*6*4)
            self.assertTrue(all(np.isfinite(r["loss"]) for r in result["curve"]))
