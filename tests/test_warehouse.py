import unittest

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from warehouse.dispatch import Job, dispatch
from warehouse.env import Warehouse
from warehouse.evaluate import episode
from warehouse.layout import Layout
from warehouse.planners import first_move, independent, reserved


class WarehouseTests(unittest.TestCase):
    def test_gym_contract(self):
        check_env(Warehouse(), skip_render_check=True)

    def test_invalid_action_is_atomic(self):
        env = Warehouse()
        env.reset(seed=7)
        starts = env.positions.copy()
        for action in ([0.5]*4, [1]*3, [0, 0, 0, 5]):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual((env.positions, env.tick), (starts, 0))

    def test_disconnected_layout_rejected(self):
        with self.assertRaises(ValueError):
            Layout(("S.#S",))

    def test_oldest_jobs_get_minimum_cost_assignment(self):
        layout = Layout(("S...S",))
        jobs = [Job(0, 0, (0, 4), (0, 0)), Job(1, 0, (0, 0), (0, 4)), Job(2, 0, (0, 0), (0, 4))]
        active = [None, None]
        dispatch(layout, [(0, 1), (0, 3)], active, jobs)
        self.assertEqual([j.id for j in active], [1, 0])
        self.assertEqual([j.id for j in jobs], [2])

    def test_closest_free_robot_can_be_last(self):
        job = Job(0, 0, (0, 4), (0, 0))
        slots = [None, None]
        dispatch(Layout(("S...S",)), [(0, 0), (0, 4)], slots, [job])
        self.assertEqual(slots, [None, job])

    def test_pickup_precedes_distinct_delivery(self):
        env = Warehouse(robots=1, jobs=1)
        env.reset(seed=1)
        events = []
        while not env.finished:
            _, reward, terminated, truncated, info = env.step(reserved(env))
            self.assertEqual(reward, len(info["delivered"]))
            events.extend(("pickup", n) for n in info["picked"])
            events.extend(("delivery", n) for n in info["delivered"])
        self.assertEqual(events, [("pickup", 0), ("delivery", 0)])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        with self.assertRaises(gym.error.ResetNeeded):
            env.step([0])

    def test_horizon_censors_unfinished_jobs(self):
        env = Warehouse(robots=2, jobs=3, horizon=1)
        env.reset(seed=3)
        _, _, terminated, truncated, _ = env.step([0, 0])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(env.delivered, 0)

    def test_release_changes_queue_only_at_arrival(self):
        env = Warehouse(robots=1, jobs=3, interval=3)
        env.reset(seed=5)
        schedule = env._schedule.copy()
        self.assertEqual(env.released, 1)
        while env.tick < schedule[-1].release:
            env.step([0])
            self.assertEqual(env.released, sum(j.release <= env.tick for j in schedule))
        self.assertEqual([j.id for j in env.pending], [1, 2])

    def test_future_jobs_do_not_change_observations_or_routes(self):
        left = Warehouse()
        right = Warehouse()
        left.reset(seed=44)
        right.reset(seed=44)
        for i, job in enumerate(right._schedule[1:], 1):
            right._schedule[i] = Job(job.id, job.release + 10, job.dropoff, job.pickup)
        for _ in range(left._schedule[1].release):
            np.testing.assert_array_equal(left._observe(), right._observe())
            self.assertEqual(reserved(left), reserved(right))
            self.assertEqual(independent(left), independent(right))
            left.step(reserved(left))
            right.step(reserved(right))

    def test_path_takes_detour_and_waits_for_blocked_goal(self):
        layout = Layout(("S.S", "..."))
        self.assertEqual(first_move(layout, (0, 0), (0, 2), {(0, 1)}), 3)
        self.assertEqual(first_move(layout, (0, 0), (0, 1), {(0, 1)}), 0)

    def test_replay_and_pairing(self):
        args = ("parallel", 4, 3, 90)
        a = episode(*args, "reserved")
        self.assertEqual(a, episode(*args, "reserved"))
        b = episode(*args, "independent")
        self.assertEqual(a["scenario_sha256"], b["scenario_sha256"])
        self.assertNotEqual(a["trace_sha256"], b["trace_sha256"])
        self.assertEqual(a["collisions"], 0)
