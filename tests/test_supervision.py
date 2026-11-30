import itertools
import unittest

from warehouse.dispatch import Job
from warehouse.env import Warehouse
from warehouse.layout import Layout
from warehouse.motion import resolve
from warehouse.supervision import TrafficSupervisor, constrain
from warehouse.train import shaped_step


class SupervisionTests(unittest.TestCase):
    def test_every_constrained_triple_is_accepted_by_simulator(self):
        layout = Layout(("S..", "..S"))
        for positions in itertools.combinations(layout.floor, 3):
            for proposals in itertools.product(range(5), repeat=3):
                actions, _ = constrain(layout, positions, proposals, 0)
                after, conflicts, walls = resolve(layout, positions, actions)
                self.assertEqual((conflicts, walls, len(set(after))), (0, 0, 3))

    def test_contested_cell_rotates_priority(self):
        args = Layout(("S.S",)), [(0, 0), (0, 2)], [2, 4]
        self.assertEqual(constrain(*args, 0), ([2, 0], {"contested": 1}))
        self.assertEqual(constrain(*args, 1), ([0, 4], {"contested": 1}))

    def test_swaps_and_out_of_range_actions(self):
        layout = Layout(("S.S",))
        self.assertEqual(constrain(layout, [(0,0),(0,1)], [2,4], 0), ([0,0], {"occupied":2}))
        with self.assertRaises(ValueError):
            constrain(layout, [(0,0)], [-1], 0)

    def test_recovery_trigger_and_duration(self):
        env = Warehouse(robots=1)
        env.reset(seed=91)
        traffic = TrafficSupervisor(recover=True, patience=2, duration=3)
        for tick in range(5):
            env.tick = tick
            traffic.actions(env, [0])
        self.assertEqual((traffic.stats["triggers"], traffic.stats["recovery_ticks"]), (1,3))
        env.tick = 5
        self.assertEqual(traffic.actions(env,[0]), [0])

    def test_new_job_does_not_inherit_stall(self):
        env = Warehouse(robots=1)
        env.reset(seed=91)
        traffic = TrafficSupervisor(recover=True, patience=2)
        traffic.actions(env,[0])
        env.tick = 3
        j = env.assignments[0]
        env.assignments[0] = Job(999, 3, j.pickup, j.dropoff)
        self.assertEqual(traffic.actions(env,[0]), [0])
        self.assertEqual(traffic.stats["triggers"], 0)

    def test_reward_components_use_pre_step_target(self):
        for reward, expected in (("full", .32), ("no_distance", .2),
                                 ("no_pickup", .12), ("deliveries_only", 0)):
            env = Warehouse(robots=1, jobs=1)
            env.reset(seed=4)
            env.positions = [(1,2)]
            env.assignments = [Job(0,0,(1,1),(1,9))]
            _, rewards, _, _ = shaped_step(env,[4],reward)
            self.assertAlmostEqual(rewards[0], expected)
