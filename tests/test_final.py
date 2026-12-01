from copy import deepcopy
import unittest

from warehouse.final import ReleaseWarehouse, audit, cases, checked_protocol, episode
from warehouse.layout import DEVELOPMENT_LAYOUTS
from warehouse.stress import TRANSFER_MAPS


class ReleaseProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = checked_protocol()

    def test_final_maps_and_seeds_are_separate(self):
        previous = set(DEVELOPMENT_LAYOUTS.values()) | set(TRANSFER_MAPS.values())
        for rows in self.protocol["layouts"].values():
            self.assertNotIn(tuple(rows), previous)
        self.assertEqual(len(set(cases(self.protocol))), 64)
        self.assertTrue(all(2000 <= seed < 10000 for seed in self.protocol["seeds"]))

    def test_exchange_pairs_share_a_release_and_reverse_direction(self):
        env = ReleaseWarehouse(self.protocol, "columns", "exchange", "dense", False)
        env.reset(seed=51)
        for first, second in zip(env._schedule[::2], env._schedule[1::2], strict=True):
            self.assertEqual((first.release, first.pickup, first.dropoff),
                             (second.release, second.dropoff, second.pickup))

    def test_shift_changes_direction_halfway(self):
        env = ReleaseWarehouse(self.protocol, "cut-through", "shift", "moderate", False)
        env.reset(seed=52)
        for job in env._schedule:
            self.assertEqual(job.pickup[0] < job.dropoff[0], job.id < env.jobs // 2)

    def test_outage_boundaries(self):
        env = ReleaseWarehouse(self.protocol, "columns", "shift", "dense", True)
        for tick, expected in ((59, ()), (60, (4,)), (83, (4,)), (84, ())):
            env.tick = tick
            self.assertEqual(env.disabled_robots(), expected)

    def test_audit_rejects_duplicate_missing_unpaired_and_miscounted_episodes(self):
        protocol = dict(self.protocol, layouts={"columns": self.protocol["layouts"]["columns"]},
                        generators=["exchange"], loads={"dense": [5, 2]}, seeds=[53], actors={})
        rows = [episode(protocol, spec, "reserved", {}) for spec in cases(protocol)]
        audit(protocol, rows)
        for bad in (rows * 2, rows[:1]):
            with self.assertRaises(ValueError):
                audit(protocol, bad)
        for field, new_value in (("scenario_sha256", "different"), ("offered", 23),
                                ("down_ticks", 0), ("collisions", 1)):
            bad = deepcopy(rows)
            bad[1][field] = new_value
            with self.assertRaises(ValueError):
                audit(protocol, bad)
