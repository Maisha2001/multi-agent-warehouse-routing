import json
import tempfile
import unittest
from pathlib import Path

from warehouse.curriculum import compare, weight_file
from warehouse.policy import Policy
from warehouse.train import train


class CurriculumTests(unittest.TestCase):
    def test_invalid_stage_lengths_fail_before_output_is_created(self):
        with tempfile.TemporaryDirectory() as parent:
            for intervals in ((), (3, 0), (3, 4, 5)):
                dest = Path(parent)/"invalid"
                with self.assertRaises(ValueError):
                    train(3, 2, dest, intervals=intervals)
                self.assertFalse(dest.exists())

    def test_stages_record_equal_budget_and_restorable_checkpoints(self):
        with tempfile.TemporaryDirectory() as parent:
            dest = Path(parent)/"trial"
            train(3, 3, dest, intervals=(9, 6, 3), save_stages=True)
            run = json.loads((dest/"training.json").read_text())
            self.assertEqual(run["robot_decisions"], 3*6*32*4)
            self.assertEqual([r["interval"] for r in run["curve"]], [9, 6, 3])
            for step in (0, 1, 2):
                Policy.load(weight_file(dest, step))
            Policy.load(dest/"policy.npz")

    def test_duplicate_planner_workloads_rejected(self):
        row = dict(controller="reserved", layout="parallel", robots=4, interval=3, seed=0)
        with self.assertRaisesRegex(ValueError, "distinct"):
            compare(Path("."), {"episodes": [row] * 40})
