import itertools
import unittest

from warehouse.layout import Layout
from warehouse.motion import resolve


class MotionTests(unittest.TestCase):
    layout = Layout(("S..", "..S"))

    def assert_moves(self, before, actions, after, conflicts=0, walls=0):
        self.assertEqual(resolve(self.layout, before, actions), (after, conflicts, walls))

    def test_distinct_entrants_rejected(self):
        self.assert_moves([(0, 0), (0, 2)], [2, 4], [(0, 0), (0, 2)], 2)

    def test_head_on_swap_rejected(self):
        self.assert_moves([(0, 0), (0, 1)], [2, 4], [(0, 0), (0, 1)], 2)

    def test_follower_can_move_into_vacated_cell(self):
        self.assert_moves([(0, 0), (0, 1)], [2, 2], [(0, 1), (0, 2)])

    def test_stationary_block_propagates(self):
        self.assert_moves([(0, 0), (0, 1), (0, 2)], [2, 2, 0], [(0, 0), (0, 1), (0, 2)], 2)

    def test_wall_rejection_propagates(self):
        self.assert_moves([(0, 0), (0, 1), (0, 2)], [2, 2, 2], [(0, 0), (0, 1), (0, 2)], 2, 1)

    def test_rotation_allowed(self):
        self.assert_moves([(0, 0), (0, 1), (1, 1), (1, 0)], [2, 3, 4, 1],
                          [(0, 1), (1, 1), (1, 0), (0, 0)])

    def test_all_three_robot_actions_on_small_floor(self):
        for starts in itertools.combinations(self.layout.floor, 3):
            for actions in itertools.product(range(5), repeat=3):
                final, _, _ = resolve(self.layout, starts, actions)
                self.assertEqual(len(set(final)), 3)
                for i, (old, new) in enumerate(zip(starts, final)):
                    self.assertTrue(self.layout.open(new))
                    self.assertLessEqual(abs(old[0]-new[0]) + abs(old[1]-new[1]), 1)
                    for j in range(i):
                        self.assertFalse(old == final[j] and new == starts[j])
