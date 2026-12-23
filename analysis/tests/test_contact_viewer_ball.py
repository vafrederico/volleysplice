import unittest

from analysis.contact_viewer.ball import trajectory


class BallOverlayTests(unittest.TestCase):
    def test_path_ignores_distant_distractor(self):
        rows = [[(10*t, 80, .68)] for t in range(10)]
        rows[4].insert(0, (800, 130, .96))
        self.assertEqual(trajectory(rows)[4], [40, 80])

    def test_bridge_requires_motion_support(self):
        rows = [[(10*t, 80, .68)] for t in range(17)]
        rows[3:5] = [[], []]
        rows[9:12] = [[], [], []]
        result = trajectory(rows)
        self.assertEqual(result[3], [30, 80, 1])
        self.assertEqual(result[4], [40, 80, 1])
        self.assertTrue(all(t not in result for t in (9, 10, 11)))
        rows[5] = [(710, 80, .90)]
        self.assertNotIn(4, trajectory(rows))

    def test_no_invention_for_isolated_peak(self):
        self.assertEqual(trajectory([[], [(40, 80, .96)], []]), {})
