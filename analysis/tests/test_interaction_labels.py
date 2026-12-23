import unittest

from analysis.interaction_labels import compare_boxes, contact_labels, frame_labels, match_frames


class LabelTests(unittest.TestCase):
    def boxes(self, line):
        return frame_labels([line], players={"p"}, requested={1, 3}, width=40, height=20)

    def contacts(self, line):
        return contact_labels(line.splitlines(), players={"p"}, frame_count=50)

    def test_sparse_and_clipped(self):
        rows = self.boxes("3 p:0,2,9,20:c B:?:x")
        self.assertEqual([r["frame"] for r in rows], [3])
        objects = rows[0]["objects"]
        self.assertEqual(objects["p"]["centerXY"], [4.5, 11])
        self.assertEqual(objects["p"]["visibility"], "clipped")
        self.assertIsNone(objects["B"]["centerXY"])

    def test_invalid_boxes(self):
        for value in ("1 p:0,0,41,2:h B:?:o", "1 p:1,1,1,2:h B:?:x", "1 B:?:u",
                      "2 p:?:o B:?:u", "1 p:?:u p:?:o B:?:o", "1 p:nan,0,2,3:p B:?:o"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.boxes(value)

    def test_contacts(self):
        rows = self.contacts("0,p,set,hands,h,1 10,?,defense,bump,l,4\n49,p,freeball,onehand,m,2")
        self.assertEqual([r["group"] for r in rows], [1, 1, 2])
        self.assertIsNone(rows[1]["actor"])
        for value in ("50,p,set,hands,l,0", "2,B,dump,hands,m,1", "2,p,dump,hands,m,-1",
                      "2,p,dump,hands,m,1 1,p,defense,bump,l,2"):
            with self.assertRaises(ValueError):
                self.contacts(value)

    def test_matching(self):
        self.assertEqual(match_frames([4, 6], [1, 5], 3), [(0, 0), (1, 1)])
        self.assertEqual(match_frames([1, 3, 5], [4, 5], 3), [(1, 0), (2, 1)])
        self.assertEqual(match_frames([0, 3], [3], 6), [(1, 0)])
        self.assertEqual(match_frames([0], [7], 6), [])
        self.assertEqual(match_frames([], [1], 0), [])

    def test_geometry(self):
        self.assertEqual(compare_boxes([0, 0, 2, 2], [1, 0, 3, 2]), (1/3, 1))
