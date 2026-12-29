from pathlib import Path
import runpy
from threading import Event, get_ident
import unittest

import numpy as np

from analysis.frame_pipeline import ordered_map


class OrderedMapTests(unittest.TestCase):
    def test_one_reader_bounded_prefetch_and_ordered_delivery(self):
        reader = get_ident()
        seen = []
        second = Event()

        def items():
            for i in range(11):
                self.assertEqual(get_ident(), reader)
                seen.append(i)
                yield i

        def job(i):
            if i == 0:
                self.assertTrue(second.wait(5))
            if i == 1:
                second.set()
            return i

        results = ordered_map(job, items(), workers=2)
        self.assertEqual(next(results), 0)
        self.assertLessEqual(len(seen), 4)
        self.assertEqual(list(results), list(range(1, 11)))

    def test_serial_and_parallel_propagate_worker_and_decode_errors(self):
        def broken():
            yield 1
            raise ValueError("bad frame")

        for workers in (1, 2):
            with self.assertRaisesRegex(ValueError, "bad frame"):
                list(ordered_map(int, broken(), workers=workers))
            with self.assertRaises(ZeroDivisionError):
                list(ordered_map(lambda i: 1/i, range(6), workers=workers))
            self.assertEqual(list(ordered_map(int, [], workers=workers)), [])
        with self.assertRaises(ValueError):
            list(ordered_map(int, [], workers=0))


class ServingBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).resolve().parents[2] / "scripts/extract-serving-side-tracking.py"
        cls.extract = staticmethod(runpy.run_path(str(script))["extract"])

    @staticmethod
    def frames(ticks):
        return ((t, np.full((8, 12, 3), t, np.uint8)) for t in ticks)

    def test_selected_triplets_preserve_order_gaps_and_last_short_batch(self):
        class Ball:
            def run(self, outputs, feeds):
                return [feeds["images"][:, :, 0, 0, 0]]

        class Player:
            def run(self, outputs, feeds):
                return [feeds["image"][:, :, 0, 0]]

        centers = [1, 2, 4, 5, 21, 23]
        for workers in (1, 2):
            frames = self.frames([*range(8), *range(20, 26)])
            maps, peaks = self.extract(frames, [], Player(), Ball(), centers_needed=set(centers), workers=workers)
            self.assertEqual(list(peaks), centers)
            for t in centers:
                np.testing.assert_array_equal(peaks[t], [t-1, t, t+1])
            self.assertEqual(list(maps), [5, 25])
            for t in maps:
                np.testing.assert_array_equal(maps[t], [(t-128)/128]*3 + [5/128]*3)

    def test_dense_triplets_do_not_cross_missing_ticks(self):
        class Ball:
            def run(self, outputs, feeds):
                return [feeds["images"][:, :, 0, 0, 0]]

        maps, peaks = self.extract(self.frames([0, 1, 2, 4, 5, 6]), [1.], None, Ball(), workers=2)
        self.assertFalse(maps)
        self.assertEqual(list(peaks), [1, 5])
