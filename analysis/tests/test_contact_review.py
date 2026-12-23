import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analysis.contact_review import Conflict, Review, group_contacts, priority


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = folder = Path(temp.name)
        self.path = folder / "records.db"
        (folder / "clip.mp4").touch()
        (folder / "a").write_text("1 120,A,attack,swing,h,2\n2 NONE")
        (folder / "b").write_text("1 125,?,freeball,hands,l,6\n2 NONE")
        source = dict(frames=600, fps=30, width=960, height=540, index="example", name="Example", media="clip.mp4",
                      roster={"A": "Green shirt"}, rallies=[[110, 210], [400, 520]],
                      labels={"One": ["a"], "Two": ["b"]})
        (folder / "manifest.json").write_text(json.dumps(dict(models=["One", "Two"], sources={"x": source})))
        self.review = Review(folder, self.path)

    def test_retired_item_numbers_are_not_reused(self):
        manifest = self.folder / "manifest.json"
        data = json.loads(manifest.read_text())
        source = data["sources"]["x"]
        (self.folder / "b").write_text("1 150,?,freeball,hands,l,6\n2 NONE")
        source["itemNumbers"] = {"1": [2, 4]}
        manifest.write_text(json.dumps(data))
        review = Review(self.folder, self.folder / "regrouped.db")
        self.assertEqual(list(review.data["items"]), ["x-1-2", "x-1-4", "x-2-0"])
        with self.assertRaises(ValueError):
            review.save("x-1-0", 0, {"status": "rejected"})
        for invalid in [{"1": [1]}, {"1": [1, 1]}, {"1": [0, -1]}, {"3": [0]}]:
            source["itemNumbers"] = invalid
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Invalid item numbers"):
                Review(self.folder, self.folder / "invalid.db")

    def test_matching(self):
        groups = group_contacts({"One": [{"frame": 5}, {"frame": 10}], "Two": [{"frame": 9}],
                                 "Three": [{"frame": 16}]}, 30)
        self.assertEqual([list(g) for g in groups], [["One"], ["Two", "One"], ["Three"]])
        self.assertEqual(len(group_contacts({"a": [{"frame": 2}], "b": [{"frame": 14}]}, 60)), 1)

    def test_priority(self):
        first, empty = self.review.data["items"].values()
        self.assertIn("Action", first["reasons"])
        self.assertIn("Uncertain", first["reasons"])
        self.assertIn("Timing", first["reasons"])
        self.assertEqual(empty["reasons"], ["Empty rally"])
        p = first["proposals"]["One"]
        self.assertGreater(priority({"a": p}, 2, 30)[0], priority({"a": p, "b": p}, 2, 30)[0])

    def test_save_reopen_conflict_and_undo(self):
        self.review.save("x-1-0", 0, dict(status="confirmed", model="One", frame=555))
        other = Review(self.folder, self.path)
        entry, = other.export()
        self.assertEqual(entry["decision"]["frame"], 120)
        with self.assertRaises(Conflict):
            other.save("x-1-0", 0, dict(status="rejected"))
        self.review.save("x-1-0", 1, None)
        self.assertEqual(list(other.export()), [])
        self.assertEqual(other.latest()["x-1-0"]["revision"], 2)

    def test_manual_and_unknown(self):
        uid = "x-1-0~" + "a" * 32
        label = dict(status="confirmed", actor=None, action="defense", technique="bump", frame=125)
        self.review.save(uid, 0, label)
        entry, = self.review.export()
        self.assertEqual(entry["proposals"], {})
        self.assertEqual(entry["decision"]["actor"], None)
        for changes in [dict(actor="missing"), dict(frame=599), dict(frame=120.5), dict(model="One")]:
            with self.assertRaises(ValueError):
                self.review.save(uid, 1, label | changes)

    def test_linked_touches_on_same_frame(self):
        block = dict(actor=None, action="block", technique="hands", frame=120)
        self.review.save("x-1-0", 0, dict(status="confirmed", model="One", additional=[block]))
        record, = Review(self.folder, self.path).export()
        self.assertEqual(record["decision"]["action"], "attack")
        self.assertEqual(record["decision"]["additional"], [block])
        for extra in [block | {"frame": 500}, block | {"actor": "bad"},
                      block | {"actor": "A", "action": "attack", "technique": "swing"}]:
            with self.assertRaises(ValueError):
                self.review.save("x-1-0", 1, dict(status="confirmed", model="One", additional=[extra]))

    def test_box_revision_and_pixel_edges(self):
        key = ("x", 120, "A")
        self.review.save_box(*key, 0, [10, 20, 31, 44])
        record, = Review(self.folder, self.path).export_boxes()
        self.assertEqual(record["centerXY"], [20.5, 32])
        with self.assertRaises(Conflict):
            self.review.save_box(*key, 0, None)
        for rect in ([-1, 2, 5, 8], [1, 2, 1, 4], [1, 2, 961, 40]):
            with self.assertRaises(ValueError):
                self.review.save_box(*key, 1, rect)
        self.review.save_box(*key, 1, None)
        self.assertEqual(list(self.review.export_boxes()), [])
        self.review.save_box("x", 120, "@ball", 0, [3, 5, 10, 12])
        ball, = self.review.export_boxes()
        self.assertEqual(ball["kind"], "ball")

    def test_missing_and_revised_data(self):
        (self.folder / "a").write_text("1 NONE")
        with self.assertRaisesRegex(ValueError, "Incomplete coverage"):
            Review(self.folder, self.path)
        (self.folder / "a").write_text("1 NONE\n2 NONE")
        with self.assertRaisesRegex(ValueError, "Dataset changed"):
            Review(self.folder, self.path)

    def test_extend_queue_without_changing_a_decision(self):
        manifest = self.folder / "manifest.json"
        content = json.loads(manifest.read_text())
        original = manifest.read_text()
        content["sources"]["x"]["includeRallies"] = [1]
        manifest.write_text(json.dumps(content))
        for filename in ["a", "b"]:
            path = self.folder / filename
            path.write_text(path.read_text().splitlines()[0])
        database = self.folder / "staged.db"
        first = Review(self.folder, database)
        first.save("x-1-0", 0, dict(status="flagged", note="Check this"))
        manifest.write_text(original)
        for filename in ["a", "b"]:
            path = self.folder / filename
            path.write_text(path.read_text() + "\n2 NONE")
        extended = Review(self.folder, database)
        self.assertEqual(len(extended.data["items"]), 2)
        self.assertEqual(extended.latest()["x-1-0"]["decision"]["note"], "Check this")

    def test_add_source_to_legacy_database_with_partial_model_coverage(self):
        self.review.save("x-1-0", 0, dict(status="confirmed", model="One"))
        metadata = {k: v for k, v in self.review.data.items() if k != "items"}
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM dataset WHERE id IN ('schema', 'source:x')")
            db.execute("INSERT INTO dataset VALUES ('metadata', ?)", (digest,))
        path = self.folder / "manifest.json"
        config = json.loads(path.read_text())
        new = dict(config["sources"]["x"], index="added", fps=60, unit="Clip",
                   runs={"One": {"effort": "max"}, "Three": {"effort": "high"}},
                   labels={"One": ["a"], "Three": ["partial"]}, coverage={"Three": [2]})
        config["sources"]["y"] = new
        path.write_text(json.dumps(config))
        (self.folder / "partial").write_text("2 NONE")
        expanded = Review(self.folder, self.path)
        self.assertEqual(expanded.latest()["x-1-0"]["decision"]["frame"], 120)
        self.assertEqual(expanded.data["items"]["y-1-0"]["score"], 0)
        expanded.save("y-1-0", 0, dict(status="confirmed", model="One"))
        exported = {r["id"]: r for r in expanded.export()}
        self.assertEqual(exported["y-1-0"]["models"], ["One"])
        self.assertEqual(exported["y-1-0"]["fps"], 60)
        new["fps"] = 30
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "Dataset changed"):
            Review(self.folder, self.path)
