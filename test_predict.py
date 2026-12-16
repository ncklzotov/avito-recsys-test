"""Regression checks for event ordering and the public CSV interface."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

import behavior
import predict
import scoring
import view_ties


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE queries AS SELECT 1 u")
        self.db.execute("""CREATE TABLE past AS FROM (VALUES
            (1, 2, 'view', 90), (1, 2, 'view', 90),
            (1, 3, 'view', 30), (1, 4, 'view', 10)
            ) t(u,i,e,age)""")

    def test_completed_and_open_views(self):
        behavior.prepare(self.db)
        rows = self.db.execute(
            "SELECT i,last_gap,watch,open_age FROM behavior ORDER BY i"
        ).fetchall()
        self.assertEqual(
            rows, [(2, 60, 60, None), (3, 20, 20, None), (4, None, None, 10)]
        )

    def test_replay_only_changes_ambiguous_gap(self):
        path = self.folder / "ties.bin"
        view_ties.save(
            {"u": [1], "i": [2], "hi": [60], "lo": [0], "original": np.array([0])}, path
        )
        behavior.prepare(self.db, path)
        rows = self.db.execute(
            "SELECT i,last_gap,watch FROM behavior ORDER BY i"
        ).fetchall()
        self.assertEqual(rows, [(2, 0, 60), (3, 20, 20), (4, None, None)])
        self.db.execute("UPDATE past SET i=7 WHERE i=2")
        with self.assertRaises(ValueError):
            behavior.prepare(self.db, path)

    def test_corrupt_choices_rejected(self):
        path = self.folder / "ties.bin"
        view_ties.save(
            {"u": [1], "i": [2], "hi": [60], "lo": [0], "original": np.array([60])},
            path,
        )
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 128]))
        with self.assertRaises(ValueError):
            behavior.prepare(self.db, path)

    def test_exact_csv_order_and_empty_query(self):
        self.db.execute("""CREATE TABLE requests AS FROM (VALUES
            ('b',1),('a',2)) t(request_id,g)""")
        self.db.execute("CREATE TABLE ranked AS SELECT 1 g, [54,32] ids")
        output = self.folder / "answer.csv"
        predict.write_answer(self.db, output)
        self.assertEqual(output.read_bytes(), b"request_id,item_ids\na,\nb,54 32\n")

    def test_booster_input_preserves_missing_integer(self):
        rows = {
            "first": np.array([3, 4]),
            "second": np.ma.array([1, 2], mask=[True, False]),
        }
        data = scoring.matrix(rows, ["second", "first"])
        self.assertEqual(data.dtype, np.float32)
        np.testing.assert_equal(data, [[np.nan, 3], [2, 4]])
