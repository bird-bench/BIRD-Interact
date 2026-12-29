"""Exercise the default judge's SQL normalization without a PostgreSQL server."""

import sqlite3
import unittest

from shared.db_utils import remove_round


class TestRemoveRound(unittest.TestCase):
    def test_grouping_and_nested_arguments(self):
        queries = [
            "SELECT 20 / ROUND(2 + 3, 1)",
            "SELECT 2 * ROUND(ROUND(5 - 2, 1) + 4, 2)",
            "SELECT 2 * ROUND(COALESCE(NULL, 1) + LENGTH('a,b)'), 2)",
            "SELECT ROUND(7 + 2, 1) * ROUND(4 - 1, 1)",
        ]
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        for source, normalized in zip(queries, remove_round(queries)):
            with self.subTest(source=source):
                # Integer arguments make rounding an identity in these queries.
                self.assertNotIn("ROUND", normalized)
                self.assertEqual(
                    db.execute(normalized).fetchall(), db.execute(source).fetchall()
                )

    def test_only_unqualified_calls_are_removed(self):
        query = """SELECT 'ROUND(1, 2)', "ROUND"(value), app.round(x), foreground(y)"""
        self.assertEqual(remove_round([query]), [query])

    def test_removes_precision_without_rounding_the_value(self):
        query = "SELECT 2 * round (1.25 + 0.5, 0)"
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.assertEqual(db.execute(remove_round([query])[0]).fetchone(), (3.5,))
