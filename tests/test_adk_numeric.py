"""ADK numeric result comparisons without an LLM or a database."""

from decimal import Decimal
import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


def load_utils():
    path = Path(__file__).resolve().parents[1] / "BIRD-Interact-ADK/shared/db_utils.py"
    spec = importlib.util.spec_from_file_location("adk_db_utils", path)
    module = importlib.util.module_from_spec(spec)
    stubs = {
        name: ModuleType(name)
        for name in ("psycopg2", "psycopg2.pool", "shared", "shared.config")
    }
    stubs["psycopg2"].OperationalError = Exception
    stubs["psycopg2.pool"].ThreadedConnectionPool = object
    stubs["shared.config"].settings = object()
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


db = load_utils()


class NumericResultsTest(unittest.TestCase):
    def compare(self, pred, gold, ordered=False):
        with patch.object(db, "execute_queries", side_effect=[
            (pred, None, False, None), (gold, None, False, None),
        ]):
            return db.ex_base(["SELECT 1"], ["SELECT 1"], "test", None, {"order": ordered})

    def test_equivalent_numeric_columns(self):
        pred = [(96.13, -0.0), (Decimal("0.30"), 1)]
        gold = [(Decimal("96.13"), 0), (0.1 + 0.2, 1.0)]
        for ordered in (True, False):
            self.assertEqual(self.compare(pred, gold, ordered), 1)
            self.assertEqual(self.compare(gold, pred, ordered), 1)

    def test_decimal_ties(self):
        self.assertEqual(self.compare([(2.675, -2.675)], [(Decimal("2.68"), Decimal("-2.68"))]), 1)
        self.assertEqual(db.preprocess_results([(1.25,)], 1), [(Decimal("1.3"),)])

    def test_different_values_and_order_still_matter(self):
        self.assertEqual(self.compare([(96.13,)], [(Decimal("96.14"),)]), 0)
        self.assertEqual(self.compare([(1,), (2,)], [(2,), (1,)], ordered=True), 0)
        self.assertEqual(self.compare([(None,)], [(0.0,)]), 0)

    def test_nested_floats_remain_json_serializable(self):
        self.assertEqual(db.preprocess_results([({"x": [1.234]},)]), [('{"x": [1.23]}',)])

    def test_non_finite_and_large_values(self):
        row = db.preprocess_results([(float("inf"), float("-inf"), float("nan"), 1e100)])[0]
        self.assertEqual(row[:2], (float("inf"), float("-inf")))
        self.assertTrue(math.isnan(row[2]))
        self.assertEqual(row[3], Decimal("1e100"))


if __name__ == "__main__":
    unittest.main()
