"""Tests for remove_distinct (issue #11, part 2); no database needed.

Every copy of remove_distinct in the repository is loaded from its source
file on its own, so the runtime dependencies of the modules are not needed.
"""

import ast
import functools
from pathlib import Path
import re
import textwrap
import unittest

try:
    import sqlglot
except ImportError:  # sqlglot is listed in env/requirements.txt
    sqlglot = None


ROOT = Path(__file__).resolve().parents[1]
COPIES = sorted(
    path for path in ROOT.rglob("*.py")
    if path.parent.name != "tests" and "def remove_distinct(" in path.read_text(encoding="utf-8")
)
HELPERS = {"_SELECT_DISTINCT_TOKENS", "_strip_select_distinct"}

# (input, expected output)
CASES = [
    # plain SELECT DISTINCT is the one form that is removed
    ("SELECT DISTINCT a FROM t", "SELECT a FROM t"),
    ("select distinct a, b from t", "select a, b from t"),
    ("SELECT DistInct a FROM t", "SELECT a FROM t"),
    ("SELECT /* note */ DISTINCT a FROM t", "SELECT /* note */ a FROM t"),
    ("SELECT DISTINCT\n    a\nFROM t", "SELECT a\nFROM t"),
    ("SELECT DISTINCT a FROM t UNION SELECT DISTINCT a FROM u",
     "SELECT a FROM t UNION SELECT a FROM u"),
    # nested subqueries
    ("SELECT a FROM (SELECT DISTINCT a FROM t) s WHERE a IN (SELECT DISTINCT b FROM u)",
     "SELECT a FROM (SELECT a FROM t) s WHERE a IN (SELECT b FROM u)"),
    ("WITH x AS (SELECT DISTINCT a FROM t) SELECT COUNT(*) FROM x",
     "WITH x AS (SELECT a FROM t) SELECT COUNT(*) FROM x"),
    # DISTINCT ON is kept
    ("SELECT DISTINCT ON (a) a, b FROM t ORDER BY a, b",
     "SELECT DISTINCT ON (a) a, b FROM t ORDER BY a, b"),
    ("select distinct on(a) a, b from t order by a, b",
     "select distinct on(a) a, b from t order by a, b"),
    ("SELECT * FROM (SELECT DISTINCT ON (a) a, b FROM t ORDER BY a, b DESC) s",
     "SELECT * FROM (SELECT DISTINCT ON (a) a, b FROM t ORDER BY a, b DESC) s"),
    # IS [NOT] DISTINCT FROM is kept
    ("SELECT a FROM t WHERE a IS DISTINCT FROM b",
     "SELECT a FROM t WHERE a IS DISTINCT FROM b"),
    ("SELECT a FROM t WHERE a IS NOT DISTINCT FROM b",
     "SELECT a FROM t WHERE a IS NOT DISTINCT FROM b"),
    # aggregate DISTINCT is kept
    ("SELECT COUNT(DISTINCT a) FROM t", "SELECT COUNT(DISTINCT a) FROM t"),
    ("SELECT COUNT( DISTINCT a ), SUM(distinct b) FROM t",
     "SELECT COUNT( DISTINCT a ), SUM(distinct b) FROM t"),
    ("SELECT STRING_AGG(DISTINCT s, ', ') FROM t", "SELECT STRING_AGG(DISTINCT s, ', ') FROM t"),
    # all of the above in one query: only the SELECT quantifier goes
    ("SELECT DISTINCT a, COUNT(DISTINCT b) FROM t WHERE c IS DISTINCT FROM d GROUP BY a",
     "SELECT a, COUNT(DISTINCT b) FROM t WHERE c IS DISTINCT FROM d GROUP BY a"),
    # literals, quoted identifiers and names that contain "distinct"
    ("SELECT 'select distinct x' AS s FROM t", "SELECT 'select distinct x' AS s FROM t"),
    ("SELECT 'it''s distinct' AS s FROM t", "SELECT 'it''s distinct' AS s FROM t"),
    ('SELECT "distinct", distinct_count FROM t', 'SELECT "distinct", distinct_count FROM t'),
    ('SELECT DISTINCT "distinct" FROM t', 'SELECT "distinct" FROM t'),
    ("SELECT a FROM t WHERE s = 'a  DISTINCT  b'", "SELECT a FROM t WHERE s = 'a  DISTINCT  b'"),
    ("SELECT a FROM t -- select distinct\nWHERE b = 1", "SELECT a FROM t -- select distinct\nWHERE b = 1"),
    ("CREATE FUNCTION f() RETURNS int AS $$ SELECT DISTINCT 1 $$ LANGUAGE sql",
     "CREATE FUNCTION f() RETURNS int AS $$ SELECT DISTINCT 1 $$ LANGUAGE sql"),
    ("", ""),
]


def load_remove_distinct(path):
    """Compile remove_distinct and its helpers from one file, without importing it."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    chunks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in HELPERS | {"remove_distinct"}:
            chunks.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.Assign) and {getattr(t, "id", None) for t in node.targets} & HELPERS:
            chunks.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.ClassDef):
            # SQLEnv.remove_distinct is a method; it does not use self
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "remove_distinct":
                    method = textwrap.dedent(ast.get_source_segment(source, item, padded=True))
                    chunks.append(method + "\nremove_distinct = functools.partial(remove_distinct, None)")
    namespace = {"re": re, "List": list, "functools": functools}
    exec(compile("\n\n".join(chunks), str(path), "exec"), namespace)
    return namespace["remove_distinct"]


class RemoveDistinctTest(unittest.TestCase):
    def test_all_copies_found(self):
        self.assertEqual(len(COPIES), 12, [str(p.relative_to(ROOT)) for p in COPIES])

    def test_cases_in_every_copy(self):
        for path in COPIES:
            remove_distinct = load_remove_distinct(path)
            for sql, expected in CASES:
                with self.subTest(copy=str(path.relative_to(ROOT)), sql=sql):
                    self.assertEqual(remove_distinct([sql]), [expected])

    def test_list_in_list_out(self):
        for path in COPIES:
            remove_distinct = load_remove_distinct(path)
            with self.subTest(copy=str(path.relative_to(ROOT))):
                self.assertEqual(
                    remove_distinct(["SELECT DISTINCT a FROM t", "SELECT DISTINCT ON (a) a FROM t"]),
                    ["SELECT a FROM t", "SELECT DISTINCT ON (a) a FROM t"],
                )

    @unittest.skipIf(sqlglot is None, "sqlglot not installed")
    def test_output_parses_as_postgres(self):
        remove_distinct = load_remove_distinct(ROOT / "evaluation/src/eval_bird_interact.py")
        for sql, _ in CASES:
            if not sql or sql.startswith("CREATE FUNCTION"):
                continue
            with self.subTest(sql=sql):
                sqlglot.parse_one(sql, read="postgres")
                sqlglot.parse_one(remove_distinct([sql])[0], read="postgres")


if __name__ == "__main__":
    unittest.main()
