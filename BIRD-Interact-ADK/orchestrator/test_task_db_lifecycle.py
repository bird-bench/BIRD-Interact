"""End-to-end check of the per-task DB lifecycle in db_environment (no LLM calls).

Runs the real server functions (init_task -> submit -> cleanup_task) against a live
PostgreSQL on a small synthetic two-phase task whose ID is long enough that the
generated task DB name would exceed PostgreSQL's 63-byte identifier limit.

Covers:
  * task DB names stay within 63 bytes and distinct for different long task IDs
  * a correct Phase 1 submission passes without creating a snapshot DB
  * Phase 2 resets replay the Phase 1 SQL (post-P1 state visible in Phase 2)
  * failed submissions restore the DB to the right state for each phase
  * cleanup drops every per-task DB

Usage (needs PG_HOST/PG_PORT/PG_USER/PG_PASSWORD via .env or environment):
    python -m orchestrator.test_task_db_lifecycle
"""
import asyncio
import sys

import psycopg2

from db_environment import server
from shared.config import settings
from shared.db_utils import PG_MAX_IDENTIFIER_LEN, bounded_db_name
from shared.models import InitTaskRequest, SchemaRequest

BASE = "labor_certification_applications"
TEMPLATE = f"{BASE}_template"
# Both IDs produce 68-byte task DB names that truncate to the same 63 bytes if unbounded.
TASK_A = f"{BASE}_2"
TASK_B = f"{BASE}_3"

_failures = 0


def _pg(sql: str, db: str = "postgres"):
    conn = psycopg2.connect(dbname=db, user=settings.pg_user, password=settings.pg_password,
                            host=settings.pg_host, port=settings.pg_port)
    conn.autocommit = True
    try:
        cur = conn.cursor()
        cur.execute(sql)
        return cur.fetchall() if cur.description else None
    finally:
        conn.close()


def _all_dbs():
    return sorted(r[0] for r in _pg(f"SELECT datname FROM pg_database WHERE datname LIKE '{BASE}%'"))


def _rowcount(db: str) -> int:
    return _pg("SELECT count(*) FROM items", db)[0][0]


def _make_task():
    return {
        "selected_database": BASE,
        "category": "Management",
        "sol_sql": ["INSERT INTO items VALUES (3, 'c')"],
        "test_cases": [
            "def test_case(pred_sqls, sol_sqls, db_name, conn):\n"
            "    r, err, _ = execute_queries(['SELECT count(*) FROM items'], db_name, conn)\n"
            "    assert not err and r[0][0] == 3, f'expected 3 rows after phase 1, got {r}'\n"
        ],
        "follow_up": {
            "query": "How many items are there now?",
            "category": "Query",
            "sol_sql": ["SELECT count(*) FROM items"],
        },
    }


def check(cond: bool, msg: str):
    global _failures
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        _failures += 1


def _submit(task_id: str, sql: str):
    return server._submit_sql_sync(task_id, sql, server._task_data[task_id],
                                   server._submit_attempts, server._successful_phase1_sql)


async def main():
    for d in _all_dbs():
        _pg(f'DROP DATABASE IF EXISTS "{d}"')
    _pg(f"CREATE DATABASE {TEMPLATE}")
    _pg("CREATE TABLE items(id int, v text); INSERT INTO items VALUES (1,'a'),(2,'b')", TEMPLATE)

    try:
        for tid in (TASK_A, TASK_B):
            await server.init_task(InitTaskRequest(task_id=tid, task_data=_make_task()))
        db_a = server._task_data[TASK_A]["_task_db"]
        db_b = server._task_data[TASK_B]["_task_db"]
        print(f"task_db A: {db_a} ({len(db_a)} bytes)")
        print(f"task_db B: {db_b} ({len(db_b)} bytes)")
        check(max(len(db_a), len(db_b)) <= PG_MAX_IDENTIFIER_LEN, "task DB names within PostgreSQL identifier limit")
        check(db_a != db_b, "distinct long task IDs map to distinct DBs")
        check(db_a == bounded_db_name(f"{BASE}__{TASK_A}"), "task DB name matches bounded_db_name()")
        check(set(_all_dbs()) == {TEMPLATE, db_a, db_b}, f"exactly template + 2 task DBs exist: {_all_dbs()}")

        td = server._task_data[TASK_A]

        r = _submit(TASK_A, "INSERT INTO items VALUES (9,'z'),(10,'y')")
        check(not r.passed and r.reward == 0.0, f"P1 wrong submission rejected: {r.message}")
        check(_rowcount(db_a) == 2, "task DB restored to template state after P1 failure")

        r = _submit(TASK_A, "INSERT INTO items VALUES (3, 'c')")
        check(r.passed and r.reward == 0.7 and r.has_follow_up, f"P1 correct submission passed: {r.message}")
        check(td.get("_current_phase") == 2, "moved to Phase 2")
        check("_snapshot_db" not in td, "no snapshot DB recorded on task")
        check(not any("p1snap" in d for d in _all_dbs()), f"no snapshot database created: {_all_dbs()}")
        check(_rowcount(db_a) == 3, "task DB holds post-P1 state for Phase 2 exploration")
        check(_rowcount(db_b) == 2, "other task's DB untouched (isolation)")

        r = _submit(TASK_A, "SELECT count(*) FROM items WHERE id > 1")
        check(not r.passed, f"P2 wrong submission rejected: {r.message}")
        check(_rowcount(db_a) == 3, "task DB restored to post-P1 state (P1 SQL replayed) after P2 failure")

        r = _submit(TASK_A, "SELECT count(*) FROM items")
        check(r.passed and r.reward == 0.3 and r.phase_completed == 2, f"P2 correct submission passed: {r.message}")

        await server.cleanup_task(SchemaRequest(task_id=TASK_A))
        await server.cleanup_task(SchemaRequest(task_id=TASK_B))
        check(_all_dbs() == [TEMPLATE], f"cleanup dropped all task DBs: {_all_dbs()}")
    finally:
        for d in _all_dbs():
            _pg(f'DROP DATABASE IF EXISTS "{d}"')

    print(f"\n{'ALL CHECKS PASSED' if not _failures else f'{_failures} CHECK(S) FAILED'}")
    sys.exit(1 if _failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
