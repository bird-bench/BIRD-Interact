"""Regression tests for Classic submit feedback, using mocked database calls."""

import importlib.util
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
CLASSIC = ROOT / "bird_interact_agent"
MINI = ROOT / "mini_interact/knowledge_based/mini_interact_agent"
BATCH = "batch_run_bird_interact"
ENV = "src/envs/bird_interact_env/sql_env.py"
SIMULATOR = "src/envs/user_simulator/us_env_bird_interact.py"
SECRET = "secret expected value 42"
GENERIC_FAILURE = "Your SQL is not correct."
SUBMITTED_SQL = "SELECT 1"
SOLUTION_SQL = "SELECT 42"


def load_module(root, relative_path):
    """Import each checkout module with lightweight stubs for runtime dependencies."""
    utilities = "src.envs.bird_interact_env.test_case_utils"
    simulator = "src.envs.user_simulator"
    dependencies = {
        "psycopg2": {},
        "numpy": {},
        "scipy.stats": {"kendalltau": Mock()},
        "rich.logging": {"RichHandler": lambda **kwargs: logging.NullHandler()},
        "src.envs.ic_env": {
            "BaseEnv": object,
            **{name: name for name in ("AGENT_OBS", "EVAL_OBS", "CORRUPT_GOLD", "ACTION_EXEC", "REWARD")},
        },
        "src.config.db_config": {"get_db_config": Mock()},
        "openai": {"OpenAI": Mock()},
        f"{simulator}.us_prompt": {"user_prompt_template": ""},
        f"{simulator}.prompts": {"user_simulator_encoder": "", "user_simulator_decoder": ""},
        "src.envs.bird_interact_env.token_counter": {"token_counter": Mock()},
        "src.llm_utils.llm_provider": {"LLMProvider": object},
    }
    for package in (utilities, f"{utilities}_sqlite"):
        dependencies[f"{package}.db_utils"] = {
            "execute_queries": Mock(), "reset_and_restore_database": Mock(),
        }
        dependencies[f"{package}.test_utils"] = {"test_case_default": Mock()}

    stubs = {}
    for name, attributes in dependencies.items():
        stubs[name] = ModuleType(name)
        vars(stubs[name]).update(attributes)

    name = f"classic_submit_test.{root.name}.{Path(relative_path).stem}"
    spec = importlib.util.spec_from_file_location(name, root / relative_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class ClassicSubmitTests(unittest.TestCase):
    def runtimes(self):
        yield "Classic PostgreSQL batch", load_module(CLASSIC, f"{BATCH}/action_handler.py"), None
        yield "Mini PostgreSQL batch", load_module(MINI, f"{BATCH}/action_handler.py"), None
        yield "Mini SQLite batch", load_module(MINI, f"{BATCH}/action_handler_sqlite.py"), None
        yield "Classic interactive", load_module(CLASSIC, ENV), load_module(CLASSIC, SIMULATOR)
        yield "Mini interactive", load_module(MINI, ENV), load_module(MINI, SIMULATOR)

    def submit(self, runtime, task, *, phase=1, error="", timeout=False):
        module, simulator_module = runtime
        record = {
            "category": "Management",
            "selected_database": "test_db",
            "sol_sql": SOLUTION_SQL,
            "test_cases": [],
            **task,
        }

        def execute_queries(sql, database, connection, *, return_error=False):
            result = [(1,)]
            if module.__name__.endswith(".action_handler_sqlite"):
                if return_error:
                    return result, bool(error), timeout, error
                return result, bool(error), timeout
            return result, error, timeout

        connection = Mock()
        with patch.object(module, "execute_queries", side_effect=execute_queries):
            if simulator_module is None:
                status = SimpleNamespace(
                    original_data=record,
                    idx=0,
                    current_phase=phase,
                    phase1_completed=phase == 2,
                    phase2_completed=False,
                    last_reward=0,
                    successful_phase1_sql="SELECT 0" if phase == 2 else None,
                )
                with patch.object(module, "reset_and_reconnect_db", return_value=(connection, Mock())), \
                     patch.object(module, "load_db_data_if_needed"):
                    observation, reward, _, _, done = module.execute_submit_action(
                        SUBMITTED_SQL, status, "."
                    )
                return observation, reward, done

            sql_env = module.BirdInteractSqlEnv.__new__(module.BirdInteractSqlEnv)
            sql_env.record = record
            sql_env.phase = phase
            sql_env.cnx = connection
            sql_env.logger = module.logger
            simulator = simulator_module.UserSimulatorBirdInteractEnv(
                llm_provider=Mock(), model_id="test", sql_env=sql_env
            )
            simulator.current_phase = phase
            return simulator.step(f'submit("{SUBMITTED_SQL}")')

    def assert_hidden_failure(self, result):
        observation, reward, done = result
        self.assertEqual(observation.count(GENERIC_FAILURE), 1, observation)
        self.assertNotIn(SECRET, observation)
        self.assertEqual(reward, 0)
        self.assertFalse(done)

    def test_custom_test_failures_hide_details(self):
        for name, module, simulator in self.runtimes():
            for error_type in ("AssertionError", "RuntimeError"):
                with self.subTest(runtime=name, error=error_type):
                    test_case = f"def test_case(*args):\n    raise {error_type}({SECRET!r})"
                    result = self.submit((module, simulator), {"test_cases": [test_case]})
                    self.assert_hidden_failure(result)
                    module.test_case_default.assert_not_called()

    def test_default_test_failures_hide_details(self):
        for name, module, simulator in self.runtimes():
            for error_type in (AssertionError, RuntimeError):
                with self.subTest(runtime=name, error=error_type.__name__):
                    module.test_case_default.side_effect = error_type(SECRET)
                    result = self.submit((module, simulator), {"category": "Query"})
                    self.assert_hidden_failure(result)

    def test_empty_management_tests_use_default(self):
        for name, module, simulator in self.runtimes():
            with self.subTest(runtime=name):
                module.test_case_default.side_effect = AssertionError(SECRET)
                self.assert_hidden_failure(self.submit((module, simulator), {"test_cases": []}))
                module.test_case_default.assert_called_once()

                module.test_case_default.reset_mock(side_effect=True)
                module.test_case_default.return_value = 1
                observation, reward, done = self.submit((module, simulator), {"test_cases": []})
                module.test_case_default.assert_called_once()
                self.assertNotIn(GENERIC_FAILURE, observation)
                self.assertGreater(reward, 0)
                self.assertTrue(done)

    def test_follow_up_without_custom_tests_uses_follow_up_solution(self):
        task = {
            "test_cases": ["def test_case(*args):\n    pass"],
            "follow_up": {"category": "Management", "sol_sql": "SELECT 2"},
        }
        for name, module, simulator in self.runtimes():
            with self.subTest(runtime=name):
                module.test_case_default.side_effect = AssertionError(SECRET)
                self.assert_hidden_failure(self.submit((module, simulator), task, phase=2))
                module.test_case_default.assert_called_once()
                self.assertEqual(module.test_case_default.call_args.args[:2], ([SUBMITTED_SQL], ["SELECT 2"]))

    def test_submitted_sql_errors_still_include_diagnostics(self):
        for name, module, simulator in self.runtimes():
            for error, timeout, expected in (
                ('syntax error near "SELECT"', False, 'syntax error near "SELECT"'),
                ("", True, "execution timed out"),
            ):
                with self.subTest(runtime=name, expected=expected):
                    observation, reward, done = self.submit(
                        (module, simulator), {}, error=error, timeout=timeout
                    )
                    self.assertIn(expected, observation)
                    self.assertEqual(reward, 0)
                    self.assertFalse(done)
                    module.test_case_default.assert_not_called()


if __name__ == "__main__":
    unittest.main()
