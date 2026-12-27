"""Regression tests for reward accounting in the shared ADK submit tool."""

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ADK = Path(__file__).resolve().parents[1] / "BIRD-Interact-ADK"


class AdkSubmitTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        dependencies = {
            "google.adk.tools": SimpleNamespace(FunctionTool=Mock),
            "google.adk.tools.tool_context": SimpleNamespace(ToolContext=Mock),
            "httpx": SimpleNamespace(Client=Mock(return_value=nullcontext(self.client))),
            "shared.config": SimpleNamespace(
                settings=SimpleNamespace(db_env_port=6002, user_sim_port=6001)
            ),
        }
        spec = importlib.util.spec_from_file_location("adk_tools", ADK / "system_agent/tools.py")
        self.tools = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, dependencies):
            spec.loader.exec_module(self.tools)
        self.context = SimpleNamespace(state={"task_id": "example", "budget_remaining": 4})

    def submit(self, phase, reward, follow_up=False):
        self.client.post.return_value.json.return_value = {
            "passed": reward > 0,
            "phase_completed": phase,
            "reward": reward,
            "message": f"Phase {phase} correct!" if reward else "Your SQL is not correct.",
            "has_follow_up": follow_up,
            "follow_up_query": "Next question",
        }
        return self.tools.submit_sql("SELECT 1", self.context)

    def test_repeated_phase_one_does_not_repeat_reward_or_transition(self):
        # The c-interact alien_8 trace records two phase-one successes and a phase-two failure.
        self.submit(1, 0.7, follow_up=True)
        repeated = self.submit(1, 0.7, follow_up=True)
        self.submit(None, 0)

        self.assertEqual(self.context.state["total_reward"], 0.7)
        self.assertEqual(self.context.state["current_phase"], 2)
        self.assertFalse(self.context.state.get("task_done"))
        transitions = [
            call
            for call in self.client.post.call_args_list
            if call.args[0].endswith("/phase_transition")
        ]
        self.assertEqual(len(transitions), 1)
        self.assertNotIn("Reward: 0.7", repeated)
        self.assertNotIn("Follow-up question", repeated)

    def test_repeated_phase_two_keeps_first_earned_reward(self):
        self.submit(1, 0.7, follow_up=True)
        self.submit(None, 0)
        self.submit(2, 0.2)
        repeated = self.submit(2, 0.3)

        self.assertAlmostEqual(self.context.state["total_reward"], 0.9)
        self.assertTrue(self.context.state["task_done"])
        self.assertNotIn("Reward: 0.3", repeated)

    def test_failed_submission_does_not_consume_phase_reward(self):
        self.submit(None, 0)
        message = self.submit(1, 0.5)
        self.assertEqual(self.context.state["total_reward"], 0.5)
        self.assertTrue(self.context.state["task_done"])
        self.assertIn("Reward: 0.5", message)


if __name__ == "__main__":
    unittest.main()
