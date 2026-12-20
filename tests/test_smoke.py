"""Offline smoke tests: both modes run with the mock model, no key, no DSN.

Run: python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.pop("LLM_API_KEY", None)
os.environ.pop("LLM_BACKEND", None)
os.environ["SENTRY_DSN"] = ""  # explicitly disabled; must not load .env

import tracing  # noqa: E402
from agent import LLMResponse, MockLLM, Tools, build_system_prompt, load_notes, run_agent  # noqa: E402
from eval import QUESTIONS, run_eval  # noqa: E402


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notes = load_notes()
        cls.llm = MockLLM()

    def test_datasets(self):
        self.assertEqual(len(self.notes["a"]), 25)
        self.assertEqual(len(self.notes["b"]), 25)

    def test_conflicts_exist(self):
        keys = {c["fact_key"] for c in Tools(self.notes, "v2").all_conflicts()}
        self.assertTrue(
            {"home_address", "coffee_order", "atlas_meeting", "food_allergy",
             "emergency_contact", "dog_name", "wake_time"} <= keys
        )

    def test_both_modes_run_and_v1_is_wasteful(self):
        question = "What is Alex's home address? Is there a conflict?"
        results = {}
        for mode in ("v1", "v2"):
            tracing.init_tracing(mode)
            tracing.reset_local_spans()
            results[mode] = run_agent(question, mode, llm=self.llm, notes=self.notes)
            self.assertTrue(results[mode].is_mock)
            self.assertIn("Willow Lane", results[mode].answer)
            self.assertIn("Harbor Road", results[mode].answer)
            spans = tracing.get_local_spans()
            ops = {s["op"] for s in spans}
            self.assertIn("gen_ai.invoke_agent", ops)
            self.assertIn("gen_ai.chat", ops)
            self.assertIn("gen_ai.execute_tool", ops)
            self.assertTrue(all(s["source"] == "local" for s in spans))
        self.assertGreater(results["v1"].input_tokens, results["v2"].input_tokens * 2)
        self.assertGreater(
            results["v1"].tool_result_chars, results["v2"].tool_result_chars
        )

    def test_v2_prompt_requires_searching_both_accounts(self):
        # Regression guard: first real run answered a routine question from
        # the cached summary alone and missed note-level details.
        prompt = build_system_prompt("v2", self.notes, Tools(self.notes, "v2"))
        self.assertIn("search_notes_a", prompt)
        self.assertIn("search_notes_b", prompt)
        self.assertIn("only an index", prompt)

    def test_v2_coverage_guardrail_forces_both_searches(self):
        # Regression guard (v2.1): model tries to answer a summarize
        # question from the summary alone; the loop must push back until
        # both accounts have been searched.
        class LazyLLM:
            model = "lazy-stub"; provider = "stub"; is_mock = True
            def __init__(self): self.calls = 0
            def chat(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return LLMResponse(content="Summary-only answer.",
                                       input_tokens=10, output_tokens=5,
                                       usage_source="estimated_mock")
                if self.calls == 2:
                    return LLMResponse(content=None, tool_calls=[
                        {"id": "t1", "name": "search_notes_a",
                         "arguments": {"query": "morning routine run"}},
                        {"id": "t2", "name": "search_notes_b",
                         "arguments": {"query": "morning routine journal"}},
                    ], input_tokens=10, output_tokens=5,
                        usage_source="estimated_mock")
                return LLMResponse(content="Run and journal, from both accounts.",
                                   input_tokens=10, output_tokens=5,
                                   usage_source="estimated_mock")
        tracing.init_tracing("v2")
        result = run_agent("Summarize Alex's morning routine using both accounts.",
                           "v2", llm=LazyLLM(), notes=self.notes)
        self.assertIn("Run and journal", result.answer)
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.llm_calls, 3)

    def test_eval_mock(self):
        self.assertEqual(len(QUESTIONS), 10)
        results = run_eval(rounds=1)
        self.assertTrue(results["is_mock"])
        self.assertEqual(results["usage_source"], "estimated_mock")
        for mode in ("v1", "v2"):
            summary = results["modes"][mode]["summary"]
            self.assertEqual(summary["runs"], 10)
            self.assertGreaterEqual(summary["correct"], 8)


if __name__ == "__main__":
    unittest.main()
