"""Проверки протокола ДЗ №3, выполняемые без генерации ответов."""

import importlib.util
import unittest
from pathlib import Path

import pandas as pd

HAS_WASMTIME = importlib.util.find_spec("wasmtime") is not None
WASM = Path(__file__).resolve().parents[1] / "data/raw/python-3.12.0.wasm"


@unittest.skipUnless(HAS_WASMTIME, "Установите зависимости ДЗ №3")
class PolicyTests(unittest.TestCase):
    def test_structured_answers_are_checked_without_guessing(self):
        from scripts.hw3_grade import grade

        self.assertEqual(
            grade({"domain": "math", "target": "1.25"}, '{"answer":1.25}', None), "correct"
        )
        self.assertEqual(grade({"domain": "math", "target": "2"}, '{"answer":3}', None), "wrong")
        self.assertEqual(
            grade({"domain": "general", "target": "2"}, '{"answer":2}', None), "correct"
        )
        self.assertEqual(
            grade({"domain": "general", "target": "2"}, '{"answer":5}', None), "format"
        )
        self.assertEqual(grade({"domain": "math", "target": "2"}, "Answer: 2", None), "format")

    def test_features_use_text_and_detect_ambiguous_request(self):
        from scripts.hw3_policy import features

        self.assertEqual(features("Сколько коробок осталось?", 7), ("math", "ru", False))
        self.assertEqual(features("def f(x):\n    How many elements?", 12)[0], "unknown")
        self.assertEqual(features("How many cells?\n1. A\n2. B\n3. C\n4. D", 15)[0], "general")
        self.assertEqual(features("Напишите функцию на Python", 1024, "math"), ("math", "ru", True))

    def test_profiles_exclude_insufficient_paired_disagreements(self):
        from scripts.hw3_policy import profile_table

        frame = pd.DataFrame(
            {
                "group_id": [f"family-{i}" for i in range(120)],
                "domain": "math",
                "language": "en",
                "pred_domain": "math",
                "pred_lang": "en",
                "complex": False,
                "qwen-4b": [0] * 20 + [1] * 100,
                "qwen-1.7b": [1] * 20 + [0] * 3 + [1] * 97,
                "qwen-0.6b": [1] + [0] * 19 + [1] * 100,
            }
        )
        rows = {row["endpoint"]: row for row in profile_table(frame, "qwen-4b", "standard")}
        self.assertLess(rows["qwen-1.7b"]["upper"], 0)
        self.assertIsNone(rows["qwen-0.6b"]["upper"])
        self.assertEqual(rows["qwen-0.6b"]["discordant"], 1)

    def test_cheap_candidate_requires_quality_evidence_and_resource_limit(self):
        from scripts.hw3_policy import route

        frame = pd.DataFrame(
            {
                "domain": ["math"] * 2,
                "language": ["en"] * 2,
                "pred_domain": ["math", "unknown"],
                "pred_lang": ["en"] * 2,
                "complex": [False] * 2,
            }
        )
        policy = {
            "B0": "qwen-4b",
            "resources": [
                {"endpoint": "qwen-4b", "domain": "*", "cost": 3.0, "p95": 2.0},
                {"endpoint": "qwen-1.7b", "domain": "*", "cost": 1.0, "p95": 1.0},
                {"endpoint": "qwen-0.6b", "domain": "*", "cost": 0.1, "p95": 31.0},
            ],
            "profiles": {
                "standard": [
                    {
                        "endpoint": "qwen-1.7b",
                        "domain": "math",
                        "language": "en",
                        "bucket": "all",
                        "upper": 0.02,
                    },
                ]
            },
        }
        self.assertEqual(route(frame, policy, "B1"), [("qwen-1.7b", "cheapest")] * 2)
        self.assertEqual(
            route(frame, policy, "MVP", {"mode": "standard", "margin": 0.02}),
            [("qwen-1.7b", "profile"), ("qwen-4b", "unknown")],
        )
        self.assertEqual(
            route(frame, policy, "MVP", {"mode": "standard", "margin": 0.0})[0],
            ("qwen-4b", "quality_gate"),
        )

    def test_fit_refuses_overlapping_families(self):
        from scripts.hw3_policy import fit

        profile = pd.DataFrame({"group_id": ["group"], "split": ["profile"]})
        validation = profile.assign(split="validation")
        with self.assertRaises(ValueError):
            fit(profile, validation)


@unittest.skipUnless(HAS_WASMTIME and WASM.is_file(), "Требуется закреплённый CPython/WASI")
class PythonGraderTests(unittest.TestCase):
    def test_code_result_sandbox_and_interrupt(self):
        from scripts.hw3_grade import PythonGrader, grade

        judge = PythonGrader(WASM)
        self.assertTrue(judge.check("def f(): return 42", "assert f() == 42", "f"))
        task = {"domain": "python", "tests": "assert f() == 42", "entry_point": "f"}
        fenced = f"{chr(96) * 3}python\ndef f(): return 42\n{chr(96) * 3}"
        self.assertEqual(grade(task, fenced, judge), "correct")
        self.assertFalse(judge.check("def f(): return 43", "assert f() == 42", "f"))
        self.assertFalse(judge.check("raise SystemExit(0)", "assert f() == 42", "f"))
        self.assertFalse(judge.check("while True: pass", "assert f() == 42", "f"))
        probe = "def f():\n    with open('README.md', encoding='utf-8') as file:\n        return bool(file.read())"
        self.assertFalse(judge.check(probe, "assert f()", "f"))


if __name__ == "__main__":
    unittest.main()
