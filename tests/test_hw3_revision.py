"""Проверки каскада, оценки формата и подбора облачного исполнителя."""

import importlib.util
import unittest

import pandas as pd

HAS_HW3 = all(importlib.util.find_spec(package) for package in ("sklearn", "wasmtime"))


@unittest.skipUnless(HAS_HW3, "Установите зависимости ДЗ №3")
class RevisionTests(unittest.TestCase):
    def test_decision_boundary_and_fallback(self):
        from scripts.hw3_cascade import needs_jev, resolve_domain

        self.assertFalse(needs_jev(512, 0.65, 512, 0.65))
        self.assertTrue(needs_jev(513, 0.65, 512, 0.65))
        self.assertTrue(needs_jev(200, 0.64, 512, 0.65))
        self.assertEqual(resolve_domain("math", "general", False, None), ("math", "logreg"))
        outcome = {"status": "ok", "domain": "python"}
        self.assertEqual(
            resolve_domain("math", "general", True, outcome, "frida"), ("python", "frida")
        )
        self.assertEqual(
            resolve_domain("math", "general", True, None), ("general", "rules_fallback")
        )
        self.assertEqual(
            resolve_domain("math", "general", True, {"status": "ok", "domain": "unknown"}),
            ("general", "rules_fallback"),
        )

    def test_literary_required_phrase_and_line_count(self):
        from scripts.hw3_cloud_literary import format_ok

        task = {"lines": 2, "required": ["белый снег"]}
        self.assertTrue(format_ok("С деревьев падал белый снег.\nДремала синяя река.", task))
        self.assertFalse(format_ok("С деревьев падал белый снег.", task))
        self.assertFalse(format_ok("Белый снегопад.\nДремала река.", task))
        self.assertFalse(format_ok("English text with a little белый снег.\nEnglish again.", task))

    def test_output_limits_have_separate_caches_and_reports(self):
        from scripts.hw3_cloud_python import REPORT, study_paths

        old_cache, old_report = study_paths("cloud_python", 384)
        new_cache, new_report = study_paths("cloud_python", 4096)
        literary_cache, literary_report = study_paths("cloud_literary", 4096)
        self.assertNotEqual(old_cache, new_cache)
        self.assertNotEqual(new_cache, literary_cache)
        self.assertEqual(old_report, REPORT)
        self.assertEqual(new_report, REPORT / "limit-4096")
        self.assertEqual(new_report, literary_report)

    def test_profile_requires_evidence_and_selects_cheaper_candidate(self):
        from scripts.hw3_cloud_python import learn
        from scripts.hw3_go import PYTHON_POOL

        cheap, strong, *_ = PYTHON_POOL
        rows = []
        for split, groups in (("profile", 100), ("validation", 60)):
            for language in ("en", "ru"):
                for index in range(groups):
                    if split == "profile":
                        truth = [index < 20 or index >= 24, index >= 20, False, False]
                    else:
                        truth = [index != 0 or language == "ru", True, False, False]
                    for model, ok, cost in zip(PYTHON_POOL, truth, (1, 4, 2, 3), strict=True):
                        rows.append(
                            {
                                "task_id": f"{split}:{index}:{language}",
                                "group_id": f"{split}:{index}",
                                "language": language,
                                "split": split,
                                "grade": "correct" if ok else "wrong",
                                "endpoint": model,
                                "list_cost": cost / 1000,
                                "seconds": 0.2,
                                "status": "ok",
                            }
                        )
        data = pd.DataFrame(rows)
        full = learn(data)
        self.assertEqual(set(full["B0"].values()), {strong})
        self.assertEqual(set(full["B1"].values()), {cheap})
        self.assertEqual(set(full["MVP"].values()), {cheap})
        small = data.loc[~data.group_id.eq("profile:99")]
        self.assertEqual(set(learn(small)["MVP"].values()), {strong})
