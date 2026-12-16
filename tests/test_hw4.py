"""Проверка каскада и контракта OpenCode Go без расхода квоты."""

import csv
import json
import threading
import unittest
from contextlib import redirect_stdout
from http.client import HTTPConnection
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import hw4_load, hw4_plot
from scripts.hw3_go import JEV
from scripts.hw4_replay import replay
from scripts.hw4_service import CLOUD, PROFILE, Go, Server, route

CODE = "Напиши функцию на Python, которая возвращает сумму двух чисел."
POEM = "Напиши басню о лисе."


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.percent = 10
        self.billing = "go"
        self.finish = "stop"
        self.answer = "ответ"
        self.choice = "literary_ru"
        self.mock = patch("scripts.hw4_service.go_request", side_effect=self.request)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.go = Go("test")

    def request(self, path, token="", data=None, timeout=30):
        self.calls.append((path, data))
        self.assertTrue(0 < timeout <= 30)
        if path == "/v1/models":
            rows = {
                key: {"id": key, "canonical_id": v["revision"], "cost": {"text": v["cost"]}}
                for report in CLOUD.values()
                for key, v in report["manifest"]["models"].items()
            }
            rows[JEV] = {
                "id": JEV,
                "canonical_id": "typesafe/jev-1.14.0",
                "cost": rows["minimax-m4"]["cost"],
            }
            return {"data": list(rows.values())}
        self.assertEqual(token, "test")
        if path == "/v1/usage":
            return {"usage": {"week": {"percent": self.percent, "status": "ok"}}}
        usage = {
            "opencode": {
                "billing_source": self.billing,
                "list_cost": 0.001,
                "allowance": 0.004,
                "tokens": {},
            }
        }
        if path == "/systemone/v1/systemone":
            self.assertEqual(data["model"], JEV)
            self.assertEqual(set(data["questions"]), {"domain", "difficulty"})
            return {
                "usage": usage,
                "answers": {"domain": {"choice": self.choice}, "difficulty": {"score": 2}},
            }
        self.assertEqual(path, "/openai/v1/chat/completions")
        return {
            "usage": usage,
            "choices": [{"message": {"content": self.answer}, "finish_reason": self.finish}],
        }

    def test_fast(self):
        code, d = route({"text": CODE}, go=self.go)
        self.assertEqual((code, d["classifier"], d["model"]), (200, "logreg", "minimax-m4"))
        self.assertEqual(self.calls[-1][1]["max_tokens"], 4096)
        self.assertEqual(d["attempts"][0]["allowance"], 0.004)
        self.assertEqual(set(PROFILE["python"]), {"minimax-m4"})

    def test_jev_and_literary(self):
        code, d = route({"text": POEM}, go=self.go)
        self.assertEqual((code, d["model"], d["difficulty"]), (200, "gemini-4-argon", 2))
        self.assertEqual(self.calls[-3][1]["state"], POEM)
        self.assertEqual(self.calls[-1][1]["reasoning_effort"], "low")
        self.assertAlmostEqual(d["cost_usd"], 0.002)
        self.assertEqual(d["jev"]["billing_source"], "go")

    def test_length(self):
        with patch("scripts.hw4_service.token_count", return_value=1025):
            self.assertEqual(route({"text": CODE}, execute=False)[1]["status"], "needs_jev")
        with patch("scripts.hw4_service.token_count", return_value=4097):
            self.assertEqual(route({"text": CODE}, go=self.go)[0], 422)

    def test_no_local_generation(self):
        with self.assertRaises(ValueError):
            route({"text": CODE, "providers": ["local"]})
        self.assertEqual(route({"text": CODE})[0], 503)
        self.assertEqual(route({"text": CODE, "domain": "math"}, go=self.go)[0], 422)

    def test_limits(self):
        for args in (
            {"max_tokens": True},
            {"deadline_ms": 30001},
            {"budget_usd": float("nan")},
            {"text": " "},
            {"max_tokens": 512},
            {"url": "x"},
            {"providers": ["go", "local"]},
        ):
            with self.assertRaises(ValueError):
                route({"text": CODE} | args, go=self.go)
        for args in ({"budget_usd": 0}, {"deadline_ms": 30}, {"budget_usd": 0.00001}):
            self.assertEqual(route({"text": CODE} | args, go=self.go)[0], 422)
        self.assertFalse(any(data for _, data in self.calls))

    def test_quota(self):
        self.percent = 95
        self.assertEqual(route({"text": POEM}, go=self.go)[0], 429)
        self.assertEqual(self.calls[-1][0], "/v1/usage")

    def test_billing(self):
        self.billing = "other"
        for text in [POEM, CODE]:
            code, d = route({"text": text}, go=self.go)
            self.assertEqual((code, d["status"]), (502, "unverified_billing"))
            self.assertNotIn("answer", d)

    def test_revision(self):
        self.go.models["minimax-m4"]["canonical_id"] = "new"
        self.assertEqual(route({"text": CODE}, go=self.go)[1]["status"], "model_changed")

    def test_limits_and_strategies(self):
        self.finish = "length"
        self.assertEqual(
            route({"text": CODE, "max_tokens": 384}, go=self.go)[1]["model"], "mimo-v2.6-flash"
        )
        d = route({"text": POEM, "strategy": "B1"}, go=self.go)[1]
        self.assertEqual((d["model"], d["status"]), ("glm-5.3-flash", "truncated"))
        self.answer = ""
        self.finish = "stop"
        code, d = route({"text": POEM}, go=self.go)
        self.assertEqual((code, len(d["attempts"])), (502, 2))

    def test_replay(self):
        rows = list(replay())
        self.assertEqual(len(rows), 60)
        self.assertEqual(sum(r["classifier"] == "jev" for r in rows), 14)
        self.assertEqual(sum(r["grade"] == "correct" for r in rows), 36)

    def test_http_load_with_mock_go(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(hw4_load, "OUT", Path(temp)),
            patch.object(hw4_plot, "OUT", Path(temp)),
            patch.object(hw4_load, "connect", return_value=self.go),
            patch("sys.argv", ["hw4_load", "route"]),
            redirect_stdout(StringIO()),
        ):
            hw4_load.main()
            with (Path(temp) / "route.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 24)
            self.assertEqual(sum(int(r["jev"]) for r in rows), 12)
            self.assertTrue(all(r["billing_source"] == "go" and r["http"] == "200" for r in rows))
            hw4_plot.route_report()
            hw4_plot.plot("route")
            for name in ("route.md", "route.png", "route_tasks.png"):
                self.assertGreater((Path(temp) / name).stat().st_size, 100)

    def test_stop_before_generation(self):
        self.percent = 95
        with (
            TemporaryDirectory() as temp,
            patch.object(hw4_load, "OUT", Path(temp)),
            patch.object(hw4_load, "connect", return_value=self.go),
            patch("sys.argv", ["hw4_load", "route"]),
            self.assertRaises(RuntimeError),
        ):
            hw4_load.main()
        self.assertEqual([x[0] for x in self.calls], ["/v1/models", "/v1/usage"])

    def test_http(self):
        with Server(0, self.go) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path, body, expected in (
                    ("/predict", json.dumps({"text": POEM}), 200),
                    ("/route", json.dumps({"text": CODE}), 200),
                    ("/route", "{", 400),
                    ("/predict", " " * 32769, 413),
                    ("/test", "{}", 404),
                ):
                    client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        client.request("POST", path, body, {"Content-Type": "application/json"})
                        response = client.getresponse()
                        self.assertEqual(response.status, expected)
                        self.assertIn("status", json.loads(response.read()))
                    finally:
                        client.close()
            finally:
                server.shutdown()
                thread.join()
