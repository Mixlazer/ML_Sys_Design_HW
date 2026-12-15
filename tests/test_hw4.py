"""Проверки контракта, политики и отказов без платных вызовов."""

import json
import os
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import patch

from scripts.hw4_service import MODELS, Server, route


def success(*args):
    return "42", "stop", None


class RouterTests(unittest.TestCase):
    def test_classifier(self):
        code, data = route({"text": "Сколько будет 2+2?"}, execute=False)
        self.assertEqual((code, data["domain"], data["attempts"]), (200, "math", []))
        self.assertGreater(data["confidence"], 0.5)
        self.assertEqual(data["model"], MODELS["qwen-4b"])

    def test_validation(self):
        for args in (
            {"text": " "},
            {"max_tokens": True},
            {"max_tokens": 513},
            {"text": "я" * 2049},
            {"budget_usd": float("nan")},
            {"providers": []},
            {"providers": ["local", "local"]},
            {"deadline_ms": 30001},
            {"url": "https://example.org"},
            {"domain": "unknown"},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                route({"text": "a"} | args, backend=success)

    def test_constraints_before_call(self):
        for args in (
            {"deadline_ms": 1},
            {"budget_usd": 0},
            {"providers": ["go"], "domain": "math"},
        ):
            code, data = route({"text": "a"} | args, backend=self.fail)
            self.assertEqual((code, data["attempts"]), (422, []))

    def test_retry(self):
        with patch(
            "scripts.hw4_service.generate", side_effect=[TimeoutError(), success()]
        ) as backend:
            code, data = route({"text": "a"}, backend=backend)
        self.assertEqual((code, data["model"], data["answer"]), (200, MODELS["qwen-1.7b"], "42"))
        self.assertEqual([a["status"] for a in data["attempts"]], ["timeout", "ok"])

    def test_two_failures(self):
        def fail(*args):
            raise OSError("private")

        code, data = route({"text": "a"}, backend=fail)
        self.assertEqual((code, len(data["attempts"])), (502, 2))
        self.assertNotIn("private", str(data))

    def test_budget_and_strategy(self):
        for args in ({"strategy": "B1"}, {"budget_usd": 0.00006}):
            code, data = route({"text": "a", "domain": "math"} | args, backend=success)
            self.assertEqual(code, 200)
            self.assertNotEqual(data["model"], MODELS["qwen-4b"])

    def test_cloud_opt_in(self):
        args = {"text": "Write Python code", "domain": "python", "providers": ["go"]}
        with patch.dict(os.environ, {"ALLOW_GO": "0", "OPENCODE_API_KEY": "test"}):
            self.assertEqual(route(args, execute=False)[0], 422)
        with patch.dict(os.environ, {"ALLOW_GO": "1", "OPENCODE_API_KEY": "test"}):
            code, data = route(args, backend=lambda *_: ("x", "length", 0.00001))
            self.assertEqual(
                (code, data["status"], data["model"]), (200, "truncated", "mimo-v2.6-flash")
            )
            self.assertEqual(route(args | {"budget_usd": 0}, execute=False)[0], 422)
            self.assertEqual(
                route(args | {"providers": ["local"]}, execute=False)[1]["provider"], "local"
            )

    def test_http(self):
        with Server(0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path, body, expected in (
                    ("/predict", b'{"text":"hello"}', 200),
                    ("/route", b"{", 400),
                    ("/route", b'{"text":"a","budget_usd":0}', 422),
                    ("/predict", b" " * 32769, 413),
                    ("/test", b"{}", 404),
                ):
                    client = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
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
