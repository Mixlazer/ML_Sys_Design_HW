"""HTTP-сервис для маршрутизации запросов через подписку OpenCode Go."""

import argparse
import csv
import gzip
import json
import math
import os
import re
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError

from scripts.hw3_go import JEV, go_request, go_token

REPORTS = Path(__file__).resolve().parents[1] / "reports"
REV = REPORTS / "hw3/revision"
NAMES = {"python": "cloud_python", "literary_ru": "literary"}
CLOUD = {k: json.loads((REV / f"{name}.json").read_bytes()) for k, name in NAMES.items()}
CASCADE = json.loads((REV / "cascade.json").read_bytes())["policy"]["selected"]
with gzip.open(REPORTS / "hw4/domain.json.gz") as source:
    MODEL = json.load(source)
CLOCK = time.perf_counter
FIELDS = {"text", "domain", "providers", "budget_usd", "deadline_ms", "max_tokens", "strategy"}


def profiles():
    """Используем только полностью собранные части повторного прогона."""
    result = {}
    for domain, name in NAMES.items():
        split = "validation" if domain == "python" else "profile"
        size = 48 if domain == "python" else 24
        with (REV / f"limit-4096/{name}_partial.csv").open(encoding="utf-8") as file:
            rows = [r for r in csv.DictReader(file) if r["split"] == split]
        candidates = {}
        for model in CLOUD[domain]["manifest"]["models"]:
            sample = [r for r in rows if r["endpoint"] == model]
            if len({r["task_id"] for r in sample}) != size or len(sample) != size:
                raise ValueError(f"Неполная выборка для {model}")
            times = sorted(float(r["seconds"]) for r in sample)
            rank = (size - 1) * 0.95
            p95 = times[int(rank)] + (rank % 1) * (times[math.ceil(rank)] - times[int(rank)])
            prices = [float(r["list_cost"]) for r in sample if r["list_cost"]]
            if p95 < 30 and len(prices) >= 0.95 * size:
                candidates[model] = {
                    "p95": p95,
                    "quality": sum(r["grade"] == "correct" for r in sample) / size,
                    "price": sum(prices) / len(prices),
                }
        result[domain] = candidates
    return result


PROFILE = profiles()


def classify(text):
    """Символьный TF-IDF и логистическая регрессия из hw3_cascade."""
    text = re.sub(r"\s\s+", " ", text.lower())
    counts = Counter(text[i : i + n] for n in (3, 4, 5) for i in range(len(text) - n + 1))
    norm = 0.0
    scores = [0.0] * len(MODEL["classes"])
    for gram, count in counts.items():
        row = MODEL["weights"].get(gram)
        if row:
            value = (1 + math.log(count)) * row[0]
            norm += value**2
            for i, weight in enumerate(row[1:]):
                scores[i] += value * weight
    scale = (math.sqrt(norm) or 1) * 10000
    probs = [math.exp(b + x / scale) for b, x in zip(MODEL["bias"], scores, strict=True)]
    return MODEL["classes"][probs.index(max(probs))], round(max(probs) / sum(probs), 6)


def validate(body):
    if not isinstance(body, dict) or body.keys() - FIELDS:
        raise ValueError
    args = {
        "providers": ["go"],
        "deadline_ms": 30000,
        "max_tokens": 4096,
        "budget_usd": 0.2,
        "strategy": "MVP",
        "domain": None,
    } | body
    text = args.get("text")
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > 16384:
        raise ValueError
    if args["providers"] != ["go"] or args["domain"] not in [None, *MODEL["classes"]]:
        raise ValueError
    if args["strategy"] not in ("MVP", "B0", "B1"):
        raise ValueError
    if type(args["max_tokens"]) is not int or args["max_tokens"] not in (384, 4096):
        raise ValueError
    if type(args["deadline_ms"]) is not int or not 1 <= args["deadline_ms"] <= 30000:
        raise ValueError
    if type(args["budget_usd"]) not in (int, float) or not 0 <= args["budget_usd"] <= 100:
        raise ValueError
    return args


def token_count(text):
    # Один токен cl100k_base содержит хотя бы один байт.
    if len(text.encode()) <= CASCADE["length"]:
        return None
    import tiktoken

    return len(tiktoken.get_encoding("cl100k_base").encode_ordinary(text))


def candidates(domain, language, args):
    if domain not in CLOUD or (domain == "literary_ru" and language != "ru"):
        return []
    report = CLOUD[domain]
    strategy = args["strategy"]
    if args["max_tokens"] == 384:
        model = report["policy"][strategy][language]
        return [(model, report["validation"][model]["p95_s"])]
    pool = PROFILE[domain]
    order = sorted(
        pool,
        key=lambda k: (
            0 if strategy == "B1" else -pool[k]["quality"],
            pool[k]["price"],
            pool[k]["p95"],
            k,
        ),
    )
    return [(k, pool[k]["p95"]) for k in order]


def estimate(prices, text, limit):
    return (
        (len(text.encode()) + 512) * prices["input"]["price"] + limit * prices["output"]["price"]
    ) / 1e6


class Stop(Exception):
    def __init__(self, status, reason):
        self.status = status
        self.reason = reason


def remaining(deadline):
    seconds = deadline - CLOCK()
    if seconds <= 0:
        raise Stop(504, "timeout")
    return seconds


class Go:
    def __init__(self, token):
        self.token = token
        self.models = {}
        if token:
            from scripts.hw3_cascade import QUESTIONS, baseline_domain
            from scripts.hw3_cloud_literary import SYSTEM

            self.questions = QUESTIONS
            self.rules = baseline_domain
            self.system = SYSTEM
            self.models = {r["id"]: r for r in go_request("/v1/models", timeout=10)["data"]}

    def check(self, deadline):
        if not self.token:
            raise Stop(503, "go_not_configured")
        meters = go_request("/v1/usage", self.token, timeout=remaining(deadline))["usage"]
        active = [m for m in meters.values() if isinstance(m, dict) and "percent" in m]
        if not active or any(m.get("status") != "ok" or not 0 <= m["percent"] < 95 for m in active):
            raise Stop(429, "quota")

    def price(self, key, revision):
        row = self.models.get(key)
        if not row or row.get("canonical_id") != revision:
            raise Stop(503, "model_changed")
        return row["cost"]["text"]

    def call(self, path, data, deadline, limit=30):
        result = go_request(path, self.token, data, timeout=min(limit, remaining(deadline)))
        usage = result.get("usage", {}).get("opencode", {})
        if usage.get("billing_source") != "go":
            raise Stop(502, "unverified_billing")
        cost = float(usage["list_cost"])
        if not math.isfinite(cost) or cost < 0:
            raise Stop(502, "invalid_cost")
        return result, {
            "model": data["model"],
            "list_cost": cost,
            "allowance": usage.get("allowance"),
            "tokens": usage.get("tokens"),
            "billing_source": "go",
        }


def route(body, *, execute=True, go=None, started=None):
    start = CLOCK() if started is None else started
    args = validate(body)
    text = args["text"]
    deadline = start + args["deadline_ms"] / 1000
    prediction, confidence = classify(text)
    ru = len(re.findall("[а-яё]", text.lower()))
    en = len(re.findall("[a-z]", text.lower()))
    language = "ru" if ru > en else "en"
    domain = args["domain"] or prediction
    result = {
        "provider": "go",
        "strategy": args["strategy"],
        "domain": domain,
        "language": language,
        "max_tokens": args["max_tokens"],
        "prediction": prediction,
        "confidence": confidence,
        "classifier": "declared" if args["domain"] else "logreg",
        "difficulty": None,
        "policy": "pilot_4096" if args["max_tokens"] == 4096 else "hw3_384",
        "attempts": [],
        "cost_usd": 0.0,
    }

    def finish(code, status):
        result.setdefault("route_ms", round((CLOCK() - start) * 1000, 4))
        if result["attempts"] and result["attempts"][-1]["status"] == "unknown":
            result["attempts"][-1]["status"] = status
            result["cost_usd"] = None
        return code, dict(result, status=status)

    try:
        if not args["budget_usd"]:
            return finish(422, "budget")
        try:
            count = token_count(text)
        except (OSError, ValueError, ImportError):
            return finish(503, "tokenizer_unavailable")
        if count and count > 4096:
            return finish(422, "input_limit")
        need = not args["domain"] and (
            confidence < CASCADE["confidence"] or (count or 0) > CASCADE["length"]
        )
        result["needs_jev"] = need
        if need and not execute:
            return finish(200, "needs_jev")
        if execute:
            if go is None:
                return finish(503, "go_not_configured")
            go.check(deadline)
        if need:
            prices = go.price(JEV, CLOUD["literary_ru"]["manifest"]["judge"])
            if estimate(prices, text, 512) > args["budget_usd"]:
                return finish(422, "budget")
            before = CLOCK()
            decision, usage = go.call(
                "/systemone/v1/systemone",
                {"model": JEV, "state": text, "questions": go.questions},
                deadline,
                12,
            )
            result["jev"] = dict(usage, ms=round((CLOCK() - before) * 1000, 3))
            result["cost_usd"] += usage["list_cost"]
            result["difficulty"] = decision["answers"]["difficulty"]["score"]
            domain = decision["answers"]["domain"]["choice"]
            if domain not in MODEL["classes"]:
                domain = go.rules(text, count or 0)
                result["classifier"] = "rules_fallback"
            else:
                result["classifier"] = "jev"
            result["domain"] = domain
            go.check(deadline)
        if domain == "literary_ru":
            language = result["language"] = "ru"
        options = candidates(domain, language, args)
        result["candidates"] = [key for key, _ in options]
        if not options:
            return finish(422, "unsupported_domain")
        for key, p95 in options:
            info = CLOUD[domain]["manifest"]["models"][key]
            prices = go.price(key, info["revision"]) if execute else info["cost"]
            upper = estimate(prices, text, args["max_tokens"])
            if upper + result["cost_usd"] > args["budget_usd"] or p95 > remaining(deadline):
                continue
            result.update(
                model=key,
                estimate_usd=upper,
                p95_s=p95,
                reason=(
                    "hw3_policy"
                    if args["max_tokens"] == 384
                    else "lowest_profile_cost"
                    if args["strategy"] == "B1"
                    else "best_observed_feasible_quality"
                ),
            )
            if not execute:
                return finish(200, "planned")
            system = (
                go.system if domain == "literary_ru" else "Return only the requested Python code."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
            data = {
                "model": key,
                "messages": messages,
                "max_tokens": args["max_tokens"],
                "stream": False,
            }
            if domain == "literary_ru":
                data["reasoning_effort"] = "low"
            result.setdefault("route_ms", round((CLOCK() - start) * 1000, 4))
            before = CLOCK()
            attempt = {"model": key, "status": "unknown", "list_cost": None}
            result["attempts"].append(attempt)
            try:
                reply, usage = go.call("/openai/v1/chat/completions", data, deadline)
                attempt.update(usage)
                result["cost_usd"] += usage["list_cost"]
                remaining(deadline)
                choice = reply["choices"][0]
                answer = choice["message"]["content"]
                stop = choice["finish_reason"]
                if (
                    not isinstance(answer, str)
                    or not answer.strip()
                    or stop not in ("stop", "length")
                ):
                    attempt["status"] = "invalid_answer"
                    if stop == "length":
                        return finish(502, "empty_generation")
                    if len(result["attempts"]) == 1 and len(options) > 1:
                        go.check(deadline)
                        continue
                    return finish(502, "invalid_answer")
                attempt["status"] = "truncated" if stop == "length" else "ok"
                result["answer"] = answer
                return finish(200, attempt["status"])
            finally:
                attempt["ms"] = round((CLOCK() - before) * 1000, 3)
        return finish(502, "invalid_answer") if result["attempts"] else finish(422, "no_route")
    except Stop as exc:
        return finish(exc.status, exc.reason)
    except HTTPError as exc:
        return finish(429, "quota") if exc.code == 429 else finish(502, "go_http_error")
    except TimeoutError:
        return finish(504, "timeout")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return finish(502, "go_error")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, status, payload):
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(
                200,
                {
                    "status": "ready",
                    "go_configured": bool(self.server.go and self.server.go.token),
                    "classes": MODEL["classes"],
                },
            )
        else:
            self.send_error(404)

    def do_POST(self):
        start = CLOCK()
        self.close_connection = True
        if self.path not in ("/route", "/predict"):
            return self.send_json(404, {"status": "not_found"})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"status": "content_type"})
        if (
            self.headers.get("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            return self.send_json(400, {"status": "framing"})
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 32768:
                self.send_json(413, {"status": "size"})
                if size > 0:
                    self.connection.settimeout(0.2)
                    self.rfile.read(min(size, 65536))
                return
            body = json.loads(self.rfile.read(size))
            execute = self.path == "/route"
            slots = self.server.generation if execute else self.server.prediction
            if not slots.acquire(False):
                return self.send_json(503, {"status": "busy"})
            try:
                code, out = route(body, execute=execute, go=self.server.go, started=start)
            finally:
                slots.release()
        except (ValueError, RecursionError):
            return self.send_json(400, {"status": "invalid_input"})
        out["elapsed_ms"] = round((CLOCK() - start) * 1000, 4)
        self.send_json(code, out)


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, port, go=None):
        self.go = go
        self.prediction = threading.BoundedSemaphore(32)
        self.generation = threading.BoundedSemaphore(4)
        super().__init__(("127.0.0.1", port), Handler)

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(5)
        return conn, address


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--opencode")
    args = parser.parse_args()
    token = go_token(args.opencode) if args.opencode or os.getenv("OPENCODE_API_KEY") else None
    with Server(args.port, Go(token)) as server:
        server.serve_forever()
