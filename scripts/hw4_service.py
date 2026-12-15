"""Локальный HTTP-сервис маршрутизации. Для запуска достаточно Python 3.12."""

import argparse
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
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

REPORTS = Path(__file__).resolve().parents[1] / "reports"
POLICY = json.loads((REPORTS / "hw3/policy.json").read_bytes())
CLOUD = {
    domain: json.loads((REPORTS / f"hw3/revision/{name}.json").read_bytes())
    for domain, name in (("python", "cloud_python"), ("literary_ru", "literary"))
}
with gzip.open(REPORTS / "hw4/domain.json.gz") as source:
    MODEL = json.load(source)
MODELS = {row["endpoint"]: row["name"] for row in POLICY["models"]}
CLOCK = time.perf_counter
FIELDS = {"text", "domain", "providers", "budget_usd", "deadline_ms", "max_tokens", "strategy"}
LOCAL_RATE = 0.0002  # Условная стоимость секунды занятого исполнителя в долларах.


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
        raise ValueError("Ожидается объект JSON с известными полями")
    args = {
        "providers": ["local"],
        "deadline_ms": 30000,
        "max_tokens": 128,
        "budget_usd": 0.01,
        "strategy": "MVP",
        "domain": None,
    } | body
    text = args.get("text")
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > 4096:
        raise ValueError("Нужен непустой текст до 4096 байт UTF-8")
    if args["domain"] not in [None, *MODEL["classes"]] or args["strategy"] not in (
        "MVP",
        "B0",
        "B1",
    ):
        raise ValueError("Неизвестный домен или стратегия")
    allowed = args["providers"]
    if (
        not isinstance(allowed, list)
        or not 1 <= len(allowed) <= 2
        or any(p not in ("local", "go") for p in allowed)
        or len(set(allowed)) != len(allowed)
    ):
        raise ValueError("Выберите провайдеров local и/или go без повторений")
    for field, limit in (("max_tokens", 512), ("deadline_ms", 30000)):
        if type(args[field]) is not int or not 1 <= args[field] <= limit:
            raise ValueError(f"{field} должно быть целым числом от 1 до {limit}")
    if type(args["budget_usd"]) not in (int, float) or not 0 <= args["budget_usd"] <= 100:
        raise ValueError("Бюджет должен быть числом от 0 до 100 долларов")
    return args


def plan(args, cloud_enabled):
    text = args["text"]
    prediction, confidence = classify(text)
    domain = args["domain"] or prediction
    ru = len(re.findall("[а-яё]", text.lower()))
    en = len(re.findall("[a-z]", text.lower()))
    lang = "ru" if ru > en else "en"
    strategy = args["strategy"]
    choices = []
    for provider in args["providers"]:
        if provider == "local":
            profiles = {
                r["endpoint"]: r
                for r in POLICY["resources"]
                if r["domain"] == (domain if domain != "literary_ru" else "*")
            }
            order = [POLICY["B0"], POLICY["reserve"]]
            if strategy == "B1":
                order = sorted(profiles, key=lambda k: (profiles[k]["cost"], profiles[k]["p95"], k))
            for key in order:
                choices.append(
                    {
                        "provider": "local",
                        "model": MODELS[key],
                        "p95_s": profiles[key]["p95"],
                        "reason": "min_cost"
                        if strategy == "B1"
                        else "baseline"
                        if key == POLICY["B0"]
                        else "reserve",
                    }
                )
        elif cloud_enabled and domain in CLOUD and (args["domain"] or confidence >= 0.5):
            report = CLOUD[domain]
            key = report["policy"][strategy].get(lang)
            if key:
                info = report["manifest"]["models"][key]
                upper = (
                    (len(text.encode()) + 128) * info["cost"]["input"]["price"]
                    + args["max_tokens"] * info["cost"]["output"]["price"]
                ) / 1e6
                choices.append(
                    {
                        "provider": "go",
                        "model": key,
                        "p95_s": report["validation"][key]["p95_s"],
                        "reason": "hw3_policy",
                        "estimate_usd": upper,
                    }
                )
    return {
        "domain": domain,
        "language": lang,
        "prediction": prediction,
        "confidence": confidence,
        "strategy": strategy,
        "candidates": choices,
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def generate(candidate, args, timeout):
    local = candidate["provider"] == "local"
    data = {
        "model": candidate["model"],
        "stream": False,
        "messages": [{"role": "user", "content": args["text"]}],
    }
    headers = {"Content-Type": "application/json"}
    if local:
        port = int(os.getenv("OLLAMA_PORT", "11434"))
        url = f"http://127.0.0.1:{port}/api/chat"
        data["options"] = {
            "num_predict": args["max_tokens"],
            "num_ctx": 5120,
            "temperature": 0,
            "seed": 42,
        }
        if os.getenv("OLLAMA_CPU") == "1":
            data["options"]["num_gpu"] = 0
        if "instruct" not in candidate["model"]:
            data["think"] = False
    else:
        url = "https://opencode.ai/inference/go/openai/v1/chat/completions"
        headers["Authorization"] = "Bearer " + os.environ["OPENCODE_API_KEY"]
        headers["x-opencode-session"] = str(uuid4())
        data["max_tokens"] = args["max_tokens"]
    request = Request(url, json.dumps(data).encode(), headers)
    with build_opener(ProxyHandler({}), NoRedirect).open(request, timeout=timeout) as response:
        result = json.loads(response.read(1048576))
    if local:
        return result["message"]["content"], result["done_reason"], None
    choice = result["choices"][0]
    return (
        choice["message"]["content"],
        choice["finish_reason"],
        float(result["usage"]["opencode"]["list_cost"]),
    )


def route(body, *, execute=True, backend=generate, started=None):
    start = CLOCK() if started is None else started
    args = validate(body)
    deadline = start + args["deadline_ms"] / 1000
    enabled = os.getenv("ALLOW_GO") == "1" and bool(os.getenv("OPENCODE_API_KEY"))
    result = plan(args, enabled)
    attempts = []
    result.update(attempts=attempts, route_ms=round((CLOCK() - start) * 1000, 4), cost_usd=0.0)
    status = 422
    for candidate in result["candidates"]:
        if len(attempts) >= 2:
            break
        remaining = deadline - CLOCK()
        budget = args["budget_usd"] - result["cost_usd"]
        local = candidate["provider"] == "local"
        timeout = min(remaining, budget / LOCAL_RATE) if local else remaining
        if timeout < candidate["p95_s"] or budget < candidate.get("estimate_usd", 0):
            continue
        result.update(
            model=candidate["model"], provider=candidate["provider"], reason=candidate["reason"]
        )
        if not execute:
            return 200, dict(result, status="planned")
        before = CLOCK()
        cost = None
        answer = None
        try:
            answer, stop, cost = backend(candidate, args, timeout)
            if not isinstance(answer, str) or not answer.strip() or stop not in ("stop", "length"):
                raise ValueError
            if not local and (not math.isfinite(cost) or cost < 0):
                cost = None
                raise ValueError
            outcome = "truncated" if stop == "length" else "ok"
        except TimeoutError:
            outcome = "timeout"
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            outcome = "provider_error"
        elapsed = CLOCK() - before
        if elapsed >= timeout or CLOCK() >= deadline:
            outcome = "timeout"
        if local:
            cost = elapsed * LOCAL_RATE
        result["cost_usd"] += cost if cost is not None else candidate["estimate_usd"]
        attempts.append(
            {
                "model": candidate["model"],
                "provider": candidate["provider"],
                "status": outcome,
                "ms": round(elapsed * 1000, 3),
                "cost_usd": cost,
                "estimated": local or cost is None,
            }
        )
        if outcome in ("ok", "truncated"):
            return 200, dict(result, status=outcome, answer=answer)
        status = 504 if outcome == "timeout" else 502
    return status, dict(
        result, status={422: "no_route", 502: "provider_error", 504: "timeout"}[status]
    )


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
            self.send_json(200, {"status": "ready", "classes": MODEL["classes"]})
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
                code, out = route(body, execute=execute, started=start)
            finally:
                slots.release()
        except (ValueError, RecursionError):
            return self.send_json(400, {"status": "invalid_input"})
        out["elapsed_ms"] = round((CLOCK() - start) * 1000, 4)
        self.send_json(code, out)


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, port):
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
    with Server(parser.parse_args().port) as server:
        server.serve_forever()
