"""Вызовы известных моделей OpenCode Go с учётом использования подписки."""

import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

BASE = "https://opencode.ai/inference/go"
PYTHON_POOL = ("mimo-v2.6-flash", "deepseek-v4.1-flash", "minimax-m4", "glm-5.3")
LITERARY_POOL = ("glm-5.3-flash", "deepseek-v4.1-flash", "qwen4-max", "gemini-4-argon")
JEV = "jev-1.14"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def go_token(opencode: str | None) -> str:
    if token := os.environ.get("OPENCODE_API_KEY"):
        return token
    if not opencode:
        raise ValueError("Укажите OPENCODE_API_KEY или путь к CLI OpenCode через --opencode")
    # Берём только активный доступ к OpenCode. Секреты остаются в памяти процесса.
    exported = subprocess.run(
        [str(Path(opencode)), "auth", "export", "opencode"],
        capture_output=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    for entry in json.loads(exported.stdout):
        if entry.get("active"):
            value = entry["value"]
            token = value.get("access") or value.get("key")
            if token:
                return token
    raise ValueError("В OpenCode нет активного сохранённого доступа")


def go_request(path: str, token: str = "", data=None, timeout: float = 30):
    headers = {"Content-Type": "application/json", "User-Agent": "smart-llm-router-hw3/0.1"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if data and path.endswith("/chat/completions"):
        headers["x-opencode-session"] = str(uuid4())
    request = Request(BASE + path, None if data is None else json.dumps(data).encode(), headers)
    with build_opener(NoRedirect).open(request, timeout=timeout) as response:
        return json.load(response)


def quota(token: str):
    meters = go_request("/v1/usage", token)["usage"]
    if any(
        meter["status"] != "ok" or meter["percent"] >= 95
        for meter in meters.values()
        if isinstance(meter, dict) and "percent" in meter
    ):
        raise RuntimeError("Прогон остановлен перед исчерпанием квоты OpenCode Go")
    return {
        name: meter["percent"]
        for name, meter in meters.items()
        if isinstance(meter, dict) and "percent" in meter
    }


def catalog():
    ids = {*PYTHON_POOL, *LITERARY_POOL, JEV}
    result = {}
    for row in go_request("/v1/models")["data"]:
        if row["id"] in ids:
            result[row["id"]] = {
                "revision": row["canonical_id"],
                "type": row["type"],
                "limits": row["limit"],
                "cost": row["cost"]["text"],
                "monthly_usage": row["go"]["monthly_usage"],
            }
    if (
        set(result) != ids
        or result["deepseek-v4.1-flash"]["revision"] != "deepseek/deepseek-v4.1-flash-1017"
    ):
        raise RuntimeError("Каталог изменился. Перед прогоном проверьте версии кандидатов")
    return result


def chat_answer(token: str, endpoint: str, text: str, max_output: int, system: str, effort=None):
    started = time.perf_counter()
    settings = {} if effort is None else {"reasoning_effort": effort}
    try:
        answer = go_request(
            "/openai/v1/chat/completions",
            token,
            {
                "model": endpoint,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                "max_tokens": max_output,
                "stream": False,
                **settings,
            },
        )
    except HTTPError as exc:
        # При проблеме с доступом останавливаемся, не заполняя матрицу фиктивными ответами.
        if exc.code in (401, 403, 429):
            raise
        return {"status": f"http_{exc.code}", "seconds": time.perf_counter() - started}
    except (TimeoutError, URLError):
        return {"status": "transport", "seconds": time.perf_counter() - started}
    elapsed = time.perf_counter() - started
    choice = answer["choices"][0]
    usage = answer["usage"]
    billing = usage["opencode"]
    if billing["billing_source"] != "go":
        raise RuntimeError("OpenCode сообщил об источнике оплаты вне подписки Go")
    return {
        "status": "ok",
        "seconds": elapsed,
        "answer": choice["message"].get("content") or "",
        "stop": choice["finish_reason"],
        "list_cost": billing["list_cost"],
        "allowance": billing["allowance"],
        "tokens": billing["tokens"],
    }
