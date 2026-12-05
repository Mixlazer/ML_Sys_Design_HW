"""Сбор парных измерений Ollama для домашнего задания №3."""

import argparse
import hashlib
import json
import random
import sqlite3
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.fetch_data import read_cached_payload, read_lock
from scripts.hw3_data import RAW, SEED, WASM, prepare
from scripts.hw3_grade import PythonGrader, grade

MODELS = {
    "qwen-4b": "qwen3:4b-instruct-2507-q4_K_M",
    "qwen-1.7b": "qwen3:1.7b-q4_K_M",
    "qwen-0.6b": "qwen3:0.6b-q4_K_M",
}
DEADLINE = 30
OLLAMA = "http://127.0.0.1:11434"
SYSTEM = "Follow the user instructions. Provide only the requested answer."
MAX_OUTPUT = {"general": 16, "math": 24, "python": 192}
STRUCTURED_SYSTEM = "Solve the task. Place the final answer in the JSON field answer."
ANSWER_TYPES = {
    "math": {"type": "number"},
    "general": {"type": "integer", "enum": [1, 2, 3, 4]},
}
SESSION = RAW / "hw3"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def api(path: str, data=None, timeout: float = DEADLINE):
    payload = json.dumps(data).encode() if data is not None else None
    request = Request(OLLAMA + path, payload, {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def generate(model: str, text: str, max_output: int, warmup=False, domain=None):
    started = time.perf_counter()
    outcome = "ok"
    response = {}
    schema = ANSWER_TYPES.get(domain)
    system = STRUCTURED_SYSTEM if schema else SYSTEM
    try:
        request = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "stream": False,
            "keep_alive": "20m",
            "options": {
                "num_ctx": 4608,
                "num_predict": max_output,
                "temperature": 0,
                "seed": SEED,
            },
        }
        if schema:
            request["format"] = {
                "type": "object",
                "properties": {"answer": schema},
                "required": ["answer"],
                "additionalProperties": False,
            }
        if "instruct-2507" not in model:
            request["think"] = False
        response = api("/api/chat", request, timeout=60 if warmup else DEADLINE)
    except HTTPError as exc:
        # Ошибку настройки или отсутствующую модель нельзя учитывать как ответ.
        if exc.code < 500 or warmup:
            raise
        outcome = "error"
    except TimeoutError:
        outcome = "timeout"
    except URLError as exc:
        if not isinstance(exc.reason, TimeoutError):
            raise
        outcome = "timeout"
    seconds = time.perf_counter() - started
    if not warmup and seconds > DEADLINE:
        outcome = "timeout"
    if response and not response.get("done"):
        outcome = "error"
    answer = response.get("message", {}).get("content", "")
    return {
        "status": outcome,
        "answer": answer,
        "seconds": seconds,
        "load_seconds": response.get("load_duration", 0) / 1e9,
        "prompt_tokens": response.get("prompt_eval_count", 0),
        "output_tokens": response.get("eval_count", 0),
        "stop": response.get("done_reason", ""),
    }


def collect(tasks: list[dict], model_id: str, part: str, judge: PythonGrader):
    model = MODELS[model_id]
    models = {row["name"]: row for row in api("/api/tags")["models"]}
    entry = models[model]
    expected = read_lock("hw3_sources.lock.json")["models"][model]
    if entry["digest"] != expected:
        raise ValueError(f"Ревизия Ollama не совпала: {model}")
    if entry.get("remote_host") or model.endswith("-cloud"):
        raise ValueError(f"В локальном прогоне требуется локальная модель: {model}")
    metadata = {
        "endpoint": model_id,
        "name": model,
        "digest": entry["digest"],
        "ollama": api("/api/version")["version"],
        "system": SYSTEM,
        "max_output": MAX_OUTPUT,
        "structured_system": STRUCTURED_SYSTEM,
        "structured_answer_types": ANSWER_TYPES,
        "seed": SEED,
    }
    meta_path = SESSION / f"{model_id}.json"
    if meta_path.exists() and read_json(meta_path) != metadata:
        raise ValueError("Конфигурация кандидата изменилась. Используйте отдельный кеш.")
    write_json(meta_path, metadata)
    include = {"development": {"profile", "validation"}, "heldout": {"test", "external"}}[part]
    rows = [row for row in tasks if row["split"] in include]
    random.Random(SEED).shuffle(rows)
    with sqlite3.connect(SESSION / "attempts.db") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS attempts (endpoint TEXT, task_id TEXT, fingerprint TEXT, "
            "measurement TEXT, PRIMARY KEY (endpoint, task_id))"
        )
        cached = dict(
            db.execute("SELECT task_id, fingerprint FROM attempts WHERE endpoint=?", (model_id,))
        )
        pending = []
        for row in rows:
            fingerprint = hashlib.sha256(
                json.dumps(row, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            if row["task_id"] in cached:
                if cached[row["task_id"]] != fingerprint:
                    raise ValueError(f"Задание изменилось: {row['task_id']}")
            else:
                pending.append((row, fingerprint))
        print(f"{model_id}, {part}: осталось {len(pending)} из {len(rows)}", flush=True)
        if not pending:
            return
        for _ in range(3):
            warm = generate(model, "Return the digit 4.", 16, warmup=True)
            if warm["status"] != "ok" or not warm["answer"].strip():
                raise RuntimeError(f"Прогрев завершился ошибкой: {model}")
        for index, (row, fingerprint) in enumerate(pending, 1):
            attempt = generate(model, row["input"], MAX_OUTPUT[row["domain"]], domain=row["domain"])
            attempt["grade"] = (
                grade(row, attempt["answer"], judge)
                if attempt["status"] == "ok"
                else attempt["status"]
            )
            with db:
                db.execute(
                    "INSERT INTO attempts VALUES (?, ?, ?, ?)",
                    (
                        model_id,
                        row["task_id"],
                        fingerprint,
                        json.dumps(attempt, ensure_ascii=False),
                    ),
                )
            if index % 40 == 0 or index == len(pending):
                print(f"{model_id}, {part}: {index}/{len(pending)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "development", "heldout"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--domain", choices=("math", "general", "python"))
    args = parser.parse_args()
    if args.step == "prepare":
        for item in read_lock("hw3_sources.lock.json")["files"]:
            if args.domain in ("math", "general") and not item["file"].endswith(".parquet"):
                continue
            read_cached_payload(item)
        for domain in [args.domain] if args.domain else ("math", "general", "python"):
            rows = prepare(RAW / "argos-en-ru-full.argosmodel", domain)
            write_json(SESSION / f"{domain}.json", rows)
            print(f"{domain}: {len(rows)} заданий", flush=True)
        return
    if args.step == "heldout" and not (SESSION / "policy.json").exists():
        parser.error("Сначала зафиксируйте политику командой python -m scripts.hw3_report fit")
    if args.domain and args.step == "heldout":
        parser.error("Замороженная политика проверяется сразу на всех доменах")
    domains = [args.domain] if args.domain else ["math", "general", "python"]
    rows = [row for domain in domains for row in read_json(SESSION / f"{domain}.json")]
    judge = PythonGrader(WASM) if "python" in domains else None
    for model in [args.model] if args.model else MODELS:
        collect(rows, model, args.step, judge)


if __name__ == "__main__":
    main()
