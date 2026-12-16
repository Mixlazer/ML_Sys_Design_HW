"""Нагрузочный тест через TCP с постоянным числом активных клиентов."""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

from scripts.hw3_go import go_token
from scripts.hw4_service import CLOCK, REPORTS, Go, Server, Stop

OUT = REPORTS / "hw4"
TASKS = [
    "Напиши функцию на Python, которая возвращает сумму двух чисел.",
    "Write a Python function to sort a list of integers.",
    "Напиши функцию на Python, которая находит самый длинный префикс.",
    "Write a Python function to count distinct words in a string.",
    "Напиши короткое двустишие о снеге.",
    "Напиши одну строку басни о лисе.",
    "Сочини хокку о тумане на Неве.",
    "Напиши короткую притчу о старых часах.",
]


def request(port, path, index):
    text = TASKS[index % len(TASKS)]
    payload = json.dumps({"text": text, "max_tokens": 4096}, ensure_ascii=False).encode()
    client = HTTPConnection("127.0.0.1", port, timeout=35)
    start = time.perf_counter()
    try:
        client.request("POST", "/" + path, payload, {"Content-Type": "application/json"})
        response = client.getresponse()
        data = json.loads(response.read())
        code = response.status
        if code == 200 and path == "route" and not data.get("answer"):
            raise ValueError("Нет ответа")
    except (OSError, ValueError):
        code, data = 0, {"status": "client_error"}
    finally:
        client.close()
    if (
        path == "route"
        and code == 200
        and (not data["attempts"] or any(a.get("billing_source") != "go" for a in data["attempts"]))
    ):
        raise RuntimeError("Не подтверждён источник оплаты Go")
    row = {
        "i": index,
        "nbytes": len(text.encode()),
        "http": code,
        "status": data["status"],
        "model": data.get("model", ""),
        "jev": int("jev" in data),
        "list_cost": data.get("cost_usd", "") if path == "route" else "",
        "attempts": len(data.get("attempts", [])),
        "route_ms": data.get("route_ms", ""),
        "ms": round((time.perf_counter() - start) * 1000, 4),
    }

    if path == "route":
        row["jev_ms"] = data.get("jev", {}).get("ms", "")
        row["billing_source"] = (
            data["attempts"][-1].get("billing_source", "") if data.get("attempts") else ""
        )
        row["allowance"] = data["attempts"][-1].get("allowance", "") if data.get("attempts") else ""
    return row


def quantile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def check_response(row):
    if row["http"] in (429, 503) or row["status"] in (
        "unverified_billing",
        "go_http_error",
        "go_error",
    ):
        raise RuntimeError(f"HTTP {row['http']}, {row['status']}. Следующие запросы остановлены.")


def run(port, path, clients, count):
    barrier = threading.Barrier(clients)
    stop = threading.Event()

    def worker(offset):
        barrier.wait()
        batch = []
        for i in range(offset, count, clients):
            if stop.is_set():
                break
            try:
                row = request(port, path, i)
                check_response(row)
            except RuntimeError:
                stop.set()
                raise
            batch.append(row)
        return batch

    with ThreadPoolExecutor(clients) as pool:
        start = time.perf_counter()
        rows = [row for batch in pool.map(worker, range(clients)) for row in batch]
        elapsed = time.perf_counter() - start
    for row in rows:
        row.update(clients=clients, seconds=round(elapsed, 6))
    delays = [r["ms"] for r in rows]
    print(
        path,
        clients,
        count,
        round(count / elapsed, 2),
        [round(quantile(delays, q), 2) for q in (0.5, 0.95, 0.99)],
        sum(r["http"] != 200 for r in rows),
        flush=True,
    )
    return rows


def connect(opencode):
    if not opencode and not os.getenv("OPENCODE_API_KEY"):
        desktop = (
            Path.home() / "AppData/Local/Programs/@opencode-aidesktop/resources/opencode-cli.exe"
        )
        opencode = str(desktop) if desktop.is_file() else shutil.which("opencode")
    try:
        token = go_token(opencode)
    except subprocess.CalledProcessError as exc:
        if "opencode.log" in (exc.stderr or ""):
            raise RuntimeError(
                "CLI не может открыть журнал opencode.log. Запустите тест в обычном терминале Windows под своей учётной записью или используйте OPENCODE_API_KEY."
            ) from None
        raise RuntimeError("Проверьте активную учётную запись в OpenCode.") from None
    except (ValueError, OSError, subprocess.TimeoutExpired):
        raise RuntimeError(
            "Нет доступа к OpenCode. Укажите --opencode или задайте OPENCODE_API_KEY."
        ) from None
    try:
        go = Go(token)
        go.check(CLOCK() + 10)
    except Stop as exc:
        raise RuntimeError(f"Проверка Go остановлена. Причина — {exc.reason}.") from None
    except (OSError, ValueError, KeyError):
        raise RuntimeError(
            "Не удалось проверить каталог или квоту Go. Проверьте доступ к opencode.ai и авторизацию."
        ) from None
    print("Каталог и квота Go проверены.", flush=True)
    return go


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=["predict", "route"])
    parser.add_argument("--opencode")
    args = parser.parse_args()
    path = args.path
    go = connect(args.opencode) if path == "route" else None
    with Server(0, go) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_port
        try:
            for i in [0, 4] if go else range(8):
                warm = request(port, path, i)
                check_response(warm)
                if warm["http"] != 200:
                    raise RuntimeError(f"Прогрев не прошёл. HTTP {warm['http']}, {warm['status']}")
                if go:
                    print("Прогрев", warm["model"], warm["status"], warm["ms"], "мс", flush=True)
            rows = []
            for clients in [1, 2, 4] if path == "route" else [1, 4, 8, 16]:
                rows.extend(run(port, path, clients, 8 if path == "route" else 600))
            tmp = OUT / f"{path}.csv.tmp"
            with tmp.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(OUT / f"{path}.csv")
        finally:
            server.shutdown()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
