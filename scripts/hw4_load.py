"""Нагрузочный тест через TCP с постоянным числом активных клиентов."""

import argparse
import csv
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection

from scripts.hw3_go import go_token
from scripts.hw4_service import REPORTS, Go, Server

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
    if code in (429, 503) or data["status"] in ("unverified_billing", "go_http_error"):
        raise RuntimeError(data["status"])
    return {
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


def quantile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def run(port, path, clients, count):
    barrier = threading.Barrier(clients)

    def worker(offset):
        barrier.wait()
        return [request(port, path, i) for i in range(offset, count, clients)]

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=["predict", "route"])
    parser.add_argument("--opencode")
    args = parser.parse_args()
    path = args.path
    go = Go(go_token(args.opencode)) if path == "route" else None
    with Server(0, go) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_port
        try:
            for i in range(2 if go else 8):
                warm = request(port, path, i)
                if warm["http"] != 200:
                    raise RuntimeError(warm)
            rows = []
            for clients in [1, 2, 4] if path == "route" else [1, 4, 8, 16]:
                rows.extend(run(port, path, clients, 8 if path == "route" else 600))
            with (OUT / f"{path}.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
