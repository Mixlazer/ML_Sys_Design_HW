"""Нагрузочный тест через TCP с постоянным числом активных клиентов."""

import argparse
import csv
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection

from scripts.hw4_service import REPORTS, Server

OUT = REPORTS / "hw4"
TASKS = [
    "Сколько будет 17 + 25? Только число.",
    "What is 9 times 6? Just the number.",
    "Напиши на Python выражение для квадрата x. Только код.",
    "Write one Python expression that reverses string s. Code only.",
    "Назови столицу Франции одним словом.",
    "Name the capital of Italy in one word.",
    "Напиши короткое двустишие о снеге.",
    "Напиши одну строку басни о лисе.",
]
LONG = "В архиве сохранились записи о поездках по северным городам. " * 30


def request(port, path, index):
    text = TASKS[index % len(TASKS)]
    if path == "predict" and index % 4 == index // 4 % 4:
        text = LONG + text
    payload = json.dumps({"text": text, "max_tokens": 24}, ensure_ascii=False).encode()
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
    return {
        "i": index,
        "nbytes": len(text.encode()),
        "http": code,
        "status": data["status"],
        "model": data.get("model", ""),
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
    path = parser.parse_args().path
    with Server(0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_port
        try:
            for i in range(8):
                warm = request(port, path, i)
                if warm["http"] != 200:
                    raise RuntimeError(warm)
            rows = []
            for clients in [1, 2, 4] if path == "route" else [1, 4, 8, 16]:
                rows.extend(run(port, path, clients, 32 if path == "route" else 1200))
            with (OUT / f"{path}.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
