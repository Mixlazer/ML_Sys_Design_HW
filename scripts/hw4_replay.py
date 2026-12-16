"""Сопоставление каскада и результатов реальных вызовов Go из ДЗ №3."""

import csv
from collections import Counter

from scripts.hw4_service import CLOUD, REPORTS, REV, candidates


def read(name):
    with (REV / name).open(encoding="utf-8") as file:
        return [r for r in csv.DictReader(file) if r["split"] == "test"]


def replay():
    decisions = {r["task_id"]: r for r in read("cascade_attempts.csv") if r["long"] == "False"}
    for name in ("cloud_python", "literary"):
        matrix = read(name + "_attempts.csv")
        index = {(r["task_id"], r["endpoint"]): r for r in matrix}
        for task in sorted({r["task_id"] for r in matrix}):
            d = decisions[task]
            domain = d["cascade"]
            if domain not in CLOUD or domain != d["domain"]:
                raise ValueError(f"Нет парного наблюдения для {task} после классификации")
            args = {"max_tokens": 384, "strategy": "MVP"}
            model = candidates(domain, d["language"], args)[0][0]
            r = index[task, model]
            yield {
                "task": task,
                "local": d["local"],
                "classifier": d["classifier"],
                "domain": domain,
                "model": model,
                "status": r["status"],
                "grade": r["grade"],
                "stop": r["stop"],
                "jev_s": d["jev_seconds"],
                "generator_s": r["seconds"],
                "list_cost": r["list_cost"],
                "allowance": r["allowance"],
            }


def main():
    rows = list(replay())
    with (REPORTS / "hw4/replay.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for domain in CLOUD:
        group = [r for r in rows if r["domain"] == domain]
        print(
            domain,
            len(group),
            Counter(r["classifier"] for r in group),
            Counter(r["grade"] for r in group),
            Counter(r["stop"] for r in group),
            sum(float(r["list_cost"]) for r in group if r["list_cost"]),
            sum(float(r["allowance"]) for r in group if r["allowance"]),
        )


if __name__ == "__main__":
    main()
