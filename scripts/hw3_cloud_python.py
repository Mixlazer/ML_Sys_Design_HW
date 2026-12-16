"""Парное сравнение генерации Python через OpenCode Go."""

import argparse
import hashlib
import json
import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from scripts.hw3_data import ROOT, SEED, WASM, rank
from scripts.hw3_go import PYTHON_POOL, catalog, chat_answer, go_token, quota
from scripts.hw3_grade import PythonGrader, grade
from scripts.hw3_policy import MIN_DISCORDANT, MIN_GROUPS, clustered, profile_upper
from scripts.hw3_run import SESSION, read_json, write_json

REPORT = ROOT / "reports/hw3/revision"
SIZES = {"profile": 100, "validation": 24, "test": 24}
OUTPUT_LIMITS = (384, 4096)


def study_paths(pool: str, max_output: int):
    if max_output == 384:
        return SESSION / pool, REPORT
    label = f"limit-{max_output}"
    return SESSION / label / pool, REPORT / label


def sample():
    tasks = read_json(SESSION / "python.json")
    result = []
    for split, size in SIZES.items():
        rows = [row for row in tasks if row["source"] == "MBPP" and row["split"] == split]
        keys = set(sorted({row["group_id"] for row in rows}, key=rank)[:size])
        picked = [row for row in rows if row["group_id"] in keys]
        if len(picked) != 2 * size:
            raise ValueError(f"Недостаточно пар с двумя языками в части {split}")
        result.extend(picked)
    return result


def collect(rows, part: str, opencode: str | None, cache, max_output: int):
    token = go_token(opencode)
    print("Квота до прогона", quota(token), flush=True)
    live = catalog()
    manifest = {
        "models": {model: live[model] for model in PYTHON_POOL},
        "max_output": max_output,
        "parts": SIZES,
    }
    location = cache / "manifest.json"
    if location.exists() and read_json(location) != manifest:
        raise ValueError("Конфигурация Go изменилась. Для нового прогона нужен отдельный кеш")
    write_json(location, manifest)
    judge = PythonGrader(WASM)
    entries = [(model, row) for row in rows if row["split"] == part for model in PYTHON_POOL]
    random.Random(SEED).shuffle(entries)
    with sqlite3.connect(cache / "attempts.db") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS attempts (model TEXT, task TEXT, signature TEXT, result TEXT, "
            "PRIMARY KEY (model, task))"
        )
        cached = {
            (model, task): signature
            for model, task, signature in db.execute("SELECT model, task, signature FROM attempts")
        }
        pending = []
        for model, row in entries:
            signature = hashlib.sha256(
                json.dumps(row, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            key = model, row["task_id"]
            if key in cached:
                if cached[key] != signature:
                    raise ValueError(f"Задание изменилось: {key[1]}")
            else:
                pending.append((model, row, signature))
        print(f"{part}: осталось {len(pending)} из {len(entries)}", flush=True)

        def evaluate(entry):
            model, row, _ = entry
            return chat_answer(
                token, model, row["input"], max_output, "Return only the requested Python code."
            )

        with ThreadPoolExecutor(max_workers=4) as workers:
            for start in range(0, len(pending), 20):
                batch = pending[start : start + 20]
                quota(token)
                for (model, row, signature), call in zip(
                    batch, workers.map(evaluate, batch), strict=True
                ):
                    answer = call.pop("answer", "")
                    call["grade"] = (
                        grade(row, answer, judge) if call["status"] == "ok" else call["status"]
                    )
                    with db:
                        db.execute(
                            "INSERT INTO attempts VALUES (?, ?, ?, ?)",
                            (
                                model,
                                row["task_id"],
                                signature,
                                json.dumps(call, ensure_ascii=False),
                            ),
                        )
                print(f"{part}: {min(start + 20, len(pending))}/{len(pending)}", flush=True)


def matrix(rows, parts: set[str], cache):
    targets = {row["task_id"]: row for row in rows if row["split"] in parts}
    with sqlite3.connect((cache / "attempts.db").resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("CREATE TEMP TABLE selected (task TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO selected VALUES (?)", ((task,) for task in targets))
        records = []
        for model, task, raw in db.execute(
            "SELECT model, task, result FROM attempts JOIN selected USING (task)"
        ):
            source = targets[task]
            records.append(
                {
                    "endpoint": model,
                    "task_id": task,
                    "group_id": source["group_id"],
                    "language": source["language"],
                    "split": source["split"],
                    **json.loads(raw),
                }
            )
    if len(records) != len(targets) * len(PYTHON_POOL):
        raise ValueError(f"Матрица неполна: {len(records)} из {len(targets) * len(PYTHON_POOL)}")
    return (
        pd.DataFrame(records).sort_values(["split", "task_id", "endpoint"]).reset_index(drop=True)
    )


def goodness(frame):
    return float(frame.groupby("language").grade.apply(lambda x: x.eq("correct").mean()).mean())


def per_model(frame):
    return {
        model: {
            "quality": goodness(part),
            "correct": int(part.grade.eq("correct").sum()),
            "n": len(part),
            "cost": float(observed.mean()) if not observed.empty else None,
            "billed": len(observed),
            "p95_s": float(part.seconds.quantile(0.95)),
            "technical": int(part.status.ne("ok").sum()),
            "by_language": part.groupby("language")
            .grade.apply(lambda x: float(x.eq("correct").mean()))
            .to_dict(),
        }
        for model, part in frame.groupby("endpoint")
        for observed in [part.list_cost.dropna()]
    }


def select(frame, routes):
    return frame.loc[frame.endpoint.eq(frame.language.map(routes))].sort_values("task_id")


def learn(attempts, pool=PYTHON_POOL):
    profile = attempts.loc[attempts.split.eq("profile")]
    validation = attempts.loc[attempts.split.eq("validation")]
    summaries = per_model(validation)
    b0 = min(
        summaries,
        key=lambda model: (
            -summaries[model]["quality"],
            summaries[model]["cost"] if summaries[model]["cost"] is not None else float("inf"),
            model,
        ),
    )
    costs, order, profiles = {}, {}, {}
    for language, data in profile.groupby("language"):
        estimates = per_model(data)
        costs[language] = {
            model: r["cost"]
            for model, r in estimates.items()
            if r["cost"] is not None and r["billed"] >= 0.95 * r["n"] and r["p95_s"] < 30
        }
        order[language] = sorted(
            costs[language],
            key=lambda model: (costs[language][model], estimates[model]["p95_s"], model),
        )
        if b0 not in order[language]:
            raise ValueError(f"Нет полной измеренной стоимости B0 для языка {language}")
        pivot = data.assign(y=data.grade.eq("correct").astype(int)).pivot(
            index="group_id", columns="endpoint", values="y"
        )
        profiles[language] = {}
        for model in pool:
            loss = pivot[b0] - pivot[model]
            n, discordant = len(loss), int(loss.ne(0).sum())
            upper = (
                profile_upper(loss.to_frame("delta").reset_index(), loss.reset_index(drop=True))
                if model != b0 and n >= MIN_GROUPS and discordant >= MIN_DISCORDANT
                else None
            )
            profiles[language][model] = {"groups": n, "discordant": discordant, "upper": upper}

    fixed = dict.fromkeys(order, b0)
    cheapest = {language: names[0] for language, names in order.items()}
    y0 = select(validation, fixed).set_index("task_id").grade.eq("correct").astype(int)
    variants = []
    for margin in (0.0, 0.02, 0.05):
        chosen = {
            language: next(
                model
                for model in options
                if model == b0
                or (
                    profiles[language][model]["upper"] is not None
                    and profiles[language][model]["upper"] <= margin
                )
            )
            for language, options in order.items()
        }
        trial = select(validation, chosen).set_index("task_id")
        loss = (y0 - trial.grade.eq("correct").astype(int)).groupby(trial.language).mean()
        variants.append(
            {
                "margin": margin,
                "routes": chosen,
                "mean_loss": float(loss.mean()),
                "worst_loss": float(loss.max()),
                "expected_cost": sum(costs[lang][model] for lang, model in chosen.items())
                / len(chosen),
            }
        )
    eligible = [
        row
        for row in variants
        if row["mean_loss"] <= 0.02 and row["worst_loss"] <= 0.05 and row["routes"] != fixed
    ]
    chosen = min(eligible, key=lambda row: (row["expected_cost"], row["margin"]), default=None)
    return {
        "B0": fixed,
        "B1": cheapest,
        "MVP": chosen["routes"] if chosen else fixed,
        "selected_margin": chosen["margin"] if chosen else None,
        "profiles": profiles,
        "variants": variants,
    }


def scores(attempts, frozen, domain):
    test = attempts.loc[attempts.split.eq("test")].copy()
    baseline = select(test, frozen["B0"]).set_index("task_id").grade.eq("correct").astype(int)
    scores = {}
    for strategy in ("B0", "B1", "MVP"):
        selected = select(test, frozen[strategy]).set_index("task_id")
        selected["domain"] = domain
        selected["loss"] = baseline - selected.grade.eq("correct").astype(int)
        billed = selected.list_cost.dropna()
        scores[strategy] = {
            "quality": goodness(selected),
            "correct": int(selected.grade.eq("correct").sum()),
            "requests": len(selected),
            "mean_cost": float(billed.mean()) if not billed.empty else None,
            "unknown_cost": len(selected) - len(billed),
            "p95_s": float(selected.seconds.quantile(0.95)),
            "loss_upper95": clustered(selected, "loss"),
        }
    return scores


def results(attempts, frozen, cache):
    test = attempts.loc[attempts.split.eq("test")]
    return {
        "manifest": read_json(cache / "manifest.json"),
        "policy": frozen,
        "attempts": len(attempts),
        "validation": per_model(attempts.loc[attempts.split.eq("validation")]),
        "test_candidates": per_model(test),
        "strategies": scores(attempts, frozen, "python"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("profile", "validation", "fit", "test", "report"))
    parser.add_argument("--opencode")
    parser.add_argument("--max-output", choices=OUTPUT_LIMITS, default=4096, type=int)
    args = parser.parse_args()
    rows = sample()
    cache, report = study_paths("cloud_python", args.max_output)
    policy = cache / "policy.json"
    if args.step == "fit":
        write_json(policy, learn(matrix(rows, {"profile", "validation"}, cache)))
        print("Политика Python зафиксирована.", flush=True)
    elif args.step == "report":
        attempts = matrix(rows, set(SIZES), cache)
        frozen = read_json(policy)
        if learn(attempts.loc[attempts.split.ne("test")]) != frozen:
            raise ValueError("Матрица разработки изменилась после фиксации политики")
        write_json(report / "cloud_python.json", results(attempts, frozen, cache))
        attempts.drop(columns="tokens").to_csv(
            report / "cloud_python_attempts.csv", index=False, lineterminator="\n"
        )
    else:
        if args.step == "test" and not policy.exists():
            parser.error("Выполните fit до отложенной оценки")
        collect(rows, args.step, args.opencode, cache, args.max_output)


if __name__ == "__main__":
    main()
