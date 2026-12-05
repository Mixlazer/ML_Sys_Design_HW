"""Фиксация политики, расчёт метрик и построение графиков ДЗ №3."""

import argparse
import gzip
import hashlib
import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from scripts.fetch_data import ROOT
from scripts.hw3_policy import STRATEGIES, clustered, features, fit, quality, replay
from scripts.hw3_run import DEADLINE, MODELS, SESSION, read_json, write_json

REPORT = ROOT / "reports/hw3"
DOMAINS = {"general": "Общие задачи", "math": "Математика", "python": "Python"}
LANGS = {"en": "англ.", "ru": "рус."}
COLORS = {"B0": "#405369", "B1": "#a4490b", "MVP": "#007569"}
LABELS = ["task_id", "group_id", "source", "domain", "language", "split", "tokens"]


def load(parts: set[str]):
    metadata = []
    for domain in DOMAINS:
        for row in read_json(SESSION / f"{domain}.json"):
            if row["split"] in parts:
                item = {key: row[key] for key in LABELS}
                item["pred_domain"], item["pred_lang"], item["complex"] = features(
                    row["prompt"], row["tokens"]
                )
                metadata.append(item)
    tasks = pd.DataFrame(metadata).set_index("task_id", drop=False)
    if not tasks.index.is_unique:
        raise ValueError("Повторяющийся task_id")
    path = SESSION / "attempts.db"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        records = []
        # При обучении SQL исключает закрытые части до чтения измерений.
        db.execute("CREATE TEMP TABLE selected (task_id TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO selected VALUES (?)", ((task_id,) for task_id in tasks.index))
        for endpoint, task_id, raw in db.execute(
            "SELECT endpoint, attempts.task_id, measurement FROM attempts JOIN selected USING (task_id)"
        ):
            row = json.loads(raw)
            row.pop("answer")
            records.append(dict(row, endpoint=endpoint, task_id=task_id))
    attempts = pd.DataFrame(records)
    expected = len(tasks) * len(MODELS)
    if len(attempts) != expected or set(attempts.endpoint) != set(MODELS):
        raise ValueError(f"Неполная матрица: {len(attempts)} из {expected} вызовов")
    attempts = attempts.merge(tasks.reset_index(drop=True), on="task_id", validate="many_to_one")
    return attempts.sort_values(["split", "task_id", "endpoint"]).reset_index(drop=True)


def matrix(attempts: pd.DataFrame):
    data = attempts.copy()
    data["acceptable"] = data.grade.eq("correct").astype(int)
    data["guarded_latency"] = data.seconds.where(data.status.eq("ok"), DEADLINE).clip(
        upper=DEADLINE
    )
    data["executor_seconds"] = (data.seconds.clip(upper=DEADLINE) - data.load_seconds).clip(lower=0)
    fixed = [*LABELS, "pred_domain", "pred_lang", "complex"]
    rows = data[fixed].drop_duplicates().set_index("task_id", drop=False)
    for column, prefix in (
        ("acceptable", ""),
        ("executor_seconds", "gpu_"),
        ("guarded_latency", "lat_"),
        ("grade", "grade_"),
    ):
        wide = data.pivot(index="task_id", columns="endpoint", values=column).add_prefix(prefix)
        rows = rows.join(wide, validate="one_to_one")
    if rows.isna().any().any():
        raise ValueError("В матрице есть пропущенные измерения")
    return rows.sort_index()


def data_hash(table: pd.DataFrame):
    return hashlib.sha256(table.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def measure_routes(frame: pd.DataFrame, policy: dict):
    fixed = replay(frame, policy, "B0")
    metrics = {}
    for strategy in STRATEGIES:
        route = replay(frame, policy, strategy, policy["selected"] if strategy == "MVP" else None)
        diff = route.assign(loss=fixed.quality - route.quality)
        slices = {}
        for (domain, lang), cell in diff.groupby(["domain", "language"], sort=True):
            samples = clustered(cell, "loss", return_samples=True)
            interval = (
                np.quantile(samples, (0.025, 0.975)).tolist() if samples is not None else None
            )
            slices[f"{domain}/{lang}"] = {
                "n": len(cell),
                "groups": cell.group_id.nunique(),
                "quality": float(cell.quality.mean()),
                "loss": float(cell.loss.mean()),
                "interval": interval,
                "discordant": int(cell.loss.ne(0).sum()),
            }
        error = ~route.outcome.isin(["correct", "wrong", "format"])
        metrics[strategy] = {
            "quality": quality(route, "quality"),
            "loss": quality(diff, "loss"),
            "upper95": clustered(diff, "loss"),
            "executor_seconds": float(route.cost.mean()),
            "quantiles": dict(
                zip(("p50", "p95", "p99"), route.latency.quantile([0.5, 0.95, 0.99]), strict=True)
            ),
            "errors": int(error.sum()),
            "choices": route.endpoint.fillna("none").value_counts().to_dict(),
            "reasons": route.reason.value_counts().to_dict(),
            "outcomes": route.outcome.value_counts().to_dict(),
            "wins": int(diff.loss.lt(0).sum()),
            "losses": int(diff.loss.gt(0).sum()),
            "ties": int(diff.loss.eq(0).sum()),
            "slices": slices,
        }
    base_cost = metrics["B0"]["executor_seconds"]
    for row in metrics.values():
        row["savings"] = 1 - row["executor_seconds"] / base_cost if base_cost else None
    return metrics


def recognition(frame):
    confusion = pd.crosstab(frame.domain, frame.pred_domain).reindex(
        index=list(DOMAINS), columns=[*DOMAINS, "unknown"], fill_value=0
    )
    f1 = [
        2 * confusion.loc[domain, domain] / (confusion.loc[domain].sum() + confusion[domain].sum())
        for domain in DOMAINS
    ]
    return {
        "macro_f1": float(np.mean(f1)),
        "domain_accuracy": float(frame.domain.eq(frame.pred_domain).mean()),
        "unknown_domain": float(frame.pred_domain.eq("unknown").mean()),
        "language_accuracy": float(frame.language.eq(frame.pred_lang).mean()),
        "unknown_language": float(frame.pred_lang.eq("unknown").mean()),
        "complex_tasks": int(frame.complex.sum()),
        "confusion": confusion.to_dict(orient="index"),
    }


def summarize(attempts, policy):
    all_rows = matrix(attempts)
    splits = {}
    for part, frame in all_rows.groupby("split"):
        measurements = attempts.loc[attempts.split.eq(part)]
        cells = frame.groupby(["domain", "language"]).size()
        splits[part] = {
            "tasks": len(frame),
            "groups": frame.group_id.nunique(),
            "cells": {f"{dom}/{lang}": count for (dom, lang), count in cells.items()},
            "max_prompt_tokens": int(frame.tokens.max()),
            "recognition": recognition(frame),
            "models": {
                model: {
                    "quality": quality(frame, model),
                    "outcomes": frame[f"grade_{model}"].value_counts().to_dict(),
                    "output_limit_hits": int(
                        (measurements.endpoint.eq(model) & measurements.stop.eq("length")).sum()
                    ),
                    "executor_seconds": float(frame[f"gpu_{model}"].mean()),
                }
                for model in MODELS
            },
            "strategies": measure_routes(frame, policy) if part != "profile" else {},
        }
    return {"splits": splits, "attempts": len(attempts), "matrix_sha256": data_hash(attempts)}


def plots(summary):
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#253548",
            "text.color": "#17283c",
        }
    )
    test = summary["splits"]["test"]["strategies"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    fig.suptitle("Качество ответа и время работы исполнителя", fontweight="bold")
    for ax, title, values, xmax, units in (
        (axes[0], "Доля верных ответов", [100 * test[s]["quality"] for s in STRATEGIES], 106, "%"),
        (
            axes[1],
            "Среднее время на запрос",
            [test[s]["executor_seconds"] for s in STRATEGIES],
            None,
            "с",
        ),
    ):
        bars = ax.barh(list(STRATEGIES), values, color=[COLORS[s] for s in STRATEGIES], height=0.56)
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.set_xlim(0, xmax or max(values) * 1.28)
        precision = 1 if units == "%" else 2
        ax.bar_label(
            bars,
            labels=[f"{v:.{precision}f}".replace(".", ",") + f" {units}" for v in values],
            padding=4,
        )
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    fig.savefig(REPORT / "quality_resources.png", dpi=165, facecolor="white")
    plt.close(fig)

    labels = list(test["B0"]["slices"])
    fig, ax = plt.subplots(figsize=(8.8, 4.85), layout="constrained")
    fig.suptitle("Потери относительно B0 на отложенной выборке", fontweight="bold")
    for index, key in enumerate(labels):
        for strategy, offset, marker in (("B1", -0.13, "s"), ("MVP", 0.13, "o")):
            item = test[strategy]["slices"][key]
            y = index + offset
            if item["interval"] and item["discordant"]:
                ax.hlines(
                    y, *[100 * x for x in item["interval"]], color=COLORS[strategy], alpha=0.7
                )
            ax.scatter(
                item["loss"] * 100,
                y,
                marker=marker,
                s=35,
                color=COLORS[strategy],
                label=strategy if index == 0 else None,
                zorder=3,
            )
    ax.axvline(0, color="#6b7280", linewidth=1)
    ax.axvline(5, color="#6b7280", linewidth=1, linestyle="--", label="Допуск пилота")
    ax.set_yticks(
        range(len(labels)),
        [f"{DOMAINS[d]} · {LANGS[lang]}" for d, lang in (key.split("/") for key in labels)],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Разница долей B0 и стратегии, п. п.")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=3, frameon=False)
    fig.savefig(REPORT / "paired_loss.png", dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "evaluate", "replay"))
    args = parser.parse_args()
    development = {"profile", "validation"}
    if args.step == "fit":
        attempts = load(development)
        data = matrix(attempts)
        policy = fit(data.loc[data.split.eq("profile")], data.loc[data.split.eq("validation")])
        policy["development_sha256"] = data_hash(attempts)
        policy["models"] = [read_json(SESSION / f"{model}.json") for model in MODELS]
        write_json(SESSION / "policy.json", policy)
        print(f"B0 = {policy['B0']}. Настройка MVP = {policy['selected']}")
        return
    if args.step == "evaluate":
        attempts = load(development | {"test", "external"})
        policy = read_json(SESSION / "policy.json")
        raw = attempts.to_csv(index=False, lineterminator="\n").encode()
    else:
        raw = gzip.decompress((REPORT / "attempts.csv.gz").read_bytes())
        from io import BytesIO

        attempts = pd.read_csv(BytesIO(raw), float_precision="round_trip", keep_default_na=False)
        policy = read_json(REPORT / "policy.json")
    if data_hash(attempts.loc[attempts.split.isin(development)]) != policy["development_sha256"]:
        raise ValueError("Матрица разработки изменилась после фиксации политики")
    summary = summarize(attempts, policy)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "attempts.csv.gz").write_bytes(gzip.compress(raw, mtime=0))
    write_json(REPORT / "policy.json", policy)
    write_json(REPORT / "summary.json", summary)
    plots(summary)
    for part in ("validation", "test", "external"):
        print(json.dumps({part: summary["splits"][part]["strategies"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
