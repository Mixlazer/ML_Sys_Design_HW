"""Графики каскада и облачных пулов по сохранённым измерениям."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter

from scripts.hw3_cloud_python import REPORT
from scripts.hw3_run import read_json

NAMES = {
    "mimo-v2.6-flash": "MiMo Flash",
    "deepseek-v4.1-flash": "DeepSeek 1017",
    "minimax-m4": "MiniMax M4",
    "glm-5.3": "GLM‑5.3",
    "glm-5.3-flash": "GLM‑5.3‑Flash",
    "qwen4-max": "Qwen4 Max",
    "gemini-4-argon": "Gemini 4 Argon",
}
COLORS = ("#4b5563", "#9d4c16", "#006e65", "#245c9e")


def classifier_figure(data, frida):
    splits = ("all", "short", "long")
    results = data["slices"]["test"]
    local = frida["slices"]["test"]
    methods = [
        ("Правила", [results[s]["models"]["rules"]["macro_f1"] for s in splits]),
        ("TF‑IDF + LogReg", [results[s]["models"]["local"]["macro_f1"] for s in splits]),
        ("Каскад с Jev", [results[s]["models"]["cascade"]["macro_f1"] for s in splits]),
        ("Каскад с FRIDA", [local[s]["models"]["cascade"]["macro_f1"] for s in splits]),
    ]
    positions = np.arange(len(splits))
    width = 0.72 / len(methods)
    fig, ax = plt.subplots(figsize=(9.0, 4.2), layout="constrained")
    fig.suptitle("Распознавание типа запроса на отложенной выборке", fontweight="bold")
    for number, (label, values) in enumerate(methods):
        offset = (number - (len(methods) - 1) / 2) * width
        bars = ax.bar(
            positions + offset, values, width=width * 0.9, color=COLORS[number], label=label
        )
        ax.bar_label(
            bars,
            labels=[f"{value:.2f}".replace(".", ",") for value in values],
            padding=3,
            fontsize=9,
        )
    ax.set_xticks(
        positions,
        [
            f"{title} · {results[s]['n']}"
            for title, s in zip(("Все", "Исходные", "С длинным контекстом"), splits, strict=True)
        ],
    )
    ax.set(ylabel="Macro‑F1", ylim=(0, 1.12))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False, ncol=len(methods))
    fig.savefig(REPORT / "domain_cascade.png", dpi=165, facecolor="white")
    plt.close(fig)


def frontier(rows):
    best = -1.0
    efficient = []
    for name, cost, quality in sorted(rows, key=lambda row: (row[1], -row[2], row[0])):
        if quality > best:
            efficient.append((name, cost, quality))
            best = quality
    return efficient


def pool_figure(python, literary):
    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 4.2), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle("Качество и тарифная стоимость на отложенных запросах", fontweight="bold")
    for ax, title, pool in zip(
        axes, ("Генерация Python", "Литературные тексты"), (python, literary), strict=True
    ):
        rows = [
            (key, value["cost"] * 1000, value["quality"])
            for key, value in pool["test_candidates"].items()
            if value["cost"] is not None
        ]
        edge = frontier(rows)
        edge_ids = {row[0] for row in edge}
        if len(edge) > 1:
            ax.plot(
                [row[1] for row in edge],
                [row[2] for row in edge],
                color=COLORS[2],
                alpha=0.45,
                linewidth=1,
            )
        for key, cost, quality in rows:
            primary = key in edge_ids
            ax.scatter(cost, quality, color=COLORS[2] if primary else COLORS[0], s=34, zorder=3)
            ax.annotate(
                NAMES[key],
                (cost, quality),
                (0, -8 if key == "glm-5.3" else 7),
                textcoords="offset points",
                ha="center",
                va="top" if key == "glm-5.3" else "baseline",
                fontsize=9,
            )
        count = next(iter(pool["test_candidates"].values()))["n"]
        ax.set_title(f"{title} · {count} заданий на модель", loc="left", fontsize=11)
        ax.set(
            xlabel="Доллары на 1 000 запросов (лог. шкала)",
            xscale="log",
            xlim=(0.035, 10),
            ylim=(0, 1),
        )
        ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.3, 1, 3, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Доля приемлемых ответов")
    fig.savefig(REPORT / "pool_frontiers.png", dpi=165, facecolor="white")
    plt.close(fig)


def output_limit_figure(directory):
    sources = (
        ("Python", "cloud_python", "validation", "валидация"),
        ("Тексты", "literary", "profile", "профиль"),
    )
    observations = []
    for label, file, diagnostic, diagnostic_label in sources:
        name = f"{file}_attempts.csv"
        full = (directory / name).is_file()
        split = "test" if full else diagnostic
        current = name if full else f"{file}_partial.csv"
        old = pd.read_csv(REPORT / name).query("split == @split")
        new = pd.read_csv(directory / current).query("split == @split")
        ids = ["endpoint", "task_id", "group_id"]
        paired = old.merge(new, on=ids, suffixes=("_384", "_4096"), validate="one_to_one")
        if len(paired) != len(new) or (full and len(paired) != len(old)):
            raise ValueError(f"Сравниваемая выборка изменилась: {label}, {split}")
        paired_sizes = paired.groupby("group_id").size()
        complete = paired_sizes.eq(old.groupby("group_id").size().reindex(paired_sizes.index))
        paired = paired.loc[paired.group_id.isin(complete.index[complete])]
        if paired.empty:
            raise ValueError(f"Нет полностью сопоставленных семейств: {label}, {split}")
        for endpoint, part in paired.groupby("endpoint", sort=False):
            partition = "тест" if full else diagnostic_label
            observations.append(
                (
                    f"{label} · {NAMES[endpoint]} ({partition}, {len(part)})",
                    [part[f"grade_{limit}"].eq("correct").mean() for limit in (384, 4096)],
                    [part[f"stop_{limit}"].eq("length").mean() for limit in (384, 4096)],
                )
            )

    positions = np.arange(len(observations))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0), sharey=True, layout="constrained")
    fig.suptitle("Сравнение одинаковых заданий при двух лимитах", fontweight="bold")
    for metric, ax in enumerate(axes, 1):
        previous, current = np.array([observation[metric] for observation in observations]).T
        ax.hlines(positions, previous, current, color="#a2afbf", linewidth=1.5)
        ax.scatter(
            previous, positions, color=COLORS[1], s=40, marker="s", label="384 токена", zorder=3
        )
        ax.scatter(current, positions, color=COLORS[2], s=42, label="4 096 токенов", zorder=4)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks(np.arange(6) / 5)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_title("Приемлемые ответы")
    axes[1].set_title("Остановки по лимиту")
    axes[0].set_yticks(positions, [observation[0] for observation in observations], fontsize=9)
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    fig.savefig(directory / "output_limits.png", dpi=165, facecolor="white")
    plt.close(fig)


def main():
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
    classifier_figure(read_json(REPORT / "cascade.json"), read_json(REPORT / "frida.json"))
    pool_figure(read_json(REPORT / "cloud_python.json"), read_json(REPORT / "literary.json"))
    directory = REPORT / "limit-4096"
    if all(
        any((directory / f"{name}_{kind}.csv").is_file() for kind in ("attempts", "partial"))
        for name in ("cloud_python", "literary")
    ):
        output_limit_figure(directory)


if __name__ == "__main__":
    main()
