"""Сводка и график на основе отдельных HTTP-запросов."""

import csv
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from scripts.hw4_load import OUT, quantile


def summary(path):
    with (OUT / f"{path}.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for n in sorted({int(row["clients"]) for row in rows}):
        batch = [r for r in rows if int(r["clients"]) == n]
        assert sorted(int(r["i"]) for r in batch) == list(range(len(batch)))
        assert len({r["seconds"] for r in batch}) == 1
        ms = [float(r["ms"]) for r in batch]
        q = [quantile(ms, p) for p in (0.50, 0.95, 0.99)]
        inner = [float(r["route_ms"]) for r in batch if r["route_ms"]]
        rate = len(batch) / float(batch[0]["seconds"])
        print(
            path,
            n,
            len(batch),
            round(rate, 3),
            [round(v, 3) for v in q],
            round(quantile(inner, 0.95), 3) if inner else None,
            Counter(r["status"] for r in batch),
            Counter(r["model"] for r in batch),
        )
        yield n, rate, q[1]


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.14, top=0.88, hspace=0.74, wspace=0.27)
    for i, (path, title) in enumerate([("predict", "Выбор маршрута"), ("route", "Ответ Qwen3 4B")]):
        clients, rate, p95 = zip(*summary(path), strict=True)
        for j, (values, unit, color) in enumerate(
            [
                (rate, "запросов в секунду", "#00695f"),
                ([x / (1000 if i else 1) for x in p95], "p95, с" if i else "p95, мс", "#a34117"),
            ]
        ):
            ax = axes[i, j]
            ax.set_title(f"{title} · {unit}", loc="left", pad=12, weight="bold", fontsize=12)
            ax.plot(clients, values, "o-", lw=2.2, color=color, markersize=7)
            ax.set_xticks(clients)
            ax.set_ylim(0, max(values) * 1.3)
            ax.margins(x=0.08)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ",")))
            ax.tick_params(length=0, pad=6, colors="#42536a")
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#dbe2ea")
            ax.set_axisbelow(True)
            for x, v in zip(clients, values, strict=True):
                label = f"{v:.2f}" if i else f"{v:.1f}"
                ax.annotate(
                    label.replace(".", ","),
                    (x, v),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    weight="bold",
                    fontsize=10,
                )
    fig.supxlabel("Число одновременных клиентов", y=0.035, fontsize=12)
    fig.savefig(OUT / "load.png", dpi=165, bbox_inches="tight", pad_inches=0.19)


if __name__ == "__main__":
    main()
