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


def plot(path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.22, top=0.81, wspace=0.24)
    clients, rate, p95 = zip(*summary(path), strict=True)
    if path == "route":
        p95 = tuple(v / 1000 for v in p95)
    for ax, values, title, color in zip(
        axes,
        [rate, p95],
        [
            "Пропускная способность, запр./с",
            "Задержка HTTP, p95 в мс" if path == "predict" else "Задержка HTTP, p95 в с",
        ],
        ["#00695f", "#a34117"],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=16, weight="bold", fontsize=13)
        ax.plot(clients, values, "o-", lw=2.2, color=color, markersize=7)
        ax.set_xticks(clients)
        ax.set_ylim(0, max(values) * 1.3)
        ax.margins(x=0.10)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ",")))
        ax.tick_params(length=0, pad=6, colors="#42536a")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe2ea")
        ax.set_axisbelow(True)
        for x, v in zip(clients, values, strict=True):
            ax.annotate(
                (f"{v:.1f}" if path == "predict" else f"{v:.2f}").replace(".", ","),
                (x, v),
                xytext=(-10 if path == "predict" and x in (1, 4) and values is rate else 0, 12),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
                fontsize=11,
            )
    fig.supxlabel(f"Число одновременных клиентов · POST /{path}", y=0.035, fontsize=12)
    fig.savefig(
        OUT / ("load.png" if path == "predict" else "route.png"),
        dpi=155,
        bbox_inches="tight",
        pad_inches=0.19,
    )
    plt.close(fig)


def plot_tasks(rows):
    """Показываем каждое наблюдение, чтобы не скрыть разброс за квантилями."""
    labels = [
        "Сумма двух чисел",
        "Сортировка списка",
        "Общий префикс",
        "Число разных слов",
        "Двустишие о снеге",
        "Строка басни о лисе",
        "Хокку о Неве",
        "Притча о часах",
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    fig.subplots_adjust(left=0.235, right=0.96, top=0.81, bottom=0.15)
    ax.axhspan(3.5, 7.5, color="#f4f6f9")
    for n, offset, color, marker, legend in [
        (1, -0.21, "#00695f", "o", "1 клиент"),
        (2, 0, "#4556a0", "s", "2 клиента"),
        (4, 0.21, "#b44618", "D", "4 клиента"),
    ]:
        batch = sorted((r for r in rows if int(r["clients"]) == n), key=lambda r: int(r["i"]))
        if [int(r["i"]) for r in batch] != list(range(8)):
            raise ValueError("Для каждого задания ожидается одно измерение на серию")
        ax.scatter(
            [float(r["ms"]) / 1000 for r in batch],
            [i + offset for i in range(8)],
            color=color,
            marker=marker,
            s=42,
            label=legend,
            zorder=3,
        )
    ax.set_yticks(range(8), labels)
    ax.set_ylim(7.5, -0.5)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(MaxNLocator(9))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce2e9")
    ax.tick_params(length=0, pad=8, colors="#23364a", labelsize=11)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Время до получения полного HTTP-ответа, с", labelpad=10, fontsize=11)
    fig.text(
        0.04, 0.925, "Задержка по заданиям при разном числе клиентов", weight="bold", fontsize=15
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=3, frameon=False, borderaxespad=0)
    fig.savefig(OUT / "route_tasks.png", dpi=155, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def route_report():
    with (OUT / "route.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    lines = [
        "# Нагрузочный тест OpenCode Go",
        "",
        "По восемь запросов на серию. Два прогревочных запроса исключены. Задержка учитывает все исходы, включая ошибки. При таком объёме p95 равен максимуму.",
        "",
        "| Клиенты | Запросы | Запр./с | p50, с | p95, с | Полные ответы | Обрывы | Ошибки HTTP и сети | Вызовы Jev с ответом |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n in (1, 2, 4):
        batch = [r for r in rows if int(r["clients"]) == n]
        if len(batch) != 8 or any(
            r["http"] == "200" and r["billing_source"] != "go" for r in batch
        ):
            raise ValueError("Неполная серия или неподтверждённый источник оплаты")
        ms = [float(r["ms"]) / 1000 for r in batch]
        values = [
            n,
            len(batch),
            f"{len(batch) / float(batch[0]['seconds']):.3f}",
            f"{quantile(ms, 0.5):.2f}",
            f"{quantile(ms, 0.95):.2f}",
            sum(r["status"] == "ok" for r in batch),
            sum(r["status"] == "truncated" for r in batch),
            sum(r["http"] != "200" for r in batch),
            sum(int(r["jev"]) for r in batch),
        ]
        lines.append("| " + " | ".join(str(x).replace(".", ",") for x in values) + " |")
    plot_tasks(rows)
    lines += [
        "",
        "![Пропускная способность и задержка](route.png)",
        "",
        "![Все 24 наблюдения по заданиям](route_tasks.png)",
        "",
        "[Все измерения](route.csv)",
    ]
    (OUT / "route.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    plot("predict")
    if (OUT / "route.csv").exists():
        route_report()
        plot("route")


if __name__ == "__main__":
    main()
