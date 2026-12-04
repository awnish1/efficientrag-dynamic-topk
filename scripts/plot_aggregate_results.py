"""Generate the primary aggregate comparison figure from the committed CSV."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "aggregate_results.csv"
OUTPUT = ROOT / "figures"
COLORS = {"fixed": "#315A7D", "dynamic": "#D17A22"}


def load_primary_rows() -> tuple[dict[str, str], dict[str, str]]:
    with INPUT.open(newline="", encoding="utf-8") as file:
        rows = {row["method"]: row for row in csv.DictReader(file)}
    return rows["fixed_k10"], rows["dynamic_full"]


def main() -> None:
    fixed, dynamic = load_primary_rows()
    OUTPUT.mkdir(exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, (volume_ax, score_ax) = plt.subplots(
        1, 2, figsize=(9.2, 4.4), gridspec_kw={"width_ratios": [0.82, 1.55]}
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.70, bottom=0.2, wspace=0.42)
    fig.suptitle(
        "Fixed K=10 and Dynamic Top-K",
        x=0.55,
        y=0.98,
        fontsize=12,
        fontweight="semibold",
    )
    fig.text(
        0.55,
        0.91,
        "HotpotQA subset · 100 questions · one retrieval run per method",
        ha="center",
        fontsize=8,
        color="#4F5964",
    )

    systems = [
        ("EfficientRAG (fixed K=10)", float(fixed["average_retrieval_entries"]), COLORS["fixed"]),
        ("Dynamic Top-K", float(dynamic["average_retrieval_entries"]), COLORS["dynamic"]),
    ]
    y_positions = [1, 0]
    bars = volume_ax.barh(
        y_positions,
        [item[1] for item in systems],
        color=[item[2] for item in systems],
        height=0.48,
    )
    volume_ax.set_yticks(y_positions, [item[0] for item in systems])
    volume_ax.set_xlim(0, 47)
    volume_ax.set_xlabel("Mean retrieval entries per question")
    volume_ax.set_title("Retrieval volume", loc="left", fontweight="semibold")
    volume_ax.grid(axis="x", color="#D8DDE2", linewidth=0.6)
    volume_ax.set_axisbelow(True)
    volume_ax.spines[["top", "right", "left"]].set_visible(False)
    volume_ax.tick_params(axis="y", length=0, pad=7)
    for bar, (_, value, _) in zip(bars, systems):
        volume_ax.text(
            value + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=8,
            fontweight="semibold",
        )
    metric_rows = [
        ("Raw gold recall", "raw_gold_recall"),
        ("Final-context gold recall", "final_context_recall"),
        ("Answer EM", "answer_em"),
        ("Token F1", "answer_token_f1"),
    ]
    y_centers = [3, 2, 1, 0]
    for (label, key), y in zip(metric_rows, y_centers):
        fixed_value = float(fixed[key]) if key in {"answer_em", "answer_token_f1"} else 100 * float(fixed[key])
        dynamic_value = float(dynamic[key]) if key in {"answer_em", "answer_token_f1"} else 100 * float(dynamic[key])
        score_ax.plot(
            [fixed_value, dynamic_value],
            [y, y],
            color="#B8C0C8",
            linewidth=1,
            zorder=1,
        )
        score_ax.scatter(
            [fixed_value],
            [y + 0.12],
            s=31,
            marker="o",
            color=COLORS["fixed"],
            zorder=2,
        )
        score_ax.scatter(
            [dynamic_value],
            [y - 0.12],
            s=31,
            marker="s",
            color=COLORS["dynamic"],
            zorder=2,
        )
        score_ax.text(
            fixed_value + 1.2,
            y + 0.12,
            f"{fixed_value:.1f}",
            va="center",
            fontsize=7.5,
            color=COLORS["fixed"],
        )
        score_ax.text(
            dynamic_value + 1.2,
            y - 0.12,
            f"{dynamic_value:.1f}",
            va="center",
            fontsize=7.5,
            color=COLORS["dynamic"],
        )

    score_ax.set_yticks(y_centers, [item[0] for item in metric_rows])
    score_ax.set_xlim(0, 110)
    score_ax.set_ylim(-0.55, 3.55)
    score_ax.set_xlabel("Score (%)")
    score_ax.set_title("Retrieval and answer quality", loc="left", fontweight="semibold")
    score_ax.grid(axis="x", color="#D8DDE2", linewidth=0.6)
    score_ax.set_axisbelow(True)
    score_ax.spines[["top", "right", "left"]].set_visible(False)
    score_ax.tick_params(axis="y", length=0, pad=7)
    score_ax.set_xticks([0, 20, 40, 60, 80, 100])

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=COLORS["fixed"],
            label="EfficientRAG (fixed K=10)",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            color=COLORS["dynamic"],
            label="Dynamic Top-K",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.835),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.55,
        0.04,
        "Final-context recall uses first-occurrence passage-ID deduplication capped at 10 documents.",
        ha="center",
        fontsize=7.5,
        color="#4F5964",
    )

    fig.savefig(OUTPUT / "dynamic_topk_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT / "dynamic_topk_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
