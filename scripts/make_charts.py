"""Run the offline demo and render the PNG charts in docs/.

Usage:  python3 scripts/make_charts.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from moderation.config import LABELS, POLICY_NAMES  # noqa: E402
from moderation.report import run_demo  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 130,
})


def pr_chart(res: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for color, label in zip(SERIES, LABELS):
        c = res["_pr_curves"][label]
        ap = res["classifier"]["per_label"][label]["average_precision"]
        ax.plot(c["recall"], c["precision"], color=color, lw=2,
                label=f"{POLICY_NAMES[label]} (AP {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 1.0)
    ax.set_title("Per-label precision-recall curves (held-out test, synthetic data)",
                 color=INK, loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def decision_chart(res: dict, path: Path) -> None:
    d = res["decisions_test"]
    names = ["Auto-approve", "Human review", "Auto-remove"]
    vals = [d["auto_approve_pct"], d["human_review_pct"], d["auto_remove_pct"]]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.set_axisbelow(True)
    ax.barh(names[::-1], vals[::-1], color=SERIES[0], height=0.5)
    for y, v in enumerate(vals[::-1]):
        ax.text(v + 1, y, f"{v:.1f}%", va="center", color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of test posts")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Three-way routing: {d['auto_handled_pct']:.1f}% handled without a human",
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def capacity_chart(res: dict, path: Path) -> None:
    sweep = res["capacity_sweep"]
    xs = [s["moderators"] for s in sweep]
    ys = [s["sla_breach_pct"] for s in sweep]
    sla = res["queue"]["sla_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, color=SERIES[0], lw=2, marker="o", markersize=7)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", color=INK, fontsize=9)
    ax.set_xlabel("Moderators on shift (24h coverage)")
    ax.set_ylabel(f"% of review items over {sla:g}h SLA")
    ax.set_xticks(xs)
    ax.set_title(f"Review-queue capacity sweep ({res['queue']['daily_volume']:,} posts/day, simulated)",
                 color=INK, loc="left")
    ax.set_ylim(bottom=0, top=max(ys) * 1.15 + 1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def backlog_chart(res: dict, path: Path) -> None:
    hb = res["queue_hourly_backlog"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(hb) + 1), hb, color=SERIES[0], lw=2)
    ax.set_xlabel("Hour of simulated day")
    ax.set_ylabel("Items waiting")
    ax.set_title(f"Review backlog by hour ({res['queue']['moderators']} moderators)",
                 color=INK, loc="left")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    res = run_demo(out_dir=ROOT)
    docs = ROOT / "docs"
    pr_chart(res, docs / "pr_curves.png")
    decision_chart(res, docs / "decision_breakdown.png")
    capacity_chart(res, docs / "capacity_sweep.png")
    backlog_chart(res, docs / "queue_backlog.png")
    print("wrote", ", ".join(p.name for p in sorted(docs.glob("*.png"))), "and results.json")


if __name__ == "__main__":
    main()
