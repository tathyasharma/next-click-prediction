"""Static chart for the README: python -m nextclick.plots"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ["#257de0", "#f47230", "#00b894"]


def main():
    r = json.load(open("results/results.json"))
    stats = json.load(open("data/stats.json"))
    best = r["picked"]
    names = [f"{best} + daily update", best, "Session-kNN + daily refresh"]
    labels = [f"{best}, updated daily", f"{best}, never updated", "Session-kNN, refreshed daily"]
    dates = [f"{int(d['date'][-2:])} Sep" for d in stats["days"][1:]]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    for n, label, c, dy in zip(names, labels, COLORS, [-6, 0, 6]):
        y = [100 * r["test_by_day"][n][str(d)]["recall@20"] for d in range(1, 8)]
        ax.plot(dates, y, color=c, lw=2, marker="o", ms=7, mec="#ffffff", mew=2, label=label)
        ax.annotate(f"{y[-1]:.0f}%", (6, y[-1]), xytext=(9, dy), textcoords="offset points", va="center", color=INK)
    ax.set_ylim(0, 80)
    ax.set_xlim(-0.2, 6.5)
    ax.set_ylabel("Next click in top 20 (%)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("A frozen model fades as new products arrive", loc="left", fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig("results/staleness.png", dpi=160)


if __name__ == "__main__":
    main()
