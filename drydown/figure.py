"""Render the main result from the published scores and paired alert ledger."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

INK = "#132f43"
GRAY = "#496274"
GRID = "#d8e2e5"
TEAL = "#00796e"
ORANGE = "#b95425"
SITES = {
    "OR": "Corvallis, OR",
    "AZ": "Tucson, AZ",
    "KS": "Manhattan, KS",
    "OH": "Wooster, OH",
    "SC": "Blackville, SC",
}


def draw(folder=Path("results")):
    table = pd.read_csv(folder / "metrics.csv").query("site == 'all'").set_index("model")
    limits = pd.read_csv(folder / "recall.csv")
    ci = limits[limits.reference == "absolute"].set_index("model")
    delta = limits.query("model == 'M3' and reference == 'M1'").iloc[0]
    events = pd.read_csv(folder / "decisions.csv").query("event == True")
    shift = events.M3_alert - events.M1_alert
    new = shift.gt(0).groupby(events.site).sum().reindex(SITES, fill_value=0)
    lost = shift.lt(0).groupby(events.site).sum().reindex(SITES, fill_value=0)
    m = table.loc["M3"]
    plt.switch_backend("Agg")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(12, 6.5), facecolor="white")
    left = fig.add_axes([0.212, 0.29, 0.218, 0.425])
    right = fig.add_axes([0.711, 0.29, 0.207, 0.425])

    def rule(y):
        fig.add_artist(
            Line2D([0.042, 0.958], [y, y], lw=0.8, color=GRID, transform=fig.transFigure)
        )

    def label(x, y, s, size=10, color=INK, weight="normal", ha="left"):
        fig.text(x, y, s, fontsize=size, ha=ha, va="center", weight=weight, color=color)

    label(0.042, 0.937, "DRYDOWN    /    NOAA USCRN × GFS", 10, TEAL, "bold")
    label(0.958, 0.937, "APR 2025   –   MAR 2026", 9.5, GRAY, ha="right")
    label(0.042, 0.857, "Can weather forecasts flag rapid soil drying?", 22, INK, "bold")
    label(
        0.042,
        0.793,
        f"{int(m.days):,} station days    ·    {int(m.events)} rapid declines over 48 hours    ·    "
        f"{int(m.alerts)} alerts per model    ·    Each test station held out of training",
        11,
        GRAY,
    )
    rule(0.748)
    label(0.042, 0.695, "A    Event recall", 13, INK, "bold")
    label(0.042, 0.645, "Share of rapid declines flagged at the start", 10, GRAY)
    label(0.548, 0.695, "B    Which events changed?", 13, INK, "bold")
    label(0.548, 0.645, "M1 only", 10, ORANGE, "bold")
    label(0.628, 0.645, "or", 10, GRAY)
    label(0.651, 0.645, "M3 only", 10, TEAL, "bold")
    label(0.733, 0.645, "at each station", 10, GRAY)
    label(0.50, 0.645, "Hits", 9, GRAY, ha="right")
    label(0.958, 0.645, "Net", 9, GRAY, ha="right")

    for ax in (left, right):
        ax.set_ylim(-0.53, 5.95)
        ax.set_yticks([])
        ax.set_facecolor("none")
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=5, labelsize=9, colors=GRAY)
    xmax = int(np.ceil(ci.high.max() * 100 / 20) * 20)
    left.set_xlim(0, xmax)
    ticks = np.arange(0, xmax + 1, 20)
    left.set_xticks(ticks, [f"{t}%" for t in ticks])
    left.vlines(ticks, -0.47, 4.47, color=GRID, lw=0.8)
    names = ["Trend", "Wetness", "M1", "M2", "M3"]
    titles = [
        "Prior 24 h decline",
        "Local wetness",
        "M1   Soil history",
        "M2   + atmosphere",
        "M3   + precipitation",
    ]
    for y, name, title in zip(range(4, -1, -1), names, titles, strict=True):
        row = ci.loc[name]
        color = TEAL if name == "M3" else INK if name in ("M1", "M2") else GRAY
        fy = 0.29 + (y + 0.53) * 0.425 / 6.48
        weight = "bold" if name == "M3" else "normal"
        label(0.042, fy, title, 10, color, weight)
        label(0.50, fy, str(int(table.at[name, "hits"])), 11, color, weight, "right")
        left.hlines(y, row.low * 100, row.high * 100, color=color, lw=2)
        left.scatter(row.estimate * 100, y, s=82, color=color, edgecolor="white", lw=0.9, zorder=3)

    maximum = max(int(max(new.max(), lost.max())), 1)
    span = int(np.ceil(maximum / 2) * 2)
    right.set_xlim(-span * 1.24, span * 1.24)
    right.set_xticks([-span, 0, span], [str(span), "0", str(span)])
    right.vlines([-span, 0, span], -0.47, 4.47, color=[GRID, GRAY, GRID], lw=0.8)
    for y, (site, name) in zip(range(4, -1, -1), SITES.items(), strict=True):
        fy = 0.29 + (y + 0.53) * 0.425 / 6.48
        net = int(new[site] - lost[site])
        label(0.548, fy, name, 10)
        label(
            0.958,
            fy,
            f"{net:+d}" if net else "0",
            11,
            TEAL if net > 0 else ORANGE if net < 0 else INK,
            "bold",
            "right",
        )
        for count, sign, color in [(new[site], 1, TEAL), (lost[site], -1, ORANGE)]:
            right.barh(y, count * sign, height=0.43, color=color)
            right.text(
                (count + 0.12 * span) * sign,
                y,
                str(count),
                color=color,
                va="center",
                ha="center",
                size=9,
            )
    rule(0.221)
    label(
        0.042,
        0.166,
        f"M3 gained {int(delta.gained)} hits and lost {int(delta.lost)} compared with M1.",
        12,
        INK,
        "bold",
    )
    label(
        0.958,
        0.166,
        f"Recall change   {delta.estimate * 100:+.1f} pp    (95% CI   {delta.low * 100:+.1f} to {delta.high * 100:+.1f})",
        11,
        TEAL,
        "bold",
        "right",
    )
    label(
        0.042,
        0.1,
        "Events exceed the local seasonal 90th percentile of 5 cm moisture decline. Consecutive starts can overlap.",
        9.5,
        GRAY,
    )
    label(
        0.042,
        0.058,
        "Each station gets one alert per ten eligible days, rounded. Intervals use paired 14-day blocks and fixed alert decisions.",
        9.5,
        GRAY,
    )
    fig.savefig(folder / "drydown.png", dpi=220)
    fig.savefig(folder / "drydown.pdf", metadata={"CreationDate": None, "Creator": "Drydown"})
    plt.close(fig)


if __name__ == "__main__":
    draw()
