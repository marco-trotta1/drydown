"""Render figures directly from the released score tables."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .evaluate import OUT
from .pack import LEADS, sites

INK = "#152e42"
SLATE = "#607184"
TEAL = "#007869"
RUST = "#b54926"
BLUE = "#4264a3"
RULE = "#dce3e5"
PALETTE = {
    "wetness": SLATE,
    "weather": TEAL,
    "history": INK,
    "residual": RUST,
    "balance": BLUE,
    "sensors": "#916b21",
    "uncoupled": "#826887",
}
NAMES = {
    "wetness": "Wetness",
    "weather": "Trees + weather",
    "history": "Trees · sensors",
    "residual": "Neural residual",
    "balance": "Water balance",
    "sensors": "Neural · sensors",
    "uncoupled": "No routing",
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": SLATE,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "pdf.fonttype": 42,
    }
)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=210, facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def project(lon, lat):
    angle = np.deg2rad(lon + 96) * 0.62
    radius = 91 - (lat - 38)
    return radius * np.sin(angle) * 0.8, 91 - radius * np.cos(angle)


def map_panel(ax):
    shapes = json.loads(Path("paper/states.json").read_text())
    for geo in shapes.values():
        parts = geo["coordinates"]
        for polygon in parts if geo["type"] == "MultiPolygon" else [parts]:
            x, y = project(*np.asarray(polygon[0]).T)
            ax.fill(x, y, color="#edf1f2", edgecolor="white", linewidth=0.8, zorder=0)
    ledger = pd.read_csv(OUT / "ledger.csv.gz")
    gain = ledger.event * (ledger.weather_alert - ledger.history_alert)
    table = (
        sites()
        .join(gain.groupby(ledger.site).sum().rename("gain"), on="site")
        .dropna(subset=["gain"])
    )
    x, y = project(table.longitude, table.latitude)
    for mask, c in (
        (table.gain < 0, RUST),
        (table.gain.abs() < 0.1, "#98a5b0"),
        (table.gain > 0, TEAL),
    ):
        ax.scatter(
            x[mask],
            y[mask],
            s=17 + np.abs(table.gain[mask]) * 4,
            c=c,
            ec="white",
            linewidth=0.6,
            alpha=0.95,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    for i, (color, label, count) in enumerate(
        [
            (TEAL, "more", (table.gain > 0).sum()),
            (SLATE, "tied", (table.gain.abs() < 0.1).sum()),
            (RUST, "fewer", (table.gain < 0).sum()),
        ]
    ):
        ax.text(
            0.15 + i * 0.34,
            -0.03,
            f"{count} {label}",
            transform=ax.transAxes,
            color=color,
            ha="center",
            weight="bold",
            size=9,
        )


def headline():
    table = pd.read_csv(OUT / "decline.csv").query("budget == 0.1")
    score = table.query("hours == 48").set_index("model")
    full = score.loc["weather"]
    base = score.loc["history"]
    fig = plt.figure(figsize=(11.5, 6.0))
    fig.text(
        0.045,
        0.929,
        "DRYDOWN     /     NATIONAL TEST                                      2020–2022     ·     5 CM     ·     48 HOURS",
        weight="bold",
        size=9,
        color=TEAL,
    )
    fig.text(
        0.045,
        0.843,
        f"Weather forecasts add {int(full.hits - base.hits):,} detections at the same budget",
        size=21,
        weight="bold",
    )
    fig.text(
        0.045,
        0.781,
        f"{int(full.days):,} decisions     /     {int(full.events):,} rapid declines     /     {int(full.warnings):,} warnings per model",
        color=SLATE,
        size=11,
    )
    fig.add_artist(plt.Line2D([0.045, 0.96], [0.73, 0.73], color=RULE, lw=1))
    fig.text(0.045, 0.66, "A    Events caught", size=11, weight="bold")
    fig.text(0.53, 0.66, "B    Change in hits by station", size=11, weight="bold")
    ax = fig.add_axes([0.184, 0.177, 0.23, 0.435])
    order = ["weather", "history", "wetness", "balance", "residual", "sensors"]
    for i, key in enumerate(order):
        row = score.loc[key]
        color = PALETTE[key]
        ax.barh(i, row.recall * 100, color=color, height=0.44)
        ax.text(-2, i, NAMES[key], ha="right", va="center", size=9)
        ax.text(
            row.recall * 100 + 1.2,
            i,
            f"{row.recall:.1%}",
            ha="left",
            va="center",
            color=color,
            weight="bold",
        )
    ax.set_xlim(0, score.recall.max() * 110)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.axis("off")
    map_panel(fig.add_axes([0.515, 0.20, 0.45, 0.445]))
    fig.text(
        0.045,
        0.079,
        "Each model ranks the same station days. The map compares the trees with and without HRES weather.",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.045,
        0.039,
        "Point area reflects the absolute difference in hits. Each test site lies outside its training region.",
        size=9,
        color=SLATE,
    )
    save(fig, "national")


def grid(ax):
    ax.grid(axis="y", color=RULE, linewidth=0.8)
    ax.set_axisbelow(True)


def diagnostics():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.27, top=0.85, wspace=0.26)
    recall = pd.read_csv(OUT / "decline.csv").query("budget == .1")
    bins = pd.read_csv(OUT / "decline_reliability.csv").query("hours == 48")
    keys = ["history", "weather", "balance", "residual"]
    for key in keys:
        rows = recall[recall.model == key]
        axes[0].plot(
            rows.hours,
            100 * rows.recall,
            "o-",
            color=PALETTE[key],
            label=NAMES[key],
            markersize=4,
            lw=2,
        )
        b = bins[(bins.model == key) & (bins.days >= 100)]
        axes[1].plot(b.predicted, b.observed, "o-", color=PALETTE[key], markersize=4, lw=1.8)
    axes[0].set(xticks=LEADS, xlabel="Lead time (hours)", ylabel="Recall (%)")
    axes[0].set_title("A    Fixed warning budget")
    axes[1].plot([0, 1], [0, 1], "--", color=SLATE, zorder=0, lw=1)
    axes[1].set(xlabel="Forecast probability", ylabel="Observed fraction", xlim=(0, 1), ylim=(0, 1))
    axes[1].set_title("B    Reliability at 48 hours")
    for ax in axes:
        grid(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=4)
    save(fig, "diagnostics")


def depths():
    stats = pd.read_csv(OUT / "continuous.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.55))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.16, top=0.82, wspace=0.19)
    color = LinearSegmentedColormap.from_list("skill", [RUST, "#faf9f6", TEAL])
    for j, name in enumerate(["balance", "residual"]):
        sample = stats[stats.model == name]
        gain = sample.pivot(index="depth", columns="hours", values="gain") * 1000
        ax = axes[j]
        ax.imshow(gain, cmap=color, vmin=-6, vmax=6, aspect="auto")
        for (row, col), value in np.ndenumerate(gain.to_numpy()):
            ax.text(
                col,
                row,
                f"{value:+.1f}" if abs(value) >= 0.05 else "0.0",
                ha="center",
                va="center",
                size=9,
                color="white" if abs(value) > 3.6 else INK,
            )
        ax.set(
            xticks=np.arange(6),
            xticklabels=LEADS,
            yticks=np.arange(5),
            yticklabels=gain.index,
            xlabel="Lead time (hours)",
            ylabel="Depth (cm)",
        )
        ax.set_title(["A    Water balance", "B    Neural residual"][j])
    save(fig, "depths")


if __name__ == "__main__":
    headline()
    diagnostics()
    depths()
