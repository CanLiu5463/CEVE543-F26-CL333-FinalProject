"""Plot annual rain-event statistics under five dry-gap definitions."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from extract_events import hourly_observations
from download_data import DATA
from plot_annual_rain_event_statistics import SITES, summarize_years


GAPS = [
    (3, "#355b9a", "-"),
    (6, "#29866c", "-"),
    (12, "#bb4f20", "-"),
    (24, "#7962a2", "-"),
    (72, "#424242", "-"),
]


def main():
    years = np.arange(1960, 2026)
    hours = pd.date_range("1960-01-01", "2026-01-01", freq="h", inclusive="left")
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14, "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True, sharey="col", facecolor="white")
    fig.subplots_adjust(left=.12, right=.98, top=.92, bottom=.14, hspace=.22, wspace=.18)
    metrics = [
        ("RainEventCount", "Rainfall events per year"),
        ("MeanEventRainMM", "Mean total rainfall per event (mm)"),
    ]

    tables = []
    for row, (site, directory, prefix) in enumerate(SITES):
        rain = hourly_observations(
            DATA / directory, prefix, "precip", "DATE", "HourlyPrecipitation"
        ).reindex(hours).to_numpy(dtype=float)
        for gap, color, style in GAPS:
            table = summarize_years(site, rain, hours, years, dry_gap=gap)
            table.insert(2, "DryGapHours", gap)
            tables.append(table)
            for col, (metric, _) in enumerate(metrics):
                axes[row, col].plot(
                    years, table[metric].to_numpy(dtype=float, na_value=np.nan),
                    color=color, linestyle=style, linewidth=1.55, label=f"{gap} h",
                )
        for col, (_, heading) in enumerate(metrics):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(heading, fontsize=14, pad=9)
            if col == 0:
                ax.set_ylabel(site)
            ax.set(xlim=(1960, 2025.5), xticks=range(1960, 2021, 10))
            ax.grid(axis="y", color="#e7e7e7", linewidth=.7)
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[0]:
        ax.set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel("Year")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Minimum dry interval", loc="lower center",
               bbox_to_anchor=(.55, .015), ncol=5, frameon=False)

    data = pd.concat(tables, ignore_index=True)
    data.to_csv(DATA / "annual_rain_event_dry_gap_sensitivity.csv", index=False)
    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"rain_event_dry_gap_sensitivity.{extension}", dpi=350)


if __name__ == "__main__":
    main()
