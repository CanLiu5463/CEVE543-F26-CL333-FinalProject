"""Plot annual counts and mean rainfall totals for complete 12-hour-gap events."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from extract_events import complete_rain_events, hourly_observations
from download_data import DATA


SITES = [
    ("Seattle, WA", "seattle", "seatac"),
    ("San Francisco, CA", "SanFrancisco", "sanfrancisco"),
    ("Pensacola, FL", "Pensacola", "pensacola"),
    ("New York, NY", "NewYork", "newyork"),
]


def annual_statistics(site, directory, prefix, hours, years):
    rain = hourly_observations(
        directory, prefix, "precip", "DATE", "HourlyPrecipitation"
    ).reindex(hours).to_numpy(dtype=float)
    return summarize_years(site, rain, hours, years)


def summarize_years(site, rain, hours, years, dry_gap=12):
    hour_years = hours.year.to_numpy()
    observed = pd.Series(hour_years[np.isfinite(rain)]).value_counts().reindex(years, fill_value=0)
    expected = pd.Series(hour_years).value_counts().reindex(years)
    event_totals = pd.DataFrame(
        [(hour_years[start], rain[start:end + 1].sum())
         for start, end in complete_rain_events(rain, dry_gap=dry_gap)],
        columns=["Year", "EventRainMM"],
    )
    grouped = event_totals.groupby("Year")["EventRainMM"]
    counts = grouped.size().reindex(years, fill_value=0).where(observed.gt(0)).astype("Int64")
    stats = pd.DataFrame({
        "Site": site,
        "RainEventCount": counts,
        "MeanEventRainMM": grouped.mean().reindex(years),
        "ValidRainHours": observed,
        "RainCoveragePct": 100 * observed / expected,
    })
    return stats.rename_axis("Year").reset_index()


def main():
    years = np.arange(1960, 2026)
    hours = pd.date_range("1960-01-01", "2026-01-01", freq="h", inclusive="left")
    tables = [annual_statistics(site, DATA / directory, prefix, hours, years)
              for site, directory, prefix in SITES]
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(DATA / "annual_rain_event_statistics_12h.csv", index=False)

    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14, "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True, sharey="col", facecolor="white")
    fig.subplots_adjust(left=.12, right=.98, top=.92, bottom=.09, hspace=.22, wspace=.18)
    metrics = [
        ("RainEventCount", "Rainfall events per year", "#176899"),
        ("MeanEventRainMM", "Mean total rainfall per event (mm)", "#a03e20"),
    ]
    for row, table in enumerate(tables):
        for col, (metric, heading, color) in enumerate(metrics):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(heading, fontsize=14, pad=9)
            if col == 0:
                ax.set_ylabel(table["Site"].iat[0])
            series = table[metric].to_numpy(dtype=float, na_value=np.nan)
            ax.plot(table["Year"], series, color=color, linewidth=1.55)
            ax.set(xlim=(1960, 2025.5), xticks=range(1960, 2021, 10))
            ax.grid(axis="y", color="#e7e7e7", linewidth=.7)
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[0]:
        ax.set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel("Year")

    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"annual_rain_event_statistics_12h.{extension}", dpi=350)


if __name__ == "__main__":
    main()
