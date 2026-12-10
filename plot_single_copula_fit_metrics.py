"""Plot full-sample diagnostics for the seven single copula families."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import pandas as pd

from download_data import DATA


SITES = [("Seattle", "Seattle, WA"), ("SanFrancisco", "San Francisco, CA"),
         ("Pensacola", "Pensacola, FL"), ("NewYork", "New York, NY")]
FAMILIES = ["Independence", "Gaussian", "Student-t", "Frank", "Clayton",
            "Survival Clayton", "Gumbel"]
METRICS = [("PseudoAIC", "Pseudo-AIC"),
           ("PseudoBIC", "Pseudo-BIC"),
           ("P90Brier", "P90 Brier score")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-margins", action="store_true",
                        help="Use results fitted with global empirical ranks.")
    parser.add_argument("--horizontal-lines", action="store_true",
                        help="Draw horizontal stems from zero to each score.")
    args = parser.parse_args()
    suffix = "_wide_bounds_global_margins" if args.global_margins else ""
    filename = f"copula_comparison_total_rain_no_duration_all_pairs_in_sample{suffix}_through_2025.csv"
    fits = pd.read_csv(DATA / filename).query("Class == 'Single'")
    if len(fits) != len(SITES) * len(FAMILIES):
        raise ValueError("Expected seven single-copula results for each of the four sites.")

    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14, "pdf.fonttype": 42})
    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), sharey=True, facecolor="white")
    fig.subplots_adjust(left=.12, right=.98, top=.90, bottom=.065, hspace=.62, wspace=.20)
    for row, (city, city_label) in enumerate(SITES):
        table = fits[fits.City.eq(city)].set_index("Family").loc[FAMILIES]
        for col, (metric, label) in enumerate(METRICS):
            ax = axes[row, col]
            scores = table[metric]
            colors = ["#176899" if family == scores.idxmin() else "#7b8993"
                      for family in FAMILIES]
            positions = range(len(FAMILIES))
            if args.horizontal_lines:
                ax.hlines(positions, 0, scores, colors=colors, linewidth=1.8, zorder=2)
            ax.scatter(scores, positions, color=colors, s=34, zorder=3)
            ax.set_yticks(range(len(FAMILIES)), FAMILIES)
            ax.set_ylim(len(FAMILIES) - .5, -.5)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e4e4e4", linewidth=.7)
            ax.grid(axis="y", color="#f0f0f0", linewidth=.6)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0, labelleft=col == 0)
            if row == 0:
                ax.text(.5, 1.29, label, ha="center", transform=ax.transAxes)
        axes[row, 0].set_title(city_label, loc="left", fontweight="bold", fontsize=14, pad=6)
    style_suffix = "_horizontal" if args.horizontal_lines else ""
    for extension in ("png", "pdf"):
        fig.savefig(output / f"single_copula_in_sample_fit_metrics{suffix}{style_suffix}.{extension}",
                    dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    main()
