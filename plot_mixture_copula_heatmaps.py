"""Show all two-family mixture scores using site-specific ranks for color."""
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from copula_models import SINGLE
from download_data import DATA


SITES = {"Seattle": "Seattle", "SanFrancisco": "San Francisco",
         "Pensacola": "Pensacola", "NewYork": "New York"}
METRICS = [("PseudoAIC", "Pseudo-AIC", ",.1f"),
           ("PseudoBIC", "Pseudo-BIC", ",.1f"),
           ("P90Brier", "P90 Brier", ".5f")]


def main():
    source = DATA / (
        "copula_comparison_total_rain_no_duration_all_pairs_in_sample_"
        "wide_bounds_global_margins_through_2025.csv"
    )
    fits = pd.read_csv(source)
    families = [f"{a}–{b}" for a, b in combinations(SINGLE, 2)]
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14, "pdf.fonttype": 42})
    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)

    for category, slug in [("Fixed mixture", "fixed"), ("Conditional mixture", "conditional")]:
        data = fits.loc[fits["Class"].eq(category)]
        if len(data) != len(SITES) * len(families):
            raise ValueError(f"Expected 21 pairs for each site in {category}.")
        fig, axes = plt.subplots(1, 3, figsize=(18, 10.5), facecolor="white")
        fig.subplots_adjust(left=.22, right=.985, top=.90, bottom=.10, wspace=.10)
        for j, (ax, (metric, label, fmt)) in enumerate(zip(axes, METRICS)):
            values = data.pivot(index="Family", columns="City", values=metric).loc[families, list(SITES)]
            if not np.isfinite(values.to_numpy()).all():
                raise ValueError(f"Missing or nonfinite {metric} scores in {category}.")
            ranks = values.rank(axis=0, method="min")
            image = ax.imshow(ranks, cmap="Blues_r", norm=Normalize(1, len(families)),
                              aspect="auto", interpolation="nearest")
            ax.set_title(label, pad=12)
            ax.set_xticks(range(len(SITES)), list(SITES.values()), fontsize=11)
            ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
            ax.set_yticks(range(len(families)), [f.replace("–", " + ") for f in families])
            ax.tick_params(axis="y", labelleft=j == 0, length=0, labelsize=12)
            for row, col in np.ndindex(values.shape):
                rank = ranks.iat[row, col]
                value = format(values.iat[row, col], fmt).replace("-", "−")
                ax.text(col, row, value, ha="center", va="center", fontsize=10,
                        color="white" if rank <= 9 else "#182f40",
                        fontweight="bold" if rank == 1 else "normal")
            for spine in ax.spines.values():
                spine.set_visible(False)
        color_ax = fig.add_axes([.46, .057, .29, .016])
        colorbar = fig.colorbar(image, cax=color_ax, orientation="horizontal", ticks=[1, 6, 11, 16, 21])
        colorbar.set_label("Rank within site and metric", labelpad=2)
        colorbar.outline.set_visible(False)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"mixed_copula_{slug}_heatmap.{extension}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
