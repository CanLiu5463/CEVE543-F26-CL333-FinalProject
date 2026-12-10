"""Compare 80-year AND return contours using full-sample copula fits."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from copula_models import SINGLE
from copula_metrics import joint_upper_probability
from download_data import DATA
from run_coastal_study import SITE_LABELS, result_path


METRICS = [
    ("PseudoAIC", "Pseudo-AIC", "#176899", "-"),
    ("PseudoBIC", "Pseudo-BIC", "#a03e20", "--"),
    ("P90Brier", "P90 Brier", "#27745d", ":"),
]


def joint_probability(fit, events):
    params = dict(
        (name, float(value)) for name, value in
        (item.split("=") for item in str(fit.Parameters).split("; ") if "=" in item)
    )
    components = fit.Family.split("–")
    if len(components) == 1:
        return lambda u, v: joint_upper_probability(components[0], fit.Parameters, u, v)

    first, second = components
    logit = np.full(len(events), params[f"{second}_weight_intercept"])
    if "RONI" in params:
        index = events["RONI"]
        logit += params["RONI"] * ((index - index.mean()) / index.std()).to_numpy()
    for label in ("TC", "ETC", "Both"):
        if label in params:
            logit += params[label] * events["CycloneType"].eq(label).to_numpy()
    # Marginalize conditional weights over the full site's event climatology.
    weight = expit(logit).mean()
    descriptions = [
        ", ".join(f"{key}={params[f'{family}_{key}']:.15g}" for key in SINGLE[family][0])
        for family in components
    ]

    def upper(u, v):
        first_joint = joint_upper_probability(first, descriptions[0], u, v)
        second_joint = joint_upper_probability(second, descriptions[1], u, v)
        return (1 - weight) * first_joint + weight * second_joint

    return upper


def empirical_margin(values):
    probabilities = values.rank(method="average").to_numpy() / (len(values) + 1)
    order = np.argsort(probabilities)
    p, x = probabilities[order], values.to_numpy()[order]
    return p[-1], lambda q: np.interp(q, p, x)


def contour(upper, target, rain_max, water_max, floor=.90):
    # Find the part of the AND contour supported by the empirical margins.
    def crossing(f, lower, higher):
        if f(lower) * f(higher) > 0:
            return None
        return brentq(f, lower, higher, xtol=1e-11)

    left = crossing(lambda u: upper(u, water_max) - target, floor, rain_max)
    right = crossing(lambda u: upper(u, floor) - target, floor, rain_max)
    x0 = floor if left is None else left
    x1 = rain_max if right is None else right
    if x1 < x0:
        return []
    points = []
    for u in np.linspace(x0, x1, 85):
        lower = upper(u, floor) - target
        higher = upper(u, water_max) - target
        if lower < -1e-10 or higher > 1e-10:
            continue
        if abs(lower) <= 1e-10:
            v = floor
        elif abs(higher) <= 1e-10:
            v = water_max
        else:
            v = brentq(lambda level: upper(u, level) - target, floor, water_max, xtol=1e-11)
        if not np.isclose(upper(u, v), target, atol=1e-9, rtol=0):
            raise ValueError("The computed contour does not match its target probability.")
        points.append((u, v))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, default=80, help="AND return period in years.")
    args = parser.parse_args()
    if args.years <= 0:
        parser.error("--years must be positive.")

    fits = pd.read_csv(result_path("all"))
    paired = pd.read_csv(DATA / "seattle_sanfrancisco_pensacola_newyork_event_climate_pairs_through_2025.csv")
    # These are the years with hourly rain observations used for the earlier
    # return-interval comparison, including years with sparse observations.
    observation_years = {"Seattle": 58, "SanFrancisco": 65, "Pensacola": 28, "NewYork": 66}

    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), facecolor="white")
    fig.subplots_adjust(left=.11, right=.97, top=.94, bottom=.15, hspace=.28, wspace=.28)
    rows, diagonal = [], []
    for ax, (city, label) in zip(axes.flat, SITE_LABELS.items()):
        events = paired.loc[paired.Site.eq(label)]
        scores = fits.loc[fits.City.eq(city)]
        if len(events) != scores.FitEvents.iat[0]:
            raise ValueError(f"{label}: event count differs from the fitted models.")
        rate = len(events) / observation_years[city]
        target = 1 / (args.years * rate)
        rain_max, rain_value = empirical_margin(events.TotalRainMM)
        water_max, water_value = empirical_margin(events.MaxWaterM)

        for metric, heading, color, style in METRICS:
            fit = scores.loc[scores[metric].idxmin()]
            upper = joint_probability(fit, events)
            points = contour(upper, target, rain_max, water_max)
            if points:
                u, v = np.asarray(points).T
                ax.plot(rain_value(u), water_value(v), color=color, linestyle=style,
                        linewidth=2.2, label=heading)
                rows.extend({
                    "City": label, "Criterion": heading, "Class": fit.Class,
                    "Family": fit.Family, "ReturnYears": args.years, "JointProbability": target,
                    "RainProbability": x, "WaterProbability": y,
                    "RainMM": rain_value(x), "WaterM": water_value(y),
                } for x, y in points)
            upper_limit = min(rain_max, water_max)
            q = np.nan
            if upper(.90, .90) >= target >= upper(upper_limit, upper_limit):
                q = brentq(lambda p: upper(p, p) - target, .90, upper_limit, xtol=1e-11)
            diagonal.append({
                "City": label, "Criterion": heading, "Class": fit.Class, "Family": fit.Family,
                "EventsPerYear": rate, "JointProbability": target, "EqualPercentile": 100 * q,
                "RainMM": rain_value(q), "WaterM": water_value(q), "P95Brier": fit.P95Brier,
            })
        ax.set_title(label, loc="left", fontweight="bold", fontsize=14)
        ax.grid(color="#e8e8e8", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Total event rainfall (mm)")
    fig.supylabel("Maximum water level (m relative to MSL)", x=.025)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.54, .025),
               ncol=3, frameon=False)

    stem = f"joint_and_return_period_{args.years}yr"
    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=350)
    pd.DataFrame(rows).to_csv(DATA / f"{stem}_contours.csv", index=False)
    table = pd.DataFrame(diagonal)
    table.to_csv(DATA / f"{stem}_equal_percentile.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
