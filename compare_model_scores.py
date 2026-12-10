"""Step 7: Score the saved fits and compare the three model classes."""
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau

from copula_metrics import model_row, pseudo_bic, tail_probability
from copula_models import SINGLE, logit_weight, mixture_density, single_density
from download_data import DATA, STUDY_SITES
from model_inputs import GLOBAL_STEM, event_directory, load_fits, load_site_events, prepare_inputs


MODEL_COUNTS = {"single": 7, "fixed": 21, "conditional": 21}


def score_fit(fit, uv, covariates, *, quantiles=(0.90, 0.95)):
    family = fit["Family"]
    params = np.asarray(fit["Parameters"])
    components = family.split("–")
    if len(components) == 1:
        log_density = single_density(family, params, uv)

        def predict(q, _):
            return tail_probability(family, params, q)
    else:
        first, second = components
        split = len(SINGLE[first][0])
        weight_start = split + len(SINGLE[second][0])
        z = covariates[fit["WeightColumns"]].to_numpy()
        log_density = mixture_density(components, params, uv, z)
        weight = expit(logit_weight(params[weight_start:], z))

        def predict(q, _):
            return (1 - weight) * tail_probability(first, params[:split], q) + weight * tail_probability(
                second, params[split:weight_start], q,
            )

    return model_row(
        fit["Class"], family, params, fit["Names"], fit["Loss"], log_density,
        uv, predict, fit["AtBound"], quantiles=quantiles,
    )


def compare_site(city, quantiles):
    events = load_site_events(city)
    uv, covariates = prepare_inputs(events)
    rows = []
    for group, expected in MODEL_COUNTS.items():
        fits = load_fits(city, group)
        if len(fits) != expected or len({fit["Family"] for fit in fits}) != expected:
            raise ValueError(f"{city}: expected {expected} unique models in {group}.")
        rows.extend(score_fit(fit, uv, covariates, quantiles=quantiles) for fit in fits)
    scores = pd.DataFrame(rows).sort_values("TestMeanLogPL", ascending=False)
    scores.insert(0, "City", city)
    scores = scores.rename(columns={
        "TrainPseudoAIC": "PseudoAIC", "TestMeanLogPL": "InSampleMeanLogPL",
    })
    scores["PseudoBIC"] = pseudo_bic(scores["InSampleMeanLogPL"], scores["ParameterCount"], len(events))
    scores["FitEvents"] = len(events)
    scores["RawKendallTau"] = kendalltau(events["TotalRainMM"], events["MaxWaterM"]).statistic
    scores["CycloneCovariates"] = ", ".join(covariates.columns[1:]) or "None"
    scores["Margins"] = "Full-site empirical midranks"
    metrics = ["PseudoAIC", "PseudoBIC", *[f"P{q * 100:.0f}Brier" for q in quantiles]]
    if not np.isfinite(scores[metrics]).all().all():
        raise ValueError(f"{city}: nonfinite fit scores.")
    scores.to_csv(event_directory(city) / f"{GLOBAL_STEM}.csv", index=False)
    return scores


def compare_models(*, p90_only=False):
    quantiles = (0.90,) if p90_only else (0.90, 0.95)
    scores = pd.concat([compare_site(city, quantiles) for city in STUDY_SITES], ignore_index=True)
    scores.to_csv(DATA / f"{GLOBAL_STEM}_through_2025.csv", index=False)
    for group, category in zip(MODEL_COUNTS, ("Single", "Fixed mixture", "Conditional mixture")):
        scores.loc[scores["Class"].eq(category)].to_csv(
            DATA / f"{GLOBAL_STEM}_{group}_through_2025.csv", index=False,
        )
    for metric in ("PseudoAIC", "PseudoBIC", "P90Brier"):
        best = scores.loc[scores.groupby("City", sort=False)[metric].idxmin()]
        print(best[["City", "Class", "Family", metric]].to_string(index=False))
    print(f"Saved {len(scores)} model comparisons.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p90-only", action="store_true", help="Skip the P95 score.")
    compare_models(p90_only=parser.parse_args().p90_only)
