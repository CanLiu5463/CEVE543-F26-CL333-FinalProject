"""Prepare consistent site-wide pseudo-observations and climate covariates."""
import argparse
import json
import os
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from copula_models import SINGLE
from download_data import STUDY_SITES, site_directory
from extract_events import END_YEAR

FIT_STEM = "copula_comparison_total_rain_no_duration_all_pairs_in_sample"
GLOBAL_STEM = f"{FIT_STEM}_wide_bounds_global_margins"
COMPONENT_PAIRS = tuple(combinations(SINGLE, 2))


def local_margin_probabilities(train_z, test_z, train_xy, test_xy, neighbors=150):
    """Training-only local empirical CDFs, leaving each training row out."""
    tree = cKDTree(train_z)
    k = min(neighbors, len(train_z) - 1)
    train_neighbors = tree.query(train_z, k=k + 1)[1]
    train_neighbors = np.array([
        indices[indices != i][:k] for i, indices in enumerate(train_neighbors)
    ])
    test_neighbors = tree.query(test_z, k=k)[1]

    def probability(values, indices):
        reference = train_xy[indices]
        less = (reference < values[:, None, :]).sum(axis=1)
        equal = (reference == values[:, None, :]).sum(axis=1)
        return (less + 0.5 * equal + 0.5) / (k + 1)

    return probability(train_xy, train_neighbors), probability(test_xy, test_neighbors)


def event_directory(city):
    return site_directory(city) / "rmc_bestfit" / f"through_{END_YEAR}"


def load_site_events(city):
    directory = event_directory(city)
    prefix = city.lower()
    events = pd.read_csv(directory / f"{prefix}_events_weather.csv")
    pairs = pd.read_csv(directory / f"{prefix}_total_rain_max_water.csv")
    for frame in (events, pairs):
        frame["EventStartUTC"] = pd.to_datetime(frame["EventStartUTC"], format="mixed", utc=True)
    paired = events.merge(pairs, on="EventStartUTC", validate="one_to_one")
    if len(paired) != len(events) or not np.allclose(paired["MaxWaterM"], paired["Y"],
                                                     atol=1e-9, rtol=0):
        raise ValueError(f"{city}: event pair files do not align.")
    return paired.rename(columns={"X": "TotalRainMM"})


def prepare_inputs(events, *, global_margins=True):
    counts = events["CycloneType"].value_counts()
    categories = [name for name in ("ETC", "TC", "Both") if counts.get(name, 0) >= 10]
    roni = events["RONI"]
    covariates = pd.DataFrame({
        "RONI": (roni - roni.mean()) / roni.std(),
        **{name: events["CycloneType"].eq(name).astype(float) for name in categories},
    })
    fields = events[["TotalRainMM", "MaxWaterM"]]
    if global_margins:
        uv = fields.rank(method="average").to_numpy() / (len(events) + 1)
    else:
        z = covariates.to_numpy()
        xy = fields.to_numpy()
        uv, _ = local_margin_probabilities(z, z, xy, xy)
    return uv, covariates


def parameter_path(city, group):
    cache = os.environ.get("COASTAL_PARAMETER_DIR")
    directory = Path(cache) / city if cache else event_directory(city)
    return directory / f"study_parameters_{group}.json"


def save_fits(city, group, rows):
    path = parameter_path(city, group)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def load_fits(city, group):
    path = parameter_path(city, group)
    if not path.is_file():
        raise FileNotFoundError(f"Run the {group} fitting step before reading {path.name}.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_reference_starts(city, group):
    path = event_directory(city) / f"{FIT_STEM}.csv"
    if path.is_file():
        rows = pd.read_csv(path)
        return {
            row.Family: [float(item.split("=", 1)[1])
                         for item in str(row.Parameters).split("; ") if "=" in item]
            for row in rows.itertuples(index=False) if row.Class == group
        }
    local = load_fits(city, "local_starts")
    return {row["Family"]: [float(f"{value:.5g}") for value in row["Parameters"]]
            for row in local if row["Class"] == group}


def run_sites(fit_site, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("sites", nargs="*", metavar="SITE")
    args = parser.parse_args()
    for city in args.sites or STUDY_SITES:
        if city not in STUDY_SITES:
            parser.error(f"Unknown site {city!r}. Choose from {', '.join(STUDY_SITES)}.")
        fit_site(city)
