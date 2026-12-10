"""Compare single, fixed mixture, and weather-dependent copulas by city."""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau
from copula_models import SINGLE, at_bound, logit_weight, mixture_density, optimize, single_density
from copula_metrics import conditional_water_probability, model_row, tail_probability
from extract_events import DEFAULT_END_YEAR, export_city_events
from match_weather import events_with_weather
from model_inputs import local_margin_probabilities
from download_data import CITIES, DATA

VALIDATION_YEAR = 2011
MODEL_GROUPS = {
    "single": "Single",
    "fixed": "Fixed mixture",
    "conditional": "Conditional mixture",
}


# Parameter names, bounded search ranges and starting values.
COMPONENTS = [("Frank", "Gaussian"), ("Gaussian", "Gumbel"), ("Frank", "Gumbel")]


def compare(city, events, rainfall_field="PeakRainMM", *, pot_validation=False, pot_fit=False,
            duration_in_weights=True, duration_in_margins=True, climate_ablation=False,
            all_pairs=False, validation_year=VALIDATION_YEAR, in_sample=False,
            wide_bounds=False, reference_fits=None, global_margins=False, model_group="all"):
    years = events["EventStartUTC"].dt.year
    training = years < validation_year
    train, test = (events, events) if in_sample else (events.loc[training], events.loc[~training])
    reference_train = train
    if pot_validation:
        rain_cut = reference_train[rainfall_field].quantile(0.90)
        test = test.loc[test[rainfall_field] > rain_cut]
        if pot_fit:
            train = train.loc[train[rainfall_field] > rain_cut]
    if min(len(train), len(test)) < 20:
        raise ValueError(f"{city}: too few events for chronological validation.")
    counts = pd.concat([train["CycloneType"].value_counts().rename("Train"),
                        test["CycloneType"].value_counts().rename("Test")], axis=1).fillna(0)
    print(f"{city} cyclone event counts:\n{counts.to_string()}", flush=True)

    # Choose cyclone terms from training counts only.
    cyclone_cols = [
        label for label in ("ETC", "TC", "Both")
        if label in counts.index and counts.loc[label, "Train"] >= 10
    ]

    def design(frame):
        return pd.DataFrame({
            "log_duration": np.log(frame["DurationHours"]),
            "RONI": frame["RONI"],
            **{label: (frame["CycloneType"] == label).astype(float) for label in cyclone_cols},
        })

    a, b = design(train), design(test)
    numeric = ["log_duration", "RONI"]
    center = a[numeric].mean()
    scale = a[numeric].std()
    a[numeric] = (a[numeric] - center) / scale
    b[numeric] = (b[numeric] - center) / scale
    fields = [rainfall_field, "MaxWaterM"]
    if global_margins:
        if not in_sample or pot_validation:
            raise ValueError("Global ranks require full-sample fitting and scoring.")
        train_uv = train[fields].rank(method="average").to_numpy() / (len(train) + 1)
        test_uv = train_uv
    else:
        margin_columns = list(a.columns) if duration_in_margins else [
            column for column in a.columns if column != "log_duration"
        ]
        train_z, test_z = a[margin_columns].to_numpy(), b[margin_columns].to_numpy()
        train_xy = train[fields].to_numpy()
        test_xy = test[fields].to_numpy()
        neighbors = min(150, max(20, int(np.sqrt(len(train)) * 2))) if pot_validation else 150
        train_uv, test_uv = local_margin_probabilities(
            train_z, test_z, train_xy, test_xy, neighbors=neighbors
        )
        if in_sample:
            test_uv = train_uv
    tail_cases = None
    if pot_validation:
        tail_cases = {}
        # Set physical water-level cutoffs from the same parent training sample.
        for q in (0.90, 0.95):
            water_cut = reference_train["MaxWaterM"].quantile(q)
            threshold_xy = test_xy.copy()
            threshold_xy[:, 1] = np.nextafter(water_cut, np.inf)
            _, threshold_uv = local_margin_probabilities(
                train_z, test_z, train_xy, threshold_xy, neighbors=neighbors
            )
            tail_cases[q] = (threshold_uv[:, 1], test_xy[:, 1] > water_cut)
    rows = []
    family_bounds = {family: spec[1] for family, spec in SINGLE.items()}
    slope_limit = 16 if wide_bounds else 8
    if wide_bounds:
        for family in ("Frank", "Clayton", "Survival Clayton", "Gumbel"):
            lower, _ = family_bounds[family][0]
            family_bounds[family] = ((-50 if family == "Frank" else lower, 50),)

    reference_starts = {}
    if reference_fits is not None:
        for row in reference_fits.itertuples(index=False):
            reference_starts[row.Class, row.Family] = [
                float(item.split("=", 1)[1]) for item in str(row.Parameters).split("; ")
                if "=" in item
            ]
    single_params = {}
    single_families = ("Frank", "Gaussian") if climate_ablation else SINGLE
    for family in single_families:
        names, _, starts = SINGLE[family]
        bounds = family_bounds[family]
        if ("Single", family) in reference_starts:
            starts = [*starts, reference_starts["Single", family]]
        if bounds:
            params, loss = optimize(
                lambda p: single_density(family, p, train_uv), starts, bounds,
                reference=reference_starts.get(("Single", family)),
            )
        else:
            params, loss = (), 0.0
        single_params[family] = params
        if model_group in ("fixed", "conditional"):
            continue
        rows.append(model_row(
            "Single", family, params, names, loss, single_density(family, params, test_uv),
            test_uv, lambda q, v: (
                tail_probability(family, params, q) if v is None else
                conditional_water_probability(family, params, test_uv[:, 0], v)
            ), at_bound(params, bounds), tail_cases,
        ))

    weight_columns = list(a.columns)
    if not duration_in_weights:
        weight_columns.remove("log_duration")

    component_pairs = COMPONENTS
    if climate_ablation:
        component_pairs = [("Gaussian", "Frank")] if global_margins else [("Frank", "Gaussian")]
    if all_pairs:
        component_pairs = list(combinations(SINGLE, 2))
    if model_group == "single":
        component_pairs = []
    for components in component_pairs:
        first, second = components
        first_end = len(SINGLE[first][0])
        second_end = first_end + len(SINGLE[second][0])
        component_bounds = [*family_bounds[first], *family_bounds[second], (-12, 12)]
        initial = [*single_params[first], *single_params[second]]
        names = [f"{component}_{name}" for component in components for name in SINGLE[component][0]]
        family = f"{first}–{second}"
        weight_specs = [("Fixed mixture", []), ("Conditional mixture", weight_columns)]
        if model_group == "fixed":
            weight_specs = weight_specs[:1]
        if climate_ablation:
            weight_specs = [
                ("Fixed mixture", []), ("ENSO only", ["RONI"]),
                ("Cyclone only", cyclone_cols), ("ENSO + cyclone", ["RONI", *cyclone_cols]),
            ]
        weight_scores = {}
        for category, cols in weight_specs:
            za, zb = a[cols].to_numpy(), b[cols].to_numpy()
            bounds = component_bounds + [(-slope_limit, slope_limit)] * len(cols)
            starts = [
                [*initial, intercept, *np.zeros(len(cols))]
                for intercept in (-3, 0, 3)
            ]
            if cols:
                starts.append([*constant_params, *np.zeros(len(cols))])
            key = category, family
            if key in reference_starts:
                starts.append(reference_starts[key])
            params, loss = optimize(
                lambda p: mixture_density(components, p, train_uv, za), starts, bounds,
                reference=reference_starts.get(key),
            )
            if not cols:
                constant_params = params
            if model_group == "conditional" and category == "Fixed mixture":
                continue
            weight = expit(logit_weight(params[second_end:], zb))
            test_logpdf = mixture_density(components, params, test_uv, zb)
            weight_scores[category] = test_logpdf
            rows.append(model_row(
                category, family, params,
                [*names, f"{second}_weight_intercept", *cols],
                loss, test_logpdf, test_uv,
                lambda q, v: (1 - weight) * (
                    tail_probability(first, params[:first_end], q) if v is None else
                    conditional_water_probability(first, params[:first_end], test_uv[:, 0], v)
                ) + weight * (
                    tail_probability(second, params[first_end:second_end], q) if v is None else
                    conditional_water_probability(second, params[first_end:second_end], test_uv[:, 0], v)
                ),
                at_bound(params, bounds), tail_cases,
            ))

    if climate_ablation and not in_sample:
        baseline = weight_scores["Fixed mixture"]
        test_year = test["EventStartUTC"].dt.year.to_numpy()
        _, year_index, counts_by_year = np.unique(
            test_year, return_inverse=True, return_counts=True
        )
        draws = np.random.default_rng(2026).integers(
            len(counts_by_year), size=(4000, len(counts_by_year))
        )
        for row in rows:
            if row["Class"] not in weight_scores:
                continue
            references = [("Fixed", baseline)]
            if row["Class"] == "ENSO + cyclone":
                references.extend([
                    ("CycloneOnly", weight_scores["Cyclone only"]),
                    ("ENSOOnly", weight_scores["ENSO only"]),
                ])
            for label, reference in references:
                delta = weight_scores[row["Class"]] - reference
                yearly = np.bincount(year_index, weights=delta)
                boot = yearly[draws].sum(axis=1) / counts_by_year[draws].sum(axis=1)
                row[f"DeltaVs{label}"] = delta.mean()
                low, high = np.quantile(boot, [0.025, 0.975])
                row[f"DeltaVs{label}95Low"] = low
                row[f"DeltaVs{label}95High"] = high

    results = pd.DataFrame(rows).sort_values("TestMeanLogPL", ascending=False)
    results.insert(0, "City", city)
    if in_sample:
        results = results.rename(columns={
            "TrainPseudoAIC": "PseudoAIC", "TestMeanLogPL": "InSampleMeanLogPL",
        })
        results["PseudoBIC"] = (
            np.log(len(train)) * results["ParameterCount"] - 2 * len(train) * results["InSampleMeanLogPL"]
        )
        results["FitEvents"] = len(train)
    else:
        results["TrainEvents"] = len(train)
        results["TestEvents"] = len(test)
    results["RawKendallTau"] = kendalltau(events[fields[0]], events[fields[1]]).statistic
    if pot_validation:
        results["RainfallP90MM"] = rain_cut
        reference_exceedances = reference_train.loc[reference_train[rainfall_field] > rain_cut]
        for q, (_, outcome) in tail_cases.items():
            label = f"P{q*100:.0f}"
            water_cut = reference_train["MaxWaterM"].quantile(q)
            base_rate = (reference_exceedances["MaxWaterM"] > water_cut).mean()
            results[f"{label}WaterCutM"] = water_cut
            results[f"{label}BaselineBrier"] = np.mean((base_rate - outcome)**2)
    results["CycloneCovariates"] = ", ".join(cyclone_cols) or "None"
    if global_margins:
        results["Margins"] = "Full-site empirical midranks"
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cities", nargs="*", metavar="CITY")
    parser.add_argument("--min-peak-rain", type=float, metavar="MM",
                        help="Filter existing event pairs before fitting.")
    parser.add_argument("--total-rain", action="store_true",
                        help="Fit total event rainfall instead of peak hourly rainfall.")
    parser.add_argument("--compare-pot", action="store_true",
                        help="Compare full-sample and rainfall P90 fits on the same held-out exceedances.")
    parser.add_argument("--omit-duration-weight", action="store_true",
                        help="Keep duration in the margins and omit it from mixture weights.")
    parser.add_argument("--omit-duration", action="store_true",
                        help="Omit duration from both the margins and mixture weights.")
    parser.add_argument("--climate-ablation", action="store_true",
                        help="Compare ENSO and cyclone terms in the weights using all rain events.")
    parser.add_argument("--all-pairs", action="store_true",
                        help="Fit all 21 two-component mixtures.")
    parser.add_argument("--validation-year", type=int, default=VALIDATION_YEAR,
                        help="First calendar year held out in the standard all-pairs comparison.")
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR,
                        help="Rebuild the all-pairs event sample through this calendar year.")
    parser.add_argument("--in-sample", action="store_true",
                        help="Fit and score the same full sample in the all-pairs comparison.")
    parser.add_argument("--wide-bounds", action="store_true",
                        help="Use theta up to 50 and climate slopes between -16 and 16.")
    parser.add_argument("--global-margins", action="store_true",
                        help="Use full-site empirical midranks for both margins.")
    parser.add_argument("--model-group", choices=("all", *MODEL_GROUPS), default="all",
                        help="Produce a separate full-sample result for the selected model group.")
    args = parser.parse_args()
    if args.model_group != "all" and not (args.all_pairs and args.in_sample):
        parser.error("--model-group requires --all-pairs and --in-sample.")
    if args.global_margins and not args.in_sample:
        parser.error("--global-margins requires --in-sample.")
    if args.wide_bounds and not args.in_sample:
        parser.error("--wide-bounds requires --in-sample.")
    if args.in_sample and not (args.all_pairs or args.climate_ablation):
        parser.error("--in-sample requires either --all-pairs or --climate-ablation.")
    if args.in_sample and args.validation_year != VALIDATION_YEAR:
        parser.error("--validation-year is only used for chronological holdout scoring.")
    extended = args.end_year != DEFAULT_END_YEAR
    if extended and not (args.all_pairs or args.climate_ablation):
        parser.error("--end-year requires either --all-pairs or --climate-ablation.")
    if extended and not args.in_sample and args.end_year < args.validation_year:
        parser.error("--end-year must include the holdout start.")
    if args.validation_year != VALIDATION_YEAR and not args.all_pairs:
        parser.error("--validation-year requires --all-pairs.")
    if args.all_pairs and (not args.total_rain or args.compare_pot
                           or args.min_peak_rain is not None or args.climate_ablation):
        parser.error("--all-pairs requires --total-rain and the standard all-event comparison.")
    if args.climate_ablation and (not args.total_rain or args.compare_pot or args.min_peak_rain is not None):
        parser.error("--climate-ablation requires --total-rain and all rainfall events.")
    threshold = args.min_peak_rain
    if args.compare_pot and not args.total_rain:
        parser.error("--compare-pot requires --total-rain.")
    if threshold is not None and (not np.isfinite(threshold) or threshold <= 0):
        parser.error("--min-peak-rain must be a positive finite value.")

    city_names = ["Seattle", *CITIES] if threshold is not None or args.total_rain else list(CITIES)
    for city in args.cities or city_names:
        if city not in city_names:
            parser.error(f"Unknown city {city!r}. Choose from {', '.join(city_names)}.")

        if city == "Seattle":
            directory = DATA / "seattle"
            lat, lon, offset, basin = 47.60, -122.34, 8, "EP"
        else:
            directory = DATA / city
            _, _, lat, lon, offset, basin = CITIES[city]

        prefix = city.lower()
        event_dir = directory / "rmc_bestfit"
        if extended:
            event_dir = event_dir / f"through_{args.end_year}"
        path = event_dir / f"{prefix}_conditional_events.csv"
        rebuild = extended and (not args.in_sample or not path.is_file())
        if rebuild or (threshold is None and not args.total_rain):
            path = export_city_events(city, directory, offset, end_year=args.end_year)

        weather_path = path.with_name(f"{prefix}_events_weather.csv")
        if not rebuild and (threshold is not None or args.total_rain) and weather_path.is_file():
            events = pd.read_csv(weather_path, parse_dates=["EventStartUTC"])
        else:
            events = events_with_weather(
                path, directory, station_lat=lat, station_lon=lon, utc_offset=offset,
                basin_file=("ibtracs_north_atlantic.csv" if basin == "NA"
                            else "ibtracs_east_pacific.csv"),
            )
            if rebuild or (threshold is None and not args.total_rain):
                events.to_csv(weather_path, index=False)

        rainfall_field = "PeakRainMM"
        suffix = ""
        if args.total_rain:
            pairs = pd.read_csv(path.with_name(f"{prefix}_total_rain_max_water.csv"))
            pairs["EventStartUTC"] = pd.to_datetime(
                pairs["EventStartUTC"], format="mixed", utc=True
            )
            events["EventStartUTC"] = pd.to_datetime(events["EventStartUTC"], utc=True)
            paired = events.merge(pairs, on="EventStartUTC", validate="one_to_one")
            if len(paired) != len(events) or not np.allclose(
                paired["MaxWaterM"], paired["Y"], atol=1e-9, rtol=0
            ):
                raise ValueError(f"{city}: event totals and weather table do not align.")
            rainfall_field = "TotalRainMM"
            events = paired.rename(columns={"X": rainfall_field})
            suffix = "_total_rain"

        duration_options = {
            "duration_in_weights": not (args.omit_duration_weight or args.omit_duration),
            "duration_in_margins": not args.omit_duration,
        }
        weight_suffix = (
            "_no_duration" if args.omit_duration else
            "_no_duration_weight" if args.omit_duration_weight else ""
        )
        baseline_path = path.with_name(f"copula_comparison{suffix}.csv")
        bounds_suffix = "_wide_bounds" if args.wide_bounds else ""
        margin_suffix = "_global_margins" if args.global_margins else ""
        if args.climate_ablation:
            reference_fits = None
            if args.global_margins:
                all_pairs_path = path.with_name(
                    "copula_comparison_total_rain_no_duration_all_pairs_in_sample"
                    f"{bounds_suffix}{margin_suffix}.csv"
                )
                if all_pairs_path.is_file():
                    reference_fits = pd.read_csv(all_pairs_path).query(
                        "Family == 'Gaussian–Frank' and Class != 'Single'"
                    ).copy()
                    reference_fits["Class"] = reference_fits["Class"].replace(
                        {"Conditional mixture": "ENSO + cyclone"}
                    )
            result = compare(
                city, events, rainfall_field, duration_in_weights=False,
                duration_in_margins=False, climate_ablation=True, in_sample=args.in_sample,
                wide_bounds=args.wide_bounds, global_margins=args.global_margins,
                reference_fits=reference_fits,
            )
            sample_suffix = "_in_sample" if args.in_sample else ""
            result.to_csv(
                path.with_name(
                    f"copula_total_rain_climate_ablation{sample_suffix}{bounds_suffix}{margin_suffix}.csv"
                ), index=False
            )
        elif args.compare_pot:
            sample = events if threshold is None else events.loc[events["PeakRainMM"] >= threshold]
            results = []
            for label, pot_fit in (("All eligible events", False), ("Rainfall P90 POT", True)):
                comparison = compare(
                    city, sample, rainfall_field, pot_validation=True, pot_fit=pot_fit,
                    **duration_options,
                )
                comparison.insert(1, "TrainingSample", label)
                results.append(comparison)
            result = pd.concat(results, ignore_index=True)
            filter_suffix = "" if threshold is None else f"_peak_ge_{threshold:g}mm"
            result.to_csv(path.with_name(
                f"copula_pot_validation{filter_suffix}{weight_suffix}.csv"
            ), index=False)
        elif threshold is None:
            pair_suffix = "_all_pairs" if args.all_pairs else ""
            validation_suffix = (
                f"_holdout_from_{args.validation_year}"
                if args.validation_year != VALIDATION_YEAR else ""
            )
            sample_suffix = "_in_sample" if args.in_sample else validation_suffix
            result_stem = f"copula_comparison{suffix}{weight_suffix}{pair_suffix}{sample_suffix}"
            prior_path = path.with_name(f"{result_stem}.csv")
            reference_fits = pd.read_csv(prior_path) if args.wide_bounds and prior_path.is_file() else None
            result = compare(
                city, events, rainfall_field, all_pairs=args.all_pairs,
                validation_year=args.validation_year, in_sample=args.in_sample,
                wide_bounds=args.wide_bounds, reference_fits=reference_fits,
                global_margins=args.global_margins, model_group=args.model_group, **duration_options,
            )
            group_suffix = "" if args.model_group == "all" else f"_{args.model_group}"
            result.to_csv(
                path.with_name(f"{result_stem}{bounds_suffix}{margin_suffix}{group_suffix}.csv"), index=False
            )
        else:
            filtered = events.loc[events["PeakRainMM"] >= threshold]
            print(f"{city}: retained {len(filtered):,}/{len(events):,} events "
                  f"with peak rainfall >= {threshold:g} mm.", flush=True)
            # Seattle's earlier script used a different model comparison. Fit a
            # matching baseline for this sensitivity analysis if one is absent.
            if not args.total_rain and not baseline_path.is_file():
                compare(city, events).to_csv(baseline_path, index=False)
            result = compare(city, filtered, rainfall_field, **duration_options)
            result.to_csv(
                path.with_name(f"copula_comparison{suffix}_peak_ge_{threshold:g}mm{weight_suffix}.csv"), index=False
            )

        log_score = "InSampleMeanLogPL" if args.in_sample else "TestMeanLogPL"
        print(result[
            ["Class", "Family", log_score, "P90Brier", "P95Brier"]
        ].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
