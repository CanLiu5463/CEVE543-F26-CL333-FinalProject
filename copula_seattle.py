from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import kendalltau, rankdata
from statsmodels.distributions.copula.api import (
    ClaytonCopula,
    FrankCopula,
    GaussianCopula,
    GumbelCopula,
    StudentTCopula,
)

from copula_metrics import joint_upper_probability
from copula_models import conditional_copula_log_density, frank_log_density
from match_weather import cyclone_times, events_with_weather, monthly_roni, near_station
from model_inputs import local_margin_probabilities

data_dir = Path("data/seattle/rmc_bestfit")

datasets = [
    (
        "Peak rainfall and same-hour water level",
        "seattle_peak_rain_same_hour_water.csv",
        "Maximum 1-hour precipitation (mm)",
        "Water level at rainfall peak (m relative to MSL)",
    ),
    (
        "Event rainfall and maximum water level",
        "seattle_total_rain_max_water.csv",
        "Total event precipitation (mm)",
        "Maximum event water level (m relative to MSL)",
    ),
]

samples = []

# Plot the original paired observations before transforming the margins.
# fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

# for ax, (title, filename, x_label, y_label) in zip(axes, datasets):
#     data = pd.read_csv(data_dir / filename, usecols=["X", "Y"])
#     data = data.apply(pd.to_numeric, errors="coerce")
#     data = data.replace([np.inf, -np.inf], np.nan).dropna()

#     if len(data) < 10 or (data.nunique() < 2).any():
#         raise ValueError(f"{filename}: too few valid pairs or a constant column.")

#     samples.append((title, data))
#     ax.scatter(data["X"], data["Y"], s=9, alpha=0.25, edgecolors="none")
#     ax.set(title=f"{title}\n{len(data):,} events", xlabel=x_label, ylabel=y_label)
#     ax.grid(alpha=0.2)

# plt.show()


def fit_copulas(data, *, include_mixture=False):
    n = len(data)

    # Use average ranks for ties and keep pseudo-observations inside (0, 1).
    u = np.column_stack([
        rankdata(data["X"], method="average"),
        rankdata(data["Y"], method="average"),
    ]) / (n + 1)

    tau = float(kendalltau(data["X"], data["Y"])[0])
    rho_start = np.clip(np.sin(np.pi * tau / 2), -0.95, 0.95)

    rows = [{
        "Family": "Independence",
        "Parameters": "—",
        "LogPL": 0.0,
        "AIC": 0.0,
    }]

    def loss(copula, points=u):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            log_density = copula.logpdf(points)
        if not np.isfinite(log_density).all():
            return np.inf
        return -float(np.sum(log_density))

    def fit_one_parameter(name, objective, bounds, parameter, sign=1):
        result = minimize_scalar(objective, bounds=bounds, method="bounded")
        if result.success and np.isfinite(result.fun):
            rows.append({
                "Family": name,
                "Parameters": f"{parameter}={sign * result.x:.4f}",
                "LogPL": -result.fun,
                "AIC": 2 + 2 * result.fun,
            })

    fit_one_parameter(
        "Gaussian", lambda rho: loss(GaussianCopula(corr=rho)),
        (-0.99, 0.99), "rho",
    )
    fit_one_parameter(
        "Clayton", lambda theta: loss(ClaytonCopula(theta=theta)),
        (1e-4, 25), "theta",
    )
    fit_one_parameter(
        "Survival Clayton", lambda theta: loss(ClaytonCopula(theta=theta), 1 - u),
        (1e-4, 25), "theta",
    )
    fit_one_parameter(
        "Gumbel", lambda theta: loss(GumbelCopula(theta=theta)),
        (1.0001, 25), "theta",
    )

    # Fit both dependence directions for Frank. Reflection gives negative Frank.
    reflected = np.column_stack((u[:, 0], 1 - u[:, 1]))
    fit_one_parameter(
        "Frank", lambda theta: loss(FrankCopula(theta=theta)),
        (1e-4, 25), "theta",
    )
    fit_one_parameter(
        "Frank", lambda theta: loss(FrankCopula(theta=theta), reflected),
        (1e-4, 25), "theta", sign=-1,
    )

    def student_loss(params):
        rho, df = params
        return loss(StudentTCopula(corr=rho, df=df))

    # Use several starting values for the degrees of freedom.
    student_fits = [
        minimize(
            student_loss,
            x0=[rho_start, df_start],
            bounds=[(-0.99, 0.99), (1.01, 100)],
            method="L-BFGS-B",
        )
        for df_start in (3, 10, 40)
    ]
    successful = [
        fit for fit in student_fits if fit.success and np.isfinite(fit.fun)
    ]
    if successful:
        best = min(successful, key=lambda fit: fit.fun)
        rho, df = best.x
        rows.append({
            "Family": "Student-t",
            "Parameters": f"rho={rho:.4f}, df={df:.2f}",
            "LogPL": -best.fun,
            "AIC": 4 + 2 * best.fun,
        })

    if include_mixture:
        def mixture_loss(params):
            rho, theta, gumbel_weight = params
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                gaussian = GaussianCopula(corr=rho).logpdf(u)
                gumbel = GumbelCopula(theta=theta).logpdf(u)
                log_density = np.logaddexp(
                    np.log1p(-gumbel_weight) + gaussian,
                    np.log(gumbel_weight) + gumbel,
                )
            if not np.isfinite(log_density).all():
                return 1e100
            return -float(log_density.sum())

        mixture_fits = [
            minimize(
                mixture_loss,
                x0=[rho_start, theta_start, weight_start],
                bounds=[(-0.99, 0.99), (1.0001, 25), (0, 1)],
                method="L-BFGS-B",
            )
            for theta_start in (1.05, 1.5, 3.0)
            for weight_start in (0.1, 0.5, 0.9)
        ]
        successful = [
            fit for fit in mixture_fits if fit.success and fit.fun < 1e100
        ]
        if not successful:
            raise RuntimeError("Gaussian–Gumbel mixture fit did not converge.")
        best = min(successful, key=lambda fit: fit.fun)
        rho, theta, gumbel_weight = best.x
        rows.append({
            "Family": "Gaussian–Gumbel",
            "Parameters": (
                f"rho={rho:.10g}, theta={theta:.10g}, "
                f"gumbel_weight={gumbel_weight:.10g}"
            ),
            "LogPL": -best.fun,
            "AIC": 6 + 2 * best.fun,
        })

    # Keep the better Frank fit and rank the families within this dataset.
    result = (
        pd.DataFrame(rows)
        .sort_values("AIC")
        .drop_duplicates("Family")
        .reset_index(drop=True)
    )
    result["Delta AIC"] = result["AIC"] - result["AIC"].iloc[0]
    return tau, result


# Compare fitted copulas separately for each pair of variables.
# fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

# for ax, (title, data) in zip(axes, samples):
#     tau, result = fit_copulas(data)

#     print(f"\n{title} | n = {len(data):,} | Kendall's tau = {tau:.3f}")
#     print(result.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

#     chart = result.iloc[::-1]
#     ax.barh(chart["Family"], chart["Delta AIC"], color="steelblue")
#     ax.set(title=title, xlabel="Delta AIC (lower is better)")
#     ax.grid(axis="x", alpha=0.2)

# plt.show()


def read_event_pairs(path):
    data = pd.read_csv(path, usecols=["EventStartUTC", "X", "Y"])
    data["EventStartUTC"] = pd.to_datetime(
        data["EventStartUTC"], utc=True, errors="coerce"
    )

    for col in ("X", "Y"):
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return data.sort_values("EventStartUTC").reset_index(drop=True)


if __name__ == "__main__":
    event_data = [
        (title, read_event_pairs(data_dir / filename), x_label, y_label)
        for title, filename, x_label, y_label in datasets
    ]

    # # Plot original units and empirical marginal probabilities.
    # fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    # for row, (title, data, x_label, y_label) in enumerate(event_data):
    #     n = len(data)
    #     u = rankdata(data["X"], method="average") / (n + 1)
    #     v = rankdata(data["Y"], method="average") / (n + 1)
    #     tail = (u > 0.90) & (v > 0.90)

    #     raw_ax, prob_ax = axes[row]
    #     raw_ax.scatter(data["X"], data["Y"], s=9, alpha=0.25)
    #     raw_ax.set(title=title, xlabel=x_label, ylabel=y_label)

    #     prob_ax.scatter(u, v, s=9, alpha=0.22, color="steelblue")
    #     prob_ax.scatter(u[tail], v[tail], s=15, alpha=0.75, color="darkorange")
    #     prob_ax.axvline(0.90, color="gray", linestyle="--")
    #     prob_ax.axhline(0.90, color="gray", linestyle="--")
    #     prob_ax.set(
    #         title=f"Empirical probabilities | {tail.sum()} joint upper-tail events",
    #         xlabel="Rainfall empirical probability",
    #         ylabel="Water-level empirical probability",
    #         xlim=(0, 1),
    #         ylim=(0, 1),
    #     )

    # plt.show()

    # Pair the two requested features by event timestamp, independent of CSV row order.
    peak_rain = event_data[0][1][["EventStartUTC", "X"]]
    maximum_water = event_data[1][1][["EventStartUTC", "Y"]]
    peak_max_pairs = peak_rain.merge(
        maximum_water, on="EventStartUTC", how="inner", validate="one_to_one"
    ).sort_values("EventStartUTC")
    if len(peak_max_pairs) < 10 or (peak_max_pairs[["X", "Y"]].nunique() < 2).any():
        raise ValueError("Too few matched events or a constant variable for the mixture fit.")

    mixture_title = "Maximum 1-hour rainfall and event maximum water level"
    print(
        f"Matched {len(peak_max_pairs):,} events by EventStartUTC "
        f"({len(peak_rain) - len(peak_max_pairs):,} rain-only and "
        f"{len(maximum_water) - len(peak_max_pairs):,} water-only rows)."
    )
    tau, full_fits = fit_copulas(peak_max_pairs, include_mixture=True)
    print(f"\n{mixture_title} | Kendall's tau = {tau:.3f}")
    print(full_fits.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def report_upper_tail(title, data, *, include_mixture=False, quantiles=(0.95,)):
    """Fit on earlier years and compare conditional exceedance on later years."""
    event_year = data["EventStartUTC"].dt.year
    available_years = np.sort(event_year.unique())
    if len(available_years) < 4:
        raise ValueError(f"{title}: at least four observed years are needed.")

    first_test_year = available_years[int(0.75 * len(available_years))]
    train = data.loc[event_year < first_test_year]
    test = data.loc[event_year >= first_test_year]
    _, fits = fit_copulas(train[["X", "Y"]], include_mixture=include_mixture)

    print(f"\n{title}")
    print(f"Training: {len(train):,} events before {first_test_year}")
    print(f"Validation: {len(test):,} events from {first_test_year} onward")

    for quantile in quantiles:
        x_cut, y_cut = train[["X", "Y"]].quantile(quantile)
        # Use actual frequencies to account for tied observations.
        u_cut = float((train["X"] <= x_cut).mean())
        v_cut = float((train["Y"] <= y_cut).mean())
        x_high = test["X"] > x_cut
        y_high = test["Y"] > y_cut
        n_x_high = int(x_high.sum())
        n_joint = int((x_high & y_high).sum())

        print(f"Training P{100 * quantile:.0f}: X = {x_cut:.3f} mm, Y = {y_cut:.3f} m")
        print(f"Validation: {n_x_high} rainfall exceedances, {n_joint} joint exceedances")

        if n_x_high == 0 or not (0 < u_cut < 1 and 0 < v_cut < 1):
            print("Insufficient upper-tail observations for comparison.")
            continue

        observed = n_joint / n_x_high
        rows = []
        for _, fit in fits.iterrows():
            joint = joint_upper_probability(
                fit["Family"], fit["Parameters"], u_cut, v_cut
            )
            predicted = joint / (1 - u_cut)
            rows.append({
                "Family": fit["Family"],
                "Train Delta AIC": fit["Delta AIC"],
                "Predicted (%)": 100 * predicted,
                "Observed (%)": 100 * observed,
                "Bias (pp)": 100 * (predicted - observed),
                "Absolute error (pp)": 100 * abs(predicted - observed),
            })

        comparison = pd.DataFrame(rows).sort_values("Absolute error (pp)")
        print(comparison.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    for title, data, _, _ in event_data:
        report_upper_tail(title, data)

    report_upper_tail(mixture_title, peak_max_pairs, include_mixture=True, quantiles=(0.90, 0.95))


def conditional_copula_report(path):
    data = pd.read_csv(path, parse_dates=["EventStartUTC"]).sort_values("EventStartUTC")
    years = data["EventStartUTC"].dt.year
    unique_years = np.sort(years.unique())
    if len(unique_years) < 4:
        raise ValueError("At least four years are needed for conditional validation.")
    split_year = unique_years[int(0.75 * len(unique_years))]
    train = data.loc[years < split_year].copy()
    test = data.loc[years >= split_year].copy()

    fields = ["PeakRainMM", "MaxWaterM"]
    bands = ["1–6 h", "7–12 h", "13–24 h", "25+ h"]
    edges = [0, 6, 12, 24, np.inf]
    log_duration = np.log(train["DurationHours"])
    center, scale = log_duration.mean(), log_duration.std()

    for frame in (train, test):
        frame["Band"] = pd.cut(frame["DurationHours"], edges, labels=bands)
        frame["z"] = (np.log(frame["DurationHours"]) - center) / scale

    # Estimate both marginal distributions within duration bands using training only.
    thresholds = {}
    print("\nDuration bands: training observations")
    for band in bands:
        train_mask = train["Band"] == band
        test_mask = test["Band"] == band
        reference = train.loc[train_mask, fields]
        if len(reference) < 10:
            raise ValueError(f"Too few training events in duration band {band}.")

        for field in fields:
            ordered = np.sort(reference[field].to_numpy())
            n = len(ordered)
            for frame, mask in ((train, train_mask), (test, test_mask)):
                values = frame.loc[mask, field].to_numpy()
                left = np.searchsorted(ordered, values, side="left")
                right = np.searchsorted(ordered, values, side="right")
                frame.loc[mask, f"{field}_prob"] = (left + right + 1) / (2 * (n + 1))

        for q in (0.90, 0.95):
            cut = reference.quantile(q)
            probabilities = (reference <= cut).mean()
            thresholds[band, q] = (cut.to_numpy(), probabilities.to_numpy())

        tau = kendalltau(reference[fields[0]], reference[fields[1]])[0]
        print(f"  {band}: n={len(reference):,}, tau={tau:.3f}, "
              f"water P90={thresholds[band, 0.90][0][1]:.3f} m")

    prob_fields = [f"{field}_prob" for field in fields]
    train_points = train[prob_fields].to_numpy()
    test_points = test[prob_fields].to_numpy()
    train_z = train["z"].to_numpy()
    test_z = test["z"].to_numpy()
    print(f"\nConditional fits | training n={len(train):,} before {split_year} | "
          f"validation n={len(test):,} from {split_year}")

    models = [
        ("Frank", [[2], [-2]], [(-25, 25)]),
        ("Gaussian", [[0.2]], [(-0.99, 0.99)]),
        ("Duration-varying Frank", [[0.1, 0], [-0.1, 0]], [(-3, 3)] * 2),
        ("Constant Frank–Gaussian mixture",
         [[theta, rho, intercept] for theta, rho in ((2, 0.3), (5, 0.6))
          for intercept in (-2, 0, 2)],
         [(-25, 25), (-0.99, 0.99), (-12, 12)]),
        ("Frank–Gaussian mixture",
         [[theta, rho, intercept, 0] for theta, rho in ((2, 0.3), (5, 0.6))
          for intercept in (-2, 0, 2)],
         [(-25, 25), (-0.99, 0.99), (-12, 12), (-8, 8)]),
    ]
    fitted = {}
    scores = []
    for model, starts, bounds in models:
        candidates = [
            minimize(
                lambda params: -conditional_copula_log_density(
                    model, params, train_points, train_z
                ).sum(),
                start, bounds=bounds, method="L-BFGS-B",
            )
            for start in starts
        ]
        valid = [fit for fit in candidates if fit.success and np.isfinite(fit.fun)]
        if not valid:
            raise RuntimeError(f"{model} did not converge.")
        fit = min(valid, key=lambda candidate: candidate.fun)
        fitted[model] = fit.x
        scores.append({
            "Model": model,
            "Train pseudo-AIC": 2 * (len(fit.x) + fit.fun),
            "Validation mean LogPL": conditional_copula_log_density(
                model, fit.x, test_points, test_z
            ).mean(),
        })

    print(pd.DataFrame(scores).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    theta, rho, intercept, slope = fitted["Frank–Gaussian mixture"]
    print(f"Mixture components: Frank theta={theta:.3f}, Gaussian rho={rho:.3f}")
    for duration in (3, 9, 18, 36):
        z = (np.log(duration) - center) / scale
        weight = expit(intercept + slope * z)
        print(f"  Duration {duration:2} h: Gaussian weight={weight:.1%}")

    def frank_upper(theta, u, v):
        if abs(theta) < 1e-7:
            return (1 - u) * (1 - v)
        return joint_upper_probability("Frank", f"theta={theta}", u, v)

    # Score the probability of high water among held-out high-rainfall events.
    for q in (0.90, 0.95):
        observed = []
        predictions = {model: [] for model in fitted}
        for band in bands:
            (x_cut, y_cut), (u, v) = thresholds[band, q]
            selected = test.loc[(test["Band"] == band) & (test[fields[0]] > x_cut)]
            if selected.empty or not (0 < u < 1 and 0 < v < 1):
                continue

            observed.extend(selected[fields[1]] > y_cut)
            gaussian_joint = joint_upper_probability("Gaussian", f"rho={rho}", u, v)
            mixture_frank_joint = frank_upper(theta, u, v)
            fixed_joint = frank_upper(fitted["Frank"][0], u, v)
            fixed_gaussian_joint = joint_upper_probability(
                "Gaussian", f'rho={fitted["Gaussian"][0]}', u, v
            )
            fixed_theta, fixed_rho, fixed_logit = fitted["Constant Frank–Gaussian mixture"]
            fixed_weight = expit(fixed_logit)
            constant_mixture_joint = (
                (1 - fixed_weight) * frank_upper(fixed_theta, u, v)
                + fixed_weight * joint_upper_probability("Gaussian", f"rho={fixed_rho}", u, v)
            )
            for z in selected["z"]:
                varying_theta = 25 * np.tanh(
                    np.dot(fitted["Duration-varying Frank"], [1, z])
                )
                varying_joint = frank_upper(varying_theta, u, v)
                w = expit(intercept + slope * z)
                mixture_joint = (1 - w) * mixture_frank_joint + w * gaussian_joint
                for model, joint in (
                    ("Frank", fixed_joint),
                    ("Gaussian", fixed_gaussian_joint),
                    ("Duration-varying Frank", varying_joint),
                    ("Constant Frank–Gaussian mixture", constant_mixture_joint),
                    ("Frank–Gaussian mixture", mixture_joint),
                ):
                    predictions[model].append(joint / (1 - u))

        if not observed:
            print(f"No validation pairs to score at P{q:.0%}.")
            continue
        observed = np.asarray(observed, dtype=float)
        tail_scores = [
            {
                "Model": model,
                "Predicted (%)": 100 * np.mean(probabilities),
                "Observed (%)": 100 * observed.mean(),
                "Brier": np.mean((np.asarray(probabilities) - observed)**2),
            }
            for model, probabilities in predictions.items()
        ]
        print(f"\nP{100*q:.0f} validation: {int(observed.sum())}/{len(observed)} joint exceedances")
        print(pd.DataFrame(tail_scores).sort_values("Brier").to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        ))


if __name__ == "__main__":
    conditional_path = data_dir / "seattle_conditional_events.csv"
    if conditional_path.is_file():
        conditional_copula_report(conditional_path)
    else:
        print(f"Run the QMD conditional export to create {conditional_path}.")


def weather_mixture_report(path, raw_dir):
    events = events_with_weather(path, raw_dir)
    years = events["EventStartUTC"].dt.year
    unique_years = np.sort(years.unique())
    if len(unique_years) < 4:
        raise ValueError("At least four years with weather covariates are needed.")
    split = unique_years[int(0.75 * len(unique_years))]
    train = events.loc[years < split].copy()
    test = events.loc[years >= split].copy()

    cyclone_counts = pd.DataFrame({
        "Training": train["CycloneType"].value_counts(),
        "Validation": test["CycloneType"].value_counts(),
    }).reindex(["Neither", "ETC", "TC", "Both"]).fillna(0).astype(int)
    print("\nCyclone type counts (track within 1,000 km and event window ±3 h)")
    print(cyclone_counts.to_string())

    # Neither is the reference category. Empty training categories cannot be fitted.
    cyclone_cols = [
        cat for cat in ("ETC", "TC", "Both") if cyclone_counts.loc[cat, "Training"] > 0
    ]
    for cat in ("ETC", "TC", "Both"):
        if cat not in cyclone_cols:
            print(f"{cat}: no training events, so its coefficient is not estimated.")

    def design(frame):
        return pd.DataFrame({
            "LogDuration": np.log(frame["DurationHours"]),
            "RONI": frame["RONI"],
            **{cat: (frame["CycloneType"] == cat).astype(float) for cat in cyclone_cols},
        }, index=frame.index)

    train_z, test_z = design(train), design(test)
    continuous = ["LogDuration", "RONI"]
    center = train_z[continuous].mean()
    scale = train_z[continuous].std()
    train_z[continuous] = (train_z[continuous] - center) / scale
    test_z[continuous] = (test_z[continuous] - center) / scale

    # Every model uses the same weather-adjusted margins.
    fields = ["PeakRainMM", "MaxWaterM"]
    train_uv, test_uv = local_margin_probabilities(
        train_z.to_numpy(), test_z.to_numpy(),
        train[fields].to_numpy(), test[fields].to_numpy(),
    )

    def mixture_density(params, uv, z):
        theta, rho, intercept, *slopes = params
        logit = intercept + np.sum(z * slopes, axis=1)
        frank = frank_log_density(uv, theta)
        gaussian = conditional_copula_log_density("Gaussian", [rho], uv, None)
        return np.logaddexp(
            frank - np.logaddexp(0, logit), gaussian - np.logaddexp(0, -logit)
        )

    specs = [
        ("Duration", ["LogDuration"]),
        ("Duration + ENSO", ["LogDuration", "RONI"]),
        ("Duration + cyclone", ["LogDuration", *cyclone_cols]),
        ("Duration + ENSO + cyclone", ["LogDuration", "RONI", *cyclone_cols]),
    ]
    print(f"\nWeather mixture comparison | training n={len(train):,} before {split} | "
          f"validation n={len(test):,} from {split}")
    scores = []
    fitted = {}
    for model, cols in specs:
        train_design = train_z[cols].to_numpy()
        test_design = test_z[cols].to_numpy()
        starts = [
            [theta, rho, intercept, *np.zeros(len(cols))]
            for theta, rho in ((2, 0.3), (5, 0.6))
            for intercept in (-2, 0, 2)
        ]
        fits = [
            minimize(
                lambda p: -mixture_density(p, train_uv, train_design).sum(),
                start,
                bounds=[(-25, 25), (-0.99, 0.99), (-12, 12)] + [(-8, 8)] * len(cols),
                method="L-BFGS-B",
            )
            for start in starts
        ]
        valid = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
        if not valid:
            raise RuntimeError(f"{model} mixture did not converge.")
        fit = min(valid, key=lambda candidate: candidate.fun)
        fitted[model] = (fit.x, test_design)
        scores.append({
            "Model": model,
            "Train pseudo-AIC": 2 * (len(fit.x) + fit.fun),
            "Validation mean LogPL": mixture_density(fit.x, test_uv, test_design).mean(),
        })
        if np.any(np.isclose(np.abs(fit.x[2:]), [12, *([8] * len(cols))])):
            print(f"  {model}: a weight coefficient reached its search bound.")

    print(pd.DataFrame(scores).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    full_params, _ = fitted[specs[-1][0]]
    print("\nFull model: Gaussian logit weight coefficients")
    for term, coef in zip(["Intercept", *specs[-1][1]], full_params[2:]):
        print(f"  {term}: {coef:.3f}")

    for q in (0.90, 0.95):
        high_rain = test_uv[:, 0] > q
        if not high_rain.any():
            print(f"No high-rainfall validation events at P{100*q:.0f}.")
            continue
        observed = (test_uv[high_rain, 1] > q).astype(float)
        tail_scores = []
        for model, (params, test_design) in fitted.items():
            theta, rho, intercept, *slopes = params
            frank_tail = (
                joint_upper_probability("Frank", f"theta={theta}", q, q)
                if abs(theta) >= 1e-7 else (1 - q)**2
            )
            gaussian_tail = joint_upper_probability("Gaussian", f"rho={rho}", q, q)
            w = expit(intercept + np.sum(test_design[high_rain] * slopes, axis=1))
            predicted = ((1 - w) * frank_tail + w * gaussian_tail) / (1 - q)
            tail_scores.append({
                "Model": model,
                "Predicted (%)": 100 * predicted.mean(),
                "Observed (%)": 100 * observed.mean(),
                "Brier": np.mean((predicted - observed)**2),
            })
        print(f"\nWeather-adjusted P{100*q:.0f}: {int(observed.sum())}/{len(observed)} "
              "validation rainfall exceedances also exceeded the water threshold")
        print(pd.DataFrame(tail_scores).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__" and conditional_path.is_file():
    weather_mixture_report(conditional_path, data_dir.parent)
